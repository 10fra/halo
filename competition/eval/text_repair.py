"""Simple post-processing text-repair baseline for TEI XML letter predictions.

Aligns predicted <body> words against the original input transcription using
SequenceMatcher and copies original words back into the predicted XML tree
while preserving inline entity boundaries (<persName>, <placeName>) and all
block tags. Intended as an honest baseline showing how much of the fidelity
gain requires fine-tuning versus post-processing.

Usage:
  python3 competition/eval/text_repair.py \
    --data data/processed/test.jsonl \
    --predictions preds_base.jsonl \
    --out preds_repaired.jsonl
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
COMPETITION_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(COMPETITION_DIR))

from tei_spec import BODY_BLOCK_ELEMENTS, normalize_whitespace  # noqa: E402


@dataclass
class TextPiece:
    owner: ET.Element
    attr: str  # "text" or "tail"
    start: int
    end: int
    text: str


@dataclass
class CompoundWord:
    pieces: list[TextPiece] = field(default_factory=list)

    @property
    def word(self) -> str:
        return "".join(p.text for p in self.pieces)


def _collect_compound_words(body_el: ET.Element) -> list[CompoundWord]:
    """Extract whitespace-delimited words, keeping inline-tag spans joined in one word."""
    words: list[CompoundWord] = []
    current: CompoundWord | None = None

    def flush() -> None:
        nonlocal current
        if current is not None and current.pieces:
            words.append(current)
        current = None

    def consume_field(el: ET.Element, attr: str) -> None:
        nonlocal current
        val = getattr(el, attr) or ""
        if not val:
            return
        for m in re.finditer(r"\s+|\S+", val):
            tok = m.group(0)
            if tok[0].isspace():
                flush()
            else:
                if current is None:
                    current = CompoundWord()
                current.pieces.append(TextPiece(owner=el, attr=attr, start=m.start(), end=m.end(), text=tok))

    def walk(el: ET.Element) -> None:
        if el.tag == "lb":
            flush()
            return
        is_block = el.tag in BODY_BLOCK_ELEMENTS
        if is_block:
            flush()
        consume_field(el, "text")
        for child in el:
            walk(child)
            consume_field(child, "tail")
        if is_block:
            flush()

    walk(body_el)
    flush()
    return words


def repair_tei_output(input_text: str, output_text: str) -> str:
    """Copy original transcription words back into the predicted TEI <body>."""
    match = re.search(r"<TEI[\s>].*</TEI>", output_text or "", re.S)
    if not match:
        return output_text
    try:
        root = ET.fromstring(match.group(0))
    except ET.ParseError:
        return output_text
    body = root.find(".//body")
    if body is None:
        return output_text

    orig_words = normalize_whitespace(input_text).split()
    cwords = _collect_compound_words(body)
    if not cwords or not orig_words:
        return output_text

    pred_words = [cw.word for cw in cwords]
    if pred_words == orig_words:
        return match.group(0)

    # Map each compound word index to its desired replacement string (None = unchanged).
    replacements: list[str | None] = [None] * len(cwords)
    prefix_inserts: dict[int, list[str]] = {}
    suffix_inserts: dict[int, list[str]] = {}

    matcher = difflib.SequenceMatcher(None, pred_words, orig_words, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            n_pred = i2 - i1
            n_orig = j2 - j1
            if n_pred == n_orig:
                for k in range(n_pred):
                    replacements[i1 + k] = orig_words[j1 + k]
            elif n_pred < n_orig:
                for k in range(n_pred - 1):
                    replacements[i1 + k] = orig_words[j1 + k]
                replacements[i2 - 1] = " ".join(orig_words[j1 + n_pred - 1 : j2])
            else:
                for k in range(n_orig):
                    replacements[i1 + k] = orig_words[j1 + k]
                for k in range(n_orig, n_pred):
                    replacements[i1 + k] = ""
        elif tag == "delete":
            for idx in range(i1, i2):
                replacements[idx] = ""
        elif tag == "insert":
            added = orig_words[j1:j2]
            if i1 < len(cwords):
                prefix_inserts.setdefault(i1, []).extend(added)
            else:
                suffix_inserts.setdefault(len(cwords) - 1, []).extend(added)

    # Collect per-(element, attr) character edits.
    edits: dict[tuple[int, str], tuple[ET.Element, str, list[tuple[int, int, str]]]] = {}

    def add_edit(piece: TextPiece, new_str: str) -> None:
        if new_str == piece.text:
            return
        key = (id(piece.owner), piece.attr)
        if key not in edits:
            edits[key] = (piece.owner, piece.attr, [])
        edits[key][2].append((piece.start, piece.end, new_str))

    for idx, cw in enumerate(cwords):
        pre = " ".join(prefix_inserts[idx]) + " " if idx in prefix_inserts else ""
        suf = " " + " ".join(suffix_inserts[idx]) if idx in suffix_inserts else ""
        rep = replacements[idx]

        if rep is None and not pre and not suf:
            continue

        if rep is None:
            if pre:
                add_edit(cw.pieces[0], pre + cw.pieces[0].text)
            if suf:
                add_edit(cw.pieces[-1], cw.pieces[-1].text + suf)
            continue

        if rep == "":
            # Word deleted; still emit any prefix/suffix attached to this slot.
            carry = (pre + suf).strip()
            add_edit(cw.pieces[0], carry)
            for extra_piece in cw.pieces[1:]:
                add_edit(extra_piece, "")
            continue

        # Preserve inline tag boundaries when only trailing punctuation changed (e.g. "<persName>Weber</persName>" -> "Weber.").
        if len(cw.pieces) == 1 and cw.pieces[0].attr == "text" and cw.pieces[0].owner.tag in ("persName", "placeName"):
            p0 = cw.pieces[0]
            if rep.startswith(p0.text) and re.fullmatch(r"[.,;:!?]+", rep[len(p0.text):]):
                punct = rep[len(p0.text):]
                el = p0.owner
                el.tail = punct + (el.tail or "")
                if pre:
                    add_edit(p0, pre + p0.text)
                if suf:
                    el.tail = punct + suf + (el.tail[len(punct):] if el.tail else "")
                continue

        # General replacement: place repaired text in first piece, blank remaining pieces of the compound word.
        add_edit(cw.pieces[0], pre + rep + suf)
        for extra_piece in cw.pieces[1:]:
            add_edit(extra_piece, "")

    for owner, attr, spans in edits.values():
        val = getattr(owner, attr) or ""
        for start, end, repl in sorted(spans, key=lambda x: x[0], reverse=True):
            val = val[:start] + repl + val[end:]
        val = re.sub(r"[ \t]{2,}", " ", val)
        setattr(owner, attr, val)

    return ET.tostring(root, encoding="unicode")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply word-alignment text repair to TEI predictions.")
    parser.add_argument("--data", required=True, help="Gold JSONL containing `id` and `input`")
    parser.add_argument("--predictions", required=True, help="Model predictions JSONL (`id`, `output`)")
    parser.add_argument("--out", required=True, help="Output path for repaired predictions JSONL")
    args = parser.parse_args()

    gold_rows = [json.loads(ln) for ln in Path(args.data).open(encoding="utf-8") if ln.strip()]
    pred_rows = [json.loads(ln) for ln in Path(args.predictions).open(encoding="utf-8") if ln.strip()]
    input_by_id = {r["id"]: r["input"] for r in gold_rows}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for pred in pred_rows:
            inp = input_by_id.get(pred["id"], "")
            repaired = repair_tei_output(inp, pred["output"]) if inp else pred["output"]
            fh.write(json.dumps({"id": pred["id"], "output": repaired}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
