"""Build a frozen 50-letter out-of-domain test set from edition humboldt digital (CC BY-SA 4.0).

Source: edition humboldt digital v12.0.0 (Berlin-Brandenburgische Akademie der
Wissenschaften, https://github.com/telota/edition-humboldt-digital,
DOI: 10.5281/zenodo.10457931, license: CC BY-SA 4.0).

Applies the exact plain-text and TEI subset reduction rules from `wega_parser.py`
(diplomatic readings `abbr`/`sic`/`orig`, drop editorial elements including
`supplied` and `note`, preserve line breaks), restricts to German 1800-1899 letters
whose plain-text length falls inside the WeGA test.jsonl range [412, 5239] chars,
and draws 50 letters deterministically with seed 42.

Usage:
  python3 competition/data/build_humboldt_ood.py \
    --humboldt-dir data/humboldt_download/data/letter \
    --out-dir data/humboldt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
COMPETITION_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(COMPETITION_DIR))

import wega_parser as wp  # noqa: E402
from tei_spec import (  # noqa: E402
    ALLOWED_ELEMENTS,
    ENTITY_ELEMENTS,
    STRUCT_WITH_SIGNED,
    extract_body_items,
    normalize_whitespace,
    plain_lines_from_tei_body,
    plain_text_from_tei_body,
    strip_tei_body,
)
from wega_header import TEI_NS, extract_grounded_header  # noqa: E402


def parse_humboldt_letter(xml_path: Path, min_chars: int, max_chars: int) -> dict | None:
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None

    lang_el = root.find(f".//{TEI_NS}langUsage/{TEI_NS}language")
    lang = lang_el.get("ident") if lang_el is not None else ""
    if lang not in ("deu", "de"):
        return None

    body = root.find(f".//{TEI_NS}text/{TEI_NS}body")
    if body is None:
        return None

    sent = root.find(f".//{TEI_NS}correspAction[@type='sent']")
    date_el = sent.find(f"{TEI_NS}date") if sent is not None else None
    when_any = ""
    if date_el is not None:
        when_any = (
            date_el.get("when")
            or date_el.get("from")
            or date_el.get("notBefore")
            or date_el.get("notAfter")
            or ""
        )
    yr_str = when_any[:4]
    if not (yr_str.isdigit() and 1800 <= int(yr_str) <= 1899):
        return None

    reduced_div = wp._build_reduced_body_tree(body)
    body_inner_xml = wp._serialize_element(reduced_div)
    if not body_inner_xml.strip():
        return None

    grounded_header = extract_grounded_header(root, body)
    target_tei = wp.format_tei_document(grounded_header, body_inner_xml)

    parsed_root = ET.fromstring(target_tei)
    used_tags = {el.tag for el in parsed_root.iter()}
    assert used_tags <= ALLOWED_ELEMENTS, f"{xml_path.name}: disallowed {used_tags - ALLOWED_ELEMENTS}"
    parsed_body = parsed_root.find(".//body")
    assert parsed_body is not None

    input_text = strip_tei_body(parsed_body)
    if not (min_chars <= len(input_text) <= max_chars):
        return None

    assert plain_text_from_tei_body(parsed_body) == normalize_whitespace(input_text), xml_path.name
    assert plain_lines_from_tei_body(parsed_body) == input_text, xml_path.name

    letter_id = xml_path.stem
    gold_items = [[tag, txt] for tag, txt in extract_body_items(parsed_body, STRUCT_WITH_SIGNED | ENTITY_ELEMENTS)]
    signed_count = sum(1 for t, _ in gold_items if t == "signed")
    has_org = body.find(f".//{TEI_NS}orgName") is not None

    return {
        "id": letter_id,
        "source_file": f"letter/{xml_path.name}",
        "edition": "edition humboldt digital v12.0.0 (CC BY-SA 4.0)",
        "year": int(yr_str),
        "is_gate": False,
        "input": input_text,
        "target": target_tei,
        "gold_header": grounded_header,
        "gold_items": gold_items,
        "signed_count": signed_count,
        "has_orgName": has_org,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen 50-letter Humboldt OOD test set.")
    parser.add_argument("--humboldt-dir", type=Path, required=True, help="Directory with Humboldt letter XML files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--min-chars", type=int, default=412, help="Min plain-text chars (matches WeGA test.jsonl min)")
    parser.add_argument("--max-chars", type=int, default=5239, help="Max plain-text chars (matches WeGA test.jsonl max)")
    parser.add_argument("--count", type=int, default=50, help="Number of letters to sample")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    args = parser.parse_args()

    eligible: list[dict] = []
    for p in sorted(args.humboldt_dir.rglob("*.xml")):
        row = parse_humboldt_letter(p, args.min_chars, args.max_chars)
        if row is not None:
            eligible.append(row)

    assert len(eligible) >= args.count, f"Only {len(eligible)} eligible letters"
    rng = random.Random(args.seed)
    sampled = sorted(rng.sample(eligible, args.count), key=lambda r: r["id"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / f"humboldt_{args.count}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in sampled:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    lens = sorted(len(r["input"]) for r in sampled)
    manifest = {
        "source": "edition humboldt digital v12.0.0 (BBAW, DOI 10.5281/zenodo.10457931)",
        "license": "CC-BY-SA-4.0",
        "selection": {
            "language": "deu",
            "years": "1800-1899",
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "seed": args.seed,
            "count": args.count,
        },
        "eligible_total": len(eligible),
        "input_chars_min": lens[0],
        "input_chars_median": lens[len(lens) // 2],
        "input_chars_max": lens[-1],
        "total_input_words": sum(len(normalize_whitespace(r["input"]).split()) for r in sampled),
        "signed_gold_count": sum(r["signed_count"] for r in sampled),
        "docs_with_orgName": sum(1 for r in sampled if r["has_orgName"]),
        "ids": [r["id"] for r in sampled],
        "sha256": {out_jsonl.name: sha},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
