"""Build addressee-disjoint train, dev, and test splits from WeGA v4.14.0 letters (CC BY 4.0).

Usage:
  python3 competition/data/build_dataset.py \
    --wega-dir data/wega_download/unpacked \
    --gate-test gate/gate_test.jsonl \
    --gate-example gate/gate_example.json \
    --out-dir data/processed
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
COMPETITION_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(COMPETITION_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from tei_spec import (  # noqa: E402
    ALLOWED_ELEMENTS,
    SYSTEM_PROMPT,
    normalize_whitespace,
    plain_lines_from_tei_body,
    plain_text_from_tei_body,
    strip_tei_body,
)
from wega_parser import ParsedLetter, parse_wega_letter  # noqa: E402


def canonicalize_person_name(name: str) -> str:
    """Normalize 'Surname, Forename' and 'Forename Surname' to sorted lowercase tokens."""
    cleaned = normalize_whitespace(name).lower().replace(",", " ")
    tokens = sorted(t.strip(".:;") for t in cleaned.split() if t.strip(".:;"))
    return " ".join(tokens)


def build_addressee_components(letters: list[ParsedLetter]) -> list[list[ParsedLetter]]:
    """Group letters into connected components so no addressee key or name spans components."""
    parent = list(range(len(letters)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    token_owner: dict[str, int] = {}
    for idx, letter in enumerate(letters):
        tokens: list[str] = []
        for k in letter.addressee_keys:
            tokens.append(f"KEY:{k}")
        for name in letter.addressee_names:
            cn = canonicalize_person_name(name)
            if cn:
                tokens.append(f"NAME:{cn}")
        for tok in tokens:
            if tok in token_owner:
                union(idx, token_owner[tok])
            else:
                token_owner[tok] = idx

    groups: dict[int, list[ParsedLetter]] = collections.defaultdict(list)
    for idx, letter in enumerate(letters):
        groups[find(idx)].append(letter)
    return list(groups.values())


def select_stratified_test(
    gate_letters: list[ParsedLetter],
    pool: list[ParsedLetter],
    target_size: int,
    seed: int,
) -> tuple[list[ParsedLetter], list[ParsedLetter]]:
    """Fill test up to target_size by round-robin sampling across addressees in pool."""
    rng = random.Random(seed)
    need = target_size - len(gate_letters)
    assert need >= 0, f"gate_letters ({len(gate_letters)}) exceeds target_size ({target_size})"
    assert len(pool) >= need, f"test pool ({len(pool)}) smaller than needed ({need})"

    by_key: dict[str, list[ParsedLetter]] = collections.defaultdict(list)
    for lt in pool:
        by_key[lt.addressee_keys[0]].append(lt)
    for key in by_key:
        rng.shuffle(by_key[key])

    # Round-robin across addressees, starting with smaller addressees first for broad coverage.
    ordered_keys = sorted(by_key.keys(), key=lambda k: (len(by_key[k]), k))
    selected: list[ParsedLetter] = []
    selected_ids: set[str] = set()

    while len(selected) < need:
        progressed = False
        for key in ordered_keys:
            if len(selected) >= need:
                break
            if by_key[key]:
                cand = by_key[key].pop()
                selected.append(cand)
                selected_ids.add(cand.letter_id)
                progressed = True
        if not progressed:
            break

    assert len(selected) == need, f"Selected {len(selected)} != {need}"
    overflow = [lt for lt in pool if lt.letter_id not in selected_ids]
    test_letters = sorted(gate_letters + selected, key=lambda x: x.letter_id)
    return test_letters, sorted(overflow, key=lambda x: x.letter_id)


def select_dev_components(
    components: list[list[ParsedLetter]],
    target_size: int,
    seed: int,
    max_comp_size: int = 25,
) -> tuple[list[list[ParsedLetter]], list[list[ParsedLetter]]]:
    """Select whole addressee components summing to exact target_size for dev."""
    rng = random.Random(seed)
    indexed = list(enumerate(components))
    # Sort deterministically by first letter_id before shuffling so seed fully fixes choice.
    indexed.sort(key=lambda pair: min(lt.letter_id for lt in pair[1]))
    rng.shuffle(indexed)

    eligible = [(i, c) for i, c in indexed if len(c) <= max_comp_size]
    # Dynamic programming subset-sum to hit exact target_size cleanly.
    dp: dict[int, list[int]] = {0: []}
    for comp_idx, comp in eligible:
        sz = len(comp)
        updates: dict[int, list[int]] = {}
        for cur_sum, chosen in dp.items():
            nxt = cur_sum + sz
            if nxt <= target_size and nxt not in dp and nxt not in updates:
                updates[nxt] = chosen + [comp_idx]
        dp.update(updates)
        if target_size in dp:
            break

    assert target_size in dp, f"Could not form exact dev split of size {target_size}"
    chosen_set = set(dp[target_size])
    dev_comps = [c for i, c in enumerate(components) if i in chosen_set]
    train_comps = [c for i, c in enumerate(components) if i not in chosen_set]
    return dev_comps, train_comps


def letter_to_eval_record(lt: ParsedLetter, is_gate: bool) -> dict:
    return {
        "id": lt.letter_id,
        "source_file": lt.source_file,
        "year": lt.year,
        "is_gate": is_gate,
        "addressee_keys": lt.addressee_keys,
        "addressee_names": lt.addressee_names,
        "input": lt.input_text,
        "target": lt.target_tei,
        "gold_header": lt.gold_header,
        "gold_items": lt.gold_items,
    }


def letter_to_sft_record(lt: ParsedLetter) -> dict:
    return {
        "id": lt.letter_id,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": lt.input_text},
            {"role": "assistant", "content": lt.target_tei},
        ],
    }


def verify_row_invariants(row: dict) -> None:
    root = ET.fromstring(row["target"])
    tags = {el.tag for el in root.iter()}
    assert tags <= ALLOWED_ELEMENTS, f"{row['id']}: disallowed tags {tags - ALLOWED_ELEMENTS}"
    body = root.find(".//body")
    assert body is not None, f"{row['id']}: missing <body>"
    stripped = strip_tei_body(body)
    assert stripped == row["input"], f"{row['id']}: stripped target != input"
    assert normalize_whitespace(stripped) == normalize_whitespace(row["input"])
    assert plain_text_from_tei_body(body) == normalize_whitespace(row["input"]), (
        f"{row['id']}: plain XML extraction words != input"
    )
    assert plain_lines_from_tei_body(body) == row["input"], (
        f"{row['id']}: plain XML extraction lines != input"
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_summary(rows: list[dict]) -> dict:
    in_lens = [len(r["input"]) for r in rows]
    tgt_lens = [len(r["target"]) for r in rows]
    hdr_cov = {
        k: sum(1 for r in rows if r["gold_header"].get(k))
        for k in ("when", "place", "sender", "addressee")
    }
    addr_keys = {k for r in rows for k in r["addressee_keys"]}
    tag_counts = collections.Counter(t for r in rows for t, _ in r["gold_items"])
    return {
        "count": len(rows),
        "unique_addressee_keys": len(addr_keys),
        "input_chars_median": int(statistics.median(in_lens)) if in_lens else 0,
        "input_chars_max": max(in_lens) if in_lens else 0,
        "target_chars_median": int(statistics.median(tgt_lens)) if tgt_lens else 0,
        "target_chars_max": max(tgt_lens) if tgt_lens else 0,
        "approx_sft_tokens_total": int(sum(len(SYSTEM_PROMPT) + len(r["input"]) + len(r["target"]) for r in rows) / 3.5),
        "header_field_counts": hdr_cov,
        "gold_item_counts": dict(tag_counts),
    }


def write_review_sample(path: Path, train_rows: list[dict], seed: int, count: int = 20) -> None:
    rng = random.Random(seed)
    sample = rng.sample(train_rows, min(count, len(train_rows)))
    lines = [
        "# Manual review sample: 20 random training rows",
        "",
        f"Seed: {seed}. Total training rows: {len(train_rows)}.",
        "",
    ]
    for idx, row in enumerate(sample, 1):
        lines.extend([
            f"## {idx}. {row['id']} ({row['year']}, addressees={row['addressee_keys']})",
            "",
            f"- Grounded header: `{json.dumps(row['gold_header'], ensure_ascii=False)}`",
            f"- Input chars: {len(row['input'])}, Target chars: {len(row['target'])}",
            "",
            "### Input",
            "```text",
            row["input"],
            "```",
            "",
            "### Target TEI",
            "```xml",
            row["target"],
            "```",
            "",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WeGA TEI dataset splits.")
    parser.add_argument("--wega-dir", required=True, help="Unpacked WeGA v4.14.0 root directory")
    parser.add_argument("--gate-test", required=True, help="Path to gate_test.jsonl")
    parser.add_argument("--gate-example", required=True, help="Path to gate_example.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for processed dataset")
    parser.add_argument("--test-size", type=int, default=150)
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gate_ids = {json.loads(ln)["id"] for ln in open(args.gate_test, encoding="utf-8") if ln.strip()}
    example_id = json.load(open(args.gate_example, encoding="utf-8"))["id"]

    xml_files = sorted(glob.glob(os.path.join(args.wega_dir, "letters", "*", "*.xml")))
    parsed: list[ParsedLetter] = []
    for path in xml_files:
        lt = parse_wega_letter(path, min_chars=args.min_chars, max_chars=args.max_chars)
        if lt is not None:
            parsed.append(lt)

    by_id = {lt.letter_id: lt for lt in parsed}
    missing_gate = gate_ids - set(by_id.keys())
    assert not missing_gate, f"Gate IDs missing from eligible set: {sorted(missing_gate)}"
    assert example_id in by_id, f"Example ID {example_id} missing from eligible set"

    # Build addressee connected components over ALL eligible letters (including example_id)
    # so example_id's addressee is guaranteed to stay inside the test component, never train/dev.
    components = build_addressee_components(parsed)
    test_comp_letters: list[ParsedLetter] = []
    non_test_comps: list[list[ParsedLetter]] = []
    for comp in components:
        comp_ids = {lt.letter_id for lt in comp}
        if (comp_ids & gate_ids) or (example_id in comp_ids):
            test_comp_letters.extend(comp)
        else:
            non_test_comps.append(comp)

    example_letter = by_id[example_id]
    gate_letters = [lt for lt in test_comp_letters if lt.letter_id in gate_ids]
    test_pool = [
        lt for lt in test_comp_letters if lt.letter_id not in gate_ids and lt.letter_id != example_id
    ]
    test_letters, overflow_letters = select_stratified_test(
        gate_letters, test_pool, target_size=args.test_size, seed=args.seed
    )

    dev_comps, train_comps = select_dev_components(
        non_test_comps, target_size=args.dev_size, seed=args.seed
    )
    dev_letters = sorted([lt for c in dev_comps for lt in c], key=lambda x: x.letter_id)
    train_letters = sorted([lt for c in train_comps for lt in c], key=lambda x: x.letter_id)

    # Strict disjointness checks on IDs, addressee keys, and canonicalized addressee names.
    split_map = {"train": train_letters, "dev": dev_letters, "test": test_letters}
    for name_a, list_a in split_map.items():
        ids_a = {lt.letter_id for lt in list_a}
        assert example_id not in ids_a, f"example_id leaked into {name_a}"
        keys_a = {k for lt in list_a for k in lt.addressee_keys}
        names_a = {canonicalize_person_name(n) for lt in list_a for n in lt.addressee_names if canonicalize_person_name(n)}
        for name_b, list_b in split_map.items():
            if name_a >= name_b:
                continue
            ids_b = {lt.letter_id for lt in list_b}
            keys_b = {k for lt in list_b for k in lt.addressee_keys}
            names_b = {canonicalize_person_name(n) for lt in list_b for n in lt.addressee_names if canonicalize_person_name(n)}
            assert not (ids_a & ids_b), f"ID overlap {name_a}/{name_b}: {ids_a & ids_b}"
            assert not (keys_a & keys_b), f"Addressee key overlap {name_a}/{name_b}: {keys_a & keys_b}"
            assert not (names_a & names_b), f"Addressee name overlap {name_a}/{name_b}: {names_a & names_b}"

    # Verify example addressees never appear in train or dev.
    ex_keys = set(example_letter.addressee_keys)
    for split_name in ("train", "dev"):
        split_keys = {k for lt in split_map[split_name] for k in lt.addressee_keys}
        assert not (ex_keys & split_keys), f"Example addressee leaked into {split_name}"

    # Build records and verify per-row XML and text-fidelity invariants.
    example_row = letter_to_eval_record(example_letter, is_gate=False)
    verify_row_invariants(example_row)

    train_rows = [letter_to_eval_record(lt, is_gate=False) for lt in train_letters]
    dev_rows = [letter_to_eval_record(lt, is_gate=False) for lt in dev_letters]
    test_rows = [letter_to_eval_record(lt, is_gate=(lt.letter_id in gate_ids)) for lt in test_letters]
    for row in train_rows + dev_rows + test_rows:
        verify_row_invariants(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "example.json").write_text(json.dumps(example_row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "dev.jsonl", dev_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)
    write_jsonl(out_dir / "train_sft.jsonl", [letter_to_sft_record(lt) for lt in train_letters])
    write_jsonl(out_dir / "dev_sft.jsonl", [letter_to_sft_record(lt) for lt in dev_letters])
    write_jsonl(
        out_dir / "excluded_test_overflow.jsonl",
        [
            {"id": lt.letter_id, "addressee_keys": lt.addressee_keys, "addressee_names": lt.addressee_names}
            for lt in overflow_letters
        ],
    )
    write_review_sample(out_dir / "sample_20_train.md", train_rows, seed=args.seed, count=20)

    checksum_files = [
        "example.json",
        "train.jsonl",
        "dev.jsonl",
        "test.jsonl",
        "train_sft.jsonl",
        "dev_sft.jsonl",
        "excluded_test_overflow.jsonl",
    ]
    manifest = {
        "source": "WeGA data package v4.14.0 (Zenodo record 21039464, CC BY 4.0)",
        "selection": {
            "language": "de",
            "years": "1800-1899",
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "seed": args.seed,
        },
        "eligible_total": len(parsed),
        "example_id": example_id,
        "gate_test_ids_included": sum(1 for r in test_rows if r["is_gate"]),
        "excluded_test_addressee_overflow": len(overflow_letters),
        "splits": {
            "train": split_summary(train_rows),
            "dev": split_summary(dev_rows),
            "test": split_summary(test_rows),
            "test_gate_30": split_summary([r for r in test_rows if r["is_gate"]]),
        },
        "sha256": {fn: sha256_file(out_dir / fn) for fn in checksum_files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
