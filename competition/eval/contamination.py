"""Check exact, 13-gram, and addressee contamination across dataset splits.

Usage:
  python3 competition/eval/contamination.py \
    --data-dir data/processed \
    --out-json checkpoint1/contamination_report.json \
    --out-md checkpoint1/contamination_report.md
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path


def norm_ws(text: str) -> str:
    return " ".join(text.split())


def norm_alnum_tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-zäöüß]+", text.lower())


def canonicalize_person_name(name: str) -> str:
    cleaned = norm_ws(name).lower().replace(",", " ")
    tokens = sorted(t.strip(".:;") for t in cleaned.split() if t.strip(".:;"))
    return " ".join(tokens)


def word_ngrams(tokens: list[str], n: int = 13) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def check_pair(
    name_a: str,
    rows_a: list[dict],
    name_b: str,
    rows_b: list[dict],
    ngram_size: int = 13,
) -> dict:
    ids_a = {r["id"] for r in rows_a}
    ids_b = {r["id"] for r in rows_b}

    keys_a = {k for r in rows_a for k in r.get("addressee_keys", [])}
    keys_b = {k for r in rows_b for k in r.get("addressee_keys", [])}
    names_a = {
        canonicalize_person_name(n)
        for r in rows_a
        for n in r.get("addressee_names", [])
        if canonicalize_person_name(n)
    }
    names_b = {
        canonicalize_person_name(n)
        for r in rows_b
        for n in r.get("addressee_names", [])
        if canonicalize_person_name(n)
    }

    raw_a = {r["input"] for r in rows_a}
    norm_a = {norm_ws(r["input"]) for r in rows_a}
    alnum_a = {" ".join(norm_alnum_tokens(r["input"])) for r in rows_a}

    exact_raw = sum(1 for r in rows_b if r["input"] in raw_a)
    exact_norm = sum(1 for r in rows_b if norm_ws(r["input"]) in norm_a)
    exact_alnum = sum(1 for r in rows_b if " ".join(norm_alnum_tokens(r["input"])) in alnum_a)

    # Index 13-grams from split A (both whitespace tokens and lowercased alnum tokens).
    ws_ngrams_a: dict[tuple[str, ...], list[str]] = collections.defaultdict(list)
    alnum_ngrams_a: dict[tuple[str, ...], list[str]] = collections.defaultdict(list)
    for r in rows_a:
        for ng in word_ngrams(norm_ws(r["input"]).split(), ngram_size):
            ws_ngrams_a[ng].append(r["id"])
        for ng in word_ngrams(norm_alnum_tokens(r["input"]), ngram_size):
            alnum_ngrams_a[ng].append(r["id"])

    ws_total_b = 0
    ws_shared_b = 0
    ws_docs_with_overlap: list[dict] = []

    alnum_total_b = 0
    alnum_shared_b = 0
    alnum_docs_with_overlap: list[dict] = []

    for r in rows_b:
        ng_ws = word_ngrams(norm_ws(r["input"]).split(), ngram_size)
        ws_total_b += len(ng_ws)
        hits_ws = sorted(ng for ng in ng_ws if ng in ws_ngrams_a)
        if hits_ws:
            ws_shared_b += len(hits_ws)
            ws_docs_with_overlap.append({
                "doc_b": r["id"],
                "shared_ngrams": len(hits_ws),
                "total_ngrams": len(ng_ws),
                "sample_phrase": " ".join(hits_ws[0]),
                "matching_docs_a": sorted(set(ws_ngrams_a[hits_ws[0]]))[:5],
            })

        ng_al = word_ngrams(norm_alnum_tokens(r["input"]), ngram_size)
        alnum_total_b += len(ng_al)
        hits_al = sorted(ng for ng in ng_al if ng in alnum_ngrams_a)
        if hits_al:
            alnum_shared_b += len(hits_al)
            alnum_docs_with_overlap.append({
                "doc_b": r["id"],
                "shared_ngrams": len(hits_al),
                "total_ngrams": len(ng_al),
                "sample_phrase": " ".join(hits_al[0]),
                "matching_docs_a": sorted(set(alnum_ngrams_a[hits_al[0]]))[:5],
            })

    return {
        "pair": f"{name_a}_vs_{name_b}",
        "count_a": len(rows_a),
        "count_b": len(rows_b),
        "id_overlap": len(ids_a & ids_b),
        "addressee_key_overlap": sorted(keys_a & keys_b),
        "addressee_name_overlap": sorted(names_a & names_b),
        "exact_raw_matches": exact_raw,
        "exact_norm_ws_matches": exact_norm,
        "exact_alnum_matches": exact_alnum,
        "ngram_size": ngram_size,
        "ws_13gram_total_b": ws_total_b,
        "ws_13gram_shared_b": ws_shared_b,
        "ws_13gram_shared_pct": round(100.0 * ws_shared_b / max(1, ws_total_b), 6),
        "ws_13gram_docs_b_with_overlap": len(ws_docs_with_overlap),
        "ws_13gram_overlap_details": ws_docs_with_overlap[:15],
        "alnum_13gram_total_b": alnum_total_b,
        "alnum_13gram_shared_b": alnum_shared_b,
        "alnum_13gram_shared_pct": round(100.0 * alnum_shared_b / max(1, alnum_total_b), 6),
        "alnum_13gram_docs_b_with_overlap": len(alnum_docs_with_overlap),
        "alnum_13gram_overlap_details": alnum_docs_with_overlap[:15],
    }


def format_markdown(results: list[dict]) -> str:
    lines = [
        "# Contamination check report",
        "",
        "| Pair | ID overlap | Addressee key overlap | Addressee name overlap | Exact matches | Shared 13-grams (ws) | Docs with ws 13-gram | Shared 13-grams (alnum) | Docs with alnum 13-gram |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['pair']}` | {r['id_overlap']} | {len(r['addressee_key_overlap'])} | "
            f"{len(r['addressee_name_overlap'])} | {r['exact_alnum_matches']} | "
            f"{r['ws_13gram_shared_b']} ({r['ws_13gram_shared_pct']}%) | {r['ws_13gram_docs_b_with_overlap']} | "
            f"{r['alnum_13gram_shared_b']} ({r['alnum_13gram_shared_pct']}%) | {r['alnum_13gram_docs_b_with_overlap']} |"
        )
    lines.append("")
    for r in results:
        if r["alnum_13gram_overlap_details"]:
            lines.append(f"## Shared 13-gram details: `{r['pair']}`")
            lines.append("")
            for d in r["alnum_13gram_overlap_details"]:
                lines.append(
                    f"- `{d['doc_b']}` ({d['shared_ngrams']}/{d['total_ngrams']} 13-grams) "
                    f"matches `{d['matching_docs_a']}`: \"{d['sample_phrase']}\""
                )
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run contamination checks across splits.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--ngram-size", type=int, default=13)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train = [json.loads(ln) for ln in (data_dir / "train.jsonl").open(encoding="utf-8")]
    dev = [json.loads(ln) for ln in (data_dir / "dev.jsonl").open(encoding="utf-8")]
    test = [json.loads(ln) for ln in (data_dir / "test.jsonl").open(encoding="utf-8")]
    example = [json.loads((data_dir / "example.json").read_text(encoding="utf-8"))]

    pairs = [
        ("train", train, "test", test),
        ("train", train, "dev", dev),
        ("dev", dev, "test", test),
        ("example", example, "train", train),
        ("example", example, "dev", dev),
        ("example", example, "test", test),
    ]
    results = [check_pair(na, ra, nb, rb, args.ngram_size) for na, ra, nb, rb in pairs]

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = format_markdown(results)
    Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
