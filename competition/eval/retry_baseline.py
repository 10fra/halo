"""Validate-and-retry baseline for TEI XML letter encoding over OpenAI-compatible vLLM.

Protocol:
  1. Run base one-shot (or load existing initial predictions via `--initial-preds`).
  2. Validate each output: check well-formed <TEI>...</TEI> XML with <body> and
     zero elements outside `ALLOWED_ELEMENTS`.
  3. If validation fails, send the failed output back with one user message stating
     the exact XML parser error or sorted list of disallowed tags, instructing the
     model to return the complete corrected <TEI> XML only. Repeat up to
     `--max-retries` times (default 2), greedy (temperature=0), max_tokens=6000,
     thinking off (`chat_template_kwargs: {"enable_thinking": false}`).
  4. Score the final outputs with `score.py`, then apply deterministic `text_repair`
     and score again. Record exact model call counts.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
COMPETITION_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(COMPETITION_DIR))

from score import call_openai_chat, load_jsonl, score_row, summarize_results  # noqa: E402
from tei_spec import ALLOWED_ELEMENTS, build_chat_messages  # noqa: E402
from text_repair import repair_tei_output  # noqa: E402


def validate_tei_output(output_text: str) -> tuple[bool, str]:
    """Return (is_valid_subset, error_message)."""
    m = re.search(r"<TEI[\s>].*</TEI>", output_text or "", re.S)
    if not m:
        return False, "Output did not contain a complete <TEI>...</TEI> element."
    try:
        root = ET.fromstring(m.group(0))
    except ET.ParseError as exc:
        return False, f"XML parser error: {exc}."
    if root.find(".//body") is None:
        return False, "XML is missing a <body> element."
    disallowed = sorted({el.tag for el in root.iter()} - ALLOWED_ELEMENTS)
    if disallowed:
        return False, f"Disallowed tags outside the allowed TEI subset: {', '.join(disallowed)}."
    return True, ""


def retry_one(
    row: dict,
    initial_output: str | None,
    url: str,
    api_key: str,
    model: str,
    example: dict | None,
    max_retries: int,
    max_tokens: int,
    seed: int,
) -> dict:
    base_msgs = build_chat_messages(row["input"], example=example)
    compat_extra = {"chat_template_kwargs": {"enable_thinking": False}}

    calls = 0
    retry_calls = 0
    if initial_output is None:
        cur_out, _ = call_openai_chat(url, api_key, model, base_msgs, max_tokens, seed, extra_fields=compat_extra)
        calls += 1
    else:
        cur_out = initial_output
        calls += 1  # counts the initial round-0 call

    ok, err = validate_tei_output(cur_out)
    initial_ok = ok
    history = [{"attempt": 0, "ok": ok, "error": err}]

    for attempt in range(1, max_retries + 1):
        if ok:
            break
        feedback = (
            f"Your TEI XML failed validation: {err} "
            "Return the complete corrected <TEI> XML only. Keep every word of the original "
            "transcription verbatim; no comments, no code fences."
        )
        msgs = list(base_msgs) + [
            {"role": "assistant", "content": cur_out},
            {"role": "user", "content": feedback},
        ]
        cur_out, _ = call_openai_chat(url, api_key, model, msgs, max_tokens, seed, extra_fields=compat_extra)
        calls += 1
        retry_calls += 1
        ok, err = validate_tei_output(cur_out)
        history.append({"attempt": attempt, "ok": ok, "error": err})

    return {
        "id": row["id"],
        "output": cur_out,
        "initial_ok": initial_ok,
        "final_ok": ok,
        "calls": calls,
        "retry_calls": retry_calls,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run validate-and-retry TEI baseline.")
    parser.add_argument("--data", required=True, help="Gold JSONL file")
    parser.add_argument("--example", help="Optional 1-shot example JSON")
    parser.add_argument("--initial-preds", help="Optional round-0 predictions JSONL from the same served base model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.data))
    example = json.loads(Path(args.example).read_text(encoding="utf-8")) if args.example else None
    init_by_id: dict[str, str] = {}
    if args.initial_preds:
        init_by_id = {p["id"]: p["output"] for p in load_jsonl(Path(args.initial_preds))}

    api_key = os.environ.get(args.api_key_env, "")
    url = args.base_url.rstrip("/") + "/chat/completions"

    with cf.ThreadPoolExecutor(args.workers) as pool:
        results = list(
            pool.map(
                lambda r: retry_one(
                    r,
                    init_by_id.get(r["id"]),
                    url,
                    api_key,
                    args.model,
                    example,
                    args.max_retries,
                    args.max_tokens,
                    args.seed,
                ),
                rows,
            )
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = args.out_dir / "preds_retry.jsonl"
    rep_path = args.out_dir / "preds_retry_repair.jsonl"
    with preds_path.open("w", encoding="utf-8") as fp, rep_path.open("w", encoding="utf-8") as fr:
        for row, res in zip(rows, results):
            fp.write(json.dumps({"id": row["id"], "output": res["output"]}, ensure_ascii=False) + "\n")
            repaired = repair_tei_output(row["input"], res["output"])
            fr.write(json.dumps({"id": row["id"], "output": repaired}, ensure_ascii=False) + "\n")

    raw_scores = [score_row(r, res["output"]) for r, res in zip(rows, results)]
    rep_preds = load_jsonl(rep_path)
    rep_scores = [score_row(r, p["output"]) for r, p in zip(rows, rep_preds)]

    total_calls = sum(r["calls"] for r in results)
    retry_calls = sum(r["retry_calls"] for r in results)
    n_retried = sum(1 for r in results if r["retry_calls"] > 0)
    n_fixed = sum(1 for r in results if not r["initial_ok"] and r["final_ok"])
    retry1 = sum(1 for r in results if r["retry_calls"] >= 1)
    retry2 = sum(1 for r in results if r["retry_calls"] >= 2)

    call_meta = {
        "data": args.data,
        "example": args.example or None,
        "seed": args.seed,
        "max_retries": args.max_retries,
        "total_model_calls": total_calls,
        "initial_calls": len(rows),
        "retry_calls": retry_calls,
        "retry_1_calls": retry1,
        "retry_2_calls": retry2,
        "letters_retried": n_retried,
        "letters_fixed_by_retry": n_fixed,
    }
    sum_raw = summarize_results(f"{args.model}+retry", raw_scores, extra=call_meta)
    sum_rep = summarize_results(f"{args.model}+retry+repair", rep_scores, extra=call_meta)

    (args.out_dir / "summary_retry.json").write_text(json.dumps(sum_raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "summary_retry_repair.json").write_text(json.dumps(sum_rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.out_dir / "details_retry.jsonl").open("w", encoding="utf-8") as fh:
        for item in raw_scores:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (args.out_dir / "details_retry_repair.jsonl").open("w", encoding="utf-8") as fh:
        for item in rep_scores:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    (args.out_dir / "retry_stats.json").write_text(
        json.dumps(
            {
                **call_meta,
                "per_letter": [
                    {k: r[k] for k in ("id", "initial_ok", "final_ok", "calls", "retry_calls", "history")}
                    for r in results
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"retry": sum_raw, "retry_repair": sum_rep}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
