"""Frozen general-skills scorer for IFEval (541 prompts) and GSM8K (500 problems).

Uses official EleutherAI lm-eval IFEval verifiers (prompt-level and instruction-level
strict & loose accuracy) and exact Decimal numeric comparison for GSM8K.

Usage:
  uv run --with lm-eval --with langdetect --with immutabledict --with nltk \
    python3 competition/eval/general_skills.py \
    --ifeval-data data/general_skills/ifeval_541.jsonl \
    --ifeval-preds preds_ifeval.jsonl \
    --gsm8k-data data/general_skills/gsm8k_500.jsonl \
    --gsm8k-preds preds_gsm8k.jsonl \
    --out-summary summary_general_skills.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

GSM8K_USER_TEMPLATE = (
    "Solve the following math problem step by step. "
    "On the final line, write ONLY `#### <number>` with your final numeric answer.\n\n"
    "{question}"
)


def build_ifeval_messages(row: dict) -> list[dict[str, str]]:
    """Canonical chat messages for an IFEval prompt (no system prompt)."""
    return [{"role": "user", "content": row["prompt"]}]


def build_gsm8k_messages(row: dict) -> list[dict[str, str]]:
    """Canonical chat messages for a GSM8K problem (no system prompt)."""
    return [{"role": "user", "content": GSM8K_USER_TEMPLATE.format(question=row["question"])}]


def _parse_decimal(raw: str) -> Decimal | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer: prefer #### <num>, then \\boxed{<num>}, then last number."""
    if not text:
        return None
    m_hash = re.findall(r"####\s*([\-+]?\$?[\d,]+(?:\.\d+)?)", text)
    if m_hash:
        return m_hash[-1].replace("$", "").replace(",", "").strip()
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m_box:
        nums = re.findall(r"[\-+]?[\d,]+(?:\.\d+)?", m_box[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"[\-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def score_gsm8k(rows: list[dict], preds_by_id: dict[str, str]) -> dict:
    n = len(rows)
    correct = 0
    extracted = 0
    for row in rows:
        out = preds_by_id.get(row["id"], "")
        pred_raw = extract_gsm8k_answer(out)
        if pred_raw is not None:
            extracted += 1
        d_pred = _parse_decimal(pred_raw) if pred_raw is not None else None
        d_gold = _parse_decimal(str(row["gold_answer"]))
        if d_pred is not None and d_gold is not None and d_pred == d_gold:
            correct += 1
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / max(1, n), 4),
        "accuracy_pct": round(100.0 * correct / max(1, n), 2),
        "extracted_rate": round(extracted / max(1, n), 4),
    }


def score_ifeval(rows: list[dict], preds_by_key: dict[int, str]) -> dict:
    from lm_eval.tasks.ifeval import utils as ifeval_utils

    n = len(rows)
    prompt_strict = 0
    prompt_loose = 0
    inst_strict_ok = 0
    inst_loose_ok = 0
    inst_total = 0

    for row in rows:
        inp = ifeval_utils.InputExample(
            key=int(row["key"]),
            instruction_id_list=list(row["instruction_id_list"]),
            prompt=row["prompt"],
            kwargs=list(row["kwargs"]),
        )
        resp = preds_by_key.get(int(row["key"]), "")
        out_s = ifeval_utils.test_instruction_following_strict(inp, resp)
        out_l = ifeval_utils.test_instruction_following_loose(inp, resp)
        if out_s.follow_all_instructions:
            prompt_strict += 1
        if out_l.follow_all_instructions:
            prompt_loose += 1
        inst_strict_ok += sum(1 for ok in out_s.follow_instruction_list if ok)
        inst_loose_ok += sum(1 for ok in out_l.follow_instruction_list if ok)
        inst_total += len(out_s.follow_instruction_list)

    return {
        "n_prompts": n,
        "n_instructions": inst_total,
        "prompt_strict_acc": round(prompt_strict / max(1, n), 4),
        "prompt_strict_pct": round(100.0 * prompt_strict / max(1, n), 2),
        "prompt_loose_acc": round(prompt_loose / max(1, n), 4),
        "prompt_loose_pct": round(100.0 * prompt_loose / max(1, n), 2),
        "inst_strict_acc": round(inst_strict_ok / max(1, inst_total), 4),
        "inst_strict_pct": round(100.0 * inst_strict_ok / max(1, inst_total), 2),
        "inst_loose_acc": round(inst_loose_ok / max(1, inst_total), 4),
        "inst_loose_pct": round(100.0 * inst_loose_ok / max(1, inst_total), 2),
    }


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score frozen IFEval 541 and GSM8K 500 predictions.")
    parser.add_argument("--ifeval-data", required=True)
    parser.add_argument("--ifeval-preds", required=True)
    parser.add_argument("--gsm8k-data", required=True)
    parser.add_argument("--gsm8k-preds", required=True)
    parser.add_argument("--model", default="model")
    parser.add_argument("--out-summary", required=True)
    args = parser.parse_args()

    if_rows = load_jsonl(Path(args.ifeval_data))
    if_preds = {int(r["key"]): r["output"] for r in load_jsonl(Path(args.ifeval_preds))}
    gsm_rows = load_jsonl(Path(args.gsm8k_data))
    gsm_preds = {str(r["id"]): r["output"] for r in load_jsonl(Path(args.gsm8k_preds))}

    summary = {
        "model": args.model,
        "ifeval": score_ifeval(if_rows, if_preds),
        "gsm8k": score_gsm8k(gsm_rows, gsm_preds),
        "sha256": {
            "ifeval_data": hashlib.sha256(Path(args.ifeval_data).read_bytes()).hexdigest(),
            "gsm8k_data": hashlib.sha256(Path(args.gsm8k_data).read_bytes()).hexdigest(),
            "scorer": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }
    out_p = Path(args.out_summary)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
