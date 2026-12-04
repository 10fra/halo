"""Evaluate TEI XML encoding of 19th-century German letters.

Reads any JSONL file containing `input` (plain transcription) and `target`
(gold <TEI> XML), or legacy gate JSONL with `gold_items` and `gold_header`.
Runs greedy decoding (temperature=0 / do_sample=False) via OpenRouter,
OpenAI-compatible endpoints, or local Hugging Face (+ optional LoRA), or
scores existing predictions offline with `--predictions`.

Frozen evaluation prompt protocol:
  - Tuned adapter: zero-shot (training format: system prompt + letter, omit --example).
  - Base model: evaluated both zero-shot (omit --example) and one-shot (--example example.json).
  - Headline comparison: tuned adapter against the better of the two base scores.

Examples:
  # Score archived predictions offline
  python3 competition/eval/score.py --data data.jsonl --predictions preds.jsonl

  # Evaluate base model on OpenRouter (greedy, zero-shot or one-shot)
  OPENROUTER_API_KEY=... python3 competition/eval/score.py \
    --data data/processed/test.jsonl --backend openrouter --model google/gemma-4-26b-a4b-it \
    --out-preds preds_0shot.jsonl --out-summary summary_0shot.json
  OPENROUTER_API_KEY=... python3 competition/eval/score.py \
    --data data/processed/test.jsonl --example data/processed/example.json \
    --backend openrouter --model google/gemma-4-26b-a4b-it \
    --out-preds preds_1shot.jsonl --out-summary summary_1shot.json

  # Evaluate local Hugging Face model + LoRA adapter (greedy, zero-shot training format)
  python3 competition/eval/score.py \
    --data data/processed/test.jsonl \
    --backend hf --model google/gemma-4-26B-A4B-it --adapter /path/to/lora
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import statistics
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
COMPETITION_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(COMPETITION_DIR))

from tei_spec import (  # noqa: E402
    ALLOWED_ELEMENTS,
    ENTITY_ELEMENTS,
    STRUCT_NO_SIGNED,
    STRUCT_WITH_SIGNED,
    build_chat_messages,
    extract_body_items,
    extract_tei_header,
    normalize_whitespace,
    strip_tei_body,
)

HEADER_FIELDS = ("when", "place", "sender", "addressee")


def word_levenshtein(a: list[str], b: list[str]) -> int:
    """Compute word-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, wb in enumerate(b, 1):
            cost = 0 if wa == wb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def multiset_counts(gold: list[tuple[str, str]], pred: list[tuple[str, str]]) -> tuple[int, int, int]:
    cg = collections.Counter(gold)
    cp = collections.Counter(pred)
    tp = sum((cg & cp).values())
    return tp, sum(cg.values()), sum(cp.values())


def norm_header_text(val: str) -> str:
    return normalize_whitespace(val).strip(".,;:!? ").lower()


def extract_gold(row: dict) -> tuple[dict[str, str], list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Extract (gold_header, struct_no_signed, struct_with_signed, entities) from target XML or legacy fields."""
    if row.get("target"):
        root = ET.fromstring(row["target"])
        body = root.find(".//body")
        assert body is not None, f"Row {row.get('id')} target missing <body>"
        hdr = extract_tei_header(root)
        s_no = extract_body_items(body, STRUCT_NO_SIGNED)
        s_with = extract_body_items(body, STRUCT_WITH_SIGNED)
        ents = extract_body_items(body, ENTITY_ELEMENTS)
        return hdr, s_no, s_with, ents

    # Legacy gate_test.jsonl fallback.
    hdr = {k: (row.get("gold_header") or {}).get(k, "") for k in HEADER_FIELDS}
    items = [(t, normalize_whitespace(v)) for t, v in row.get("gold_items", []) if normalize_whitespace(v)]
    s_no = [x for x in items if x[0] in STRUCT_NO_SIGNED]
    s_with = [x for x in items if x[0] in STRUCT_WITH_SIGNED]
    ents = [x for x in items if x[0] in ENTITY_ELEMENTS]
    return hdr, s_no, s_with, ents


def score_row(row: dict, output_text: str) -> dict:
    """Score one prediction against one gold row."""
    gold_hdr, g_struct_no, g_struct_with, g_ent = extract_gold(row)
    in_words = normalize_whitespace(row["input"]).split()
    n_in_words = len(in_words)

    res: dict = {
        "id": row.get("id", ""),
        "wellformed": False,
        "allowed": False,
        "valid_subset": False,
        "input_words": n_in_words,
        "bow_edited_words": n_in_words,
        "has_silent_edit": True,
        "legacy_iter_bow_edited_words": n_in_words,
        "legacy_iter_has_silent_edit": True,
        "exact_word_sequence": False,
        "word_drift": 1.0,
        "struct_no_signed": (0, len(g_struct_no), 0),
        "struct_with_signed": (0, len(g_struct_with), 0),
        "entity": (0, len(g_ent), 0),
        "persName": (0, sum(1 for t, _ in g_ent if t == "persName"), 0),
        "placeName": (0, sum(1 for t, _ in g_ent if t == "placeName"), 0),
        "signed_gold": sum(1 for t, _ in g_struct_with if t == "signed"),
        "signed_pred": 0,
        "header": {
            k: {"gold": bool(gold_hdr.get(k)), "pred": False, "exact": False, "soft": False}
            for k in HEADER_FIELDS
        },
    }

    match = re.search(r"<TEI[\s>].*</TEI>", output_text or "", re.S)
    if not match:
        return res
    try:
        root = ET.fromstring(match.group(0))
    except ET.ParseError:
        return res

    res["wellformed"] = True
    tags = {el.tag for el in root.iter()}
    res["allowed"] = tags <= ALLOWED_ELEMENTS
    body = root.find(".//body")
    res["valid_subset"] = res["wellformed"] and res["allowed"] and (body is not None)

    if body is not None:
        out_words = normalize_whitespace(strip_tei_body(body)).split()
        c_in = collections.Counter(in_words)
        c_out = collections.Counter(out_words)
        bow_diff = sum((c_in - c_out).values()) + sum((c_out - c_in).values())
        res["bow_edited_words"] = bow_diff
        res["has_silent_edit"] = bow_diff > 0
        res["exact_word_sequence"] = in_words == out_words
        res["word_drift"] = word_levenshtein(in_words, out_words) / max(1, n_in_words)

        out_words_iter = normalize_whitespace("".join(body.itertext())).split()
        c_iter = collections.Counter(out_words_iter)
        iter_diff = sum((c_in - c_iter).values()) + sum((c_iter - c_in).values())
        res["legacy_iter_bow_edited_words"] = iter_diff
        res["legacy_iter_has_silent_edit"] = iter_diff > 0

        p_struct_no = extract_body_items(body, STRUCT_NO_SIGNED)
        p_struct_with = extract_body_items(body, STRUCT_WITH_SIGNED)
        p_ent = extract_body_items(body, ENTITY_ELEMENTS)

        res["struct_no_signed"] = multiset_counts(g_struct_no, p_struct_no)
        res["struct_with_signed"] = multiset_counts(g_struct_with, p_struct_with)
        res["entity"] = multiset_counts(g_ent, p_ent)
        res["persName"] = multiset_counts(
            [x for x in g_ent if x[0] == "persName"],
            [x for x in p_ent if x[0] == "persName"],
        )
        res["placeName"] = multiset_counts(
            [x for x in g_ent if x[0] == "placeName"],
            [x for x in p_ent if x[0] == "placeName"],
        )
        res["signed_pred"] = sum(1 for t, _ in p_struct_with if t == "signed")

    pred_hdr = extract_tei_header(root)
    for k in HEADER_FIELDS:
        want = (gold_hdr.get(k) or "").strip()
        got = (pred_hdr.get(k) or "").strip()
        g_pres = bool(want)
        p_pres = bool(got)
        if k == "when":
            exact = g_pres and p_pres and (got == want)
            soft = exact
        else:
            nw, ng = norm_header_text(want), norm_header_text(got)
            exact = g_pres and p_pres and (nw == ng)
            want_primary = norm_header_text(want.split(",")[0])
            soft = g_pres and p_pres and (exact or (want_primary in ng) or (ng in nw))
        res["header"][k] = {"gold": g_pres, "pred": p_pres, "exact": exact, "soft": soft}

    return res


def prf(tp: int, g: int, p: int) -> dict[str, float]:
    prec = tp / p if p > 0 else 0.0
    rec = tp / g if g > 0 else 0.0
    f1 = (2 * tp / (g + p)) if (g + p) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "gold": g, "pred": p}


def summarize_results(model_label: str, results: list[dict], extra: dict | None = None) -> dict:
    n = len(results)
    assert n > 0, "No rows to score"
    total_words = sum(r["input_words"] for r in results)

    def agg_key(key: str) -> dict[str, float]:
        tp = sum(r[key][0] for r in results)
        g = sum(r[key][1] for r in results)
        p = sum(r[key][2] for r in results)
        return prf(tp, g, p)

    hdr_summary: dict[str, dict] = {}
    tot_h_tp = tot_h_g = tot_h_p = 0
    for k in HEADER_FIELDS:
        g_cnt = sum(1 for r in results if r["header"][k]["gold"])
        p_cnt = sum(1 for r in results if r["header"][k]["pred"])
        exact_tp = sum(1 for r in results if r["header"][k]["exact"])
        soft_tp = sum(1 for r in results if r["header"][k]["soft"])
        unstated = n - g_cnt
        halluc = sum(1 for r in results if (not r["header"][k]["gold"]) and r["header"][k]["pred"])
        tot_h_tp += exact_tp
        tot_h_g += g_cnt
        tot_h_p += p_cnt
        hdr_summary[k] = {
            "stated_count": g_cnt,
            "pred_count": p_cnt,
            "recall_exact": round(exact_tp / g_cnt, 4) if g_cnt else None,
            "precision_exact": round(exact_tp / p_cnt, 4) if p_cnt else None,
            "f1_exact": round(2 * exact_tp / (g_cnt + p_cnt), 4) if (g_cnt + p_cnt) else None,
            "recall_soft": round(soft_tp / g_cnt, 4) if g_cnt else None,
            "unstated_count": unstated,
            "hallucination_rate_unstated": round(halluc / unstated, 4) if unstated else None,
        }

    drifts = [r["word_drift"] for r in results]
    silent_letters = sum(1 for r in results if r["has_silent_edit"])
    edited_words = sum(r["bow_edited_words"] for r in results)
    iter_silent_letters = sum(1 for r in results if r["legacy_iter_has_silent_edit"])
    iter_edited_words = sum(r["legacy_iter_bow_edited_words"] for r in results)

    summary = {
        "model": model_label,
        "n": n,
        "total_input_words": total_words,
        "wellformed_rate": round(sum(r["wellformed"] for r in results) / n, 4),
        "valid_tei_subset_rate": round(sum(r["valid_subset"] for r in results) / n, 4),
        "letters_with_silent_edits": silent_letters,
        "letters_with_silent_edits_rate": round(silent_letters / n, 4),
        "edited_words_per_1k": round(1000.0 * edited_words / max(1, total_words), 2),
        "legacy_itertext_letters_with_edits": iter_silent_letters,
        "legacy_itertext_edited_words_per_1k": round(1000.0 * iter_edited_words / max(1, total_words), 2),
        "exact_word_sequence_rate": round(sum(r["exact_word_sequence"] for r in results) / n, 4),
        "median_word_drift": round(statistics.median(drifts), 4),
        "drift_le_1pct_rate": round(sum(d <= 0.01 for d in drifts) / n, 4),
        "struct_no_signed": agg_key("struct_no_signed"),
        "struct_with_signed": agg_key("struct_with_signed"),
        "entity": agg_key("entity"),
        "persName": agg_key("persName"),
        "placeName": agg_key("placeName"),
        "signed_gold_count": sum(r["signed_gold"] for r in results),
        "signed_pred_count": sum(r["signed_pred"] for r in results),
        "header_micro_exact": prf(tot_h_tp, tot_h_g, tot_h_p),
        "header_fields": hdr_summary,
    }
    if extra:
        summary.update(extra)
    return summary


def call_openai_chat(
    endpoint_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    seed: int,
    extra_fields: dict | None = None,
) -> tuple[str, dict]:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if extra_fields:
        payload.update(extra_fields)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint_url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = json.load(resp)
            content = body["choices"][0]["message"].get("content") or ""
            return content, body.get("usage") or {}
        except Exception as exc:  # retry transient network / provider errors
            last_err = exc
            time.sleep(5 * (attempt + 1))
    return f"ERROR {last_err}", {}


def generate_hf(
    model_id: str,
    adapter_path: str | None,
    rows: list[dict],
    example: dict | None,
    max_tokens: int,
    seed: int,
) -> list[tuple[str, dict]]:
    """Run local greedy decoding with Transformers (+ optional PEFT LoRA adapter)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    outputs: list[tuple[str, dict]] = []
    for row in rows:
        messages = build_chat_messages(row["input"], example=example)
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new_ids = gen[0, in_len:]
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        outputs.append((text, {"prompt_tokens": int(in_len), "completion_tokens": int(len(new_ids))}))
    return outputs


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score TEI letter encoding models.")
    parser.add_argument("--data", required=True, help="Gold JSONL file (`input` + `target` or legacy gate format)")
    parser.add_argument("--predictions", help="Existing predictions JSONL (`id`, `output`) for offline scoring")
    parser.add_argument("--example", help="Optional 1-shot worked example JSON (`input`, `target`)")
    parser.add_argument("--backend", choices=["openrouter", "openai-compat", "hf"], help="Generation backend")
    parser.add_argument("--model", default="offline", help="Model ID or label")
    parser.add_argument("--adapter", help="Optional LoRA adapter path/repo for `--backend hf`")
    parser.add_argument("--base-url", default="http://localhost:8000/v1", help="Base URL for openai-compat backend")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding key for openai-compat")
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gate-only", action="store_true", help="Restrict scoring to rows where is_gate is true")
    parser.add_argument("--limit", type=int, help="Optional cap on number of rows")
    parser.add_argument("--out-preds", help="Path to write raw predictions JSONL")
    parser.add_argument("--out-summary", help="Path to write JSON summary")
    parser.add_argument("--out-details", help="Path to write per-row score JSONL")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.data))
    if args.gate_only:
        rows = [r for r in rows if r.get("is_gate")]
    if args.limit:
        rows = rows[: args.limit]
    assert rows, "No rows selected from --data"

    example = json.loads(Path(args.example).read_text(encoding="utf-8")) if args.example else None
    usage_totals: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

    if args.predictions:
        pred_rows = load_jsonl(Path(args.predictions))
        pred_by_id = {p["id"]: p["output"] for p in pred_rows if "id" in p}
        if len(pred_by_id) == len(pred_rows) and all(r.get("id") in pred_by_id for r in rows):
            outputs = [(pred_by_id[r["id"]], {}) for r in rows]
        else:
            assert len(pred_rows) == len(rows), f"Prediction count {len(pred_rows)} != data count {len(rows)}"
            outputs = [(p["output"], p.get("usage") or {}) for p in pred_rows]
    else:
        assert args.backend, "Pass either --predictions or --backend"
        if args.backend == "openrouter":
            api_key = os.environ["OPENROUTER_API_KEY"]
            url = "https://openrouter.ai/api/v1/chat/completions"
            with cf.ThreadPoolExecutor(args.workers) as pool:
                outputs = list(
                    pool.map(
                        lambda r: call_openai_chat(
                            url, api_key, args.model, build_chat_messages(r["input"], example), args.max_tokens, args.seed
                        ),
                        rows,
                    )
                )
        elif args.backend == "openai-compat":
            api_key = os.environ.get(args.api_key_env, "")
            url = args.base_url.rstrip("/") + "/chat/completions"
            compat_extra = {"chat_template_kwargs": {"enable_thinking": False}}
            with cf.ThreadPoolExecutor(args.workers) as pool:
                outputs = list(
                    pool.map(
                        lambda r: call_openai_chat(
                            url,
                            api_key,
                            args.model,
                            build_chat_messages(r["input"], example),
                            args.max_tokens,
                            args.seed,
                            extra_fields=compat_extra,
                        ),
                        rows,
                    )
                )
        else:
            outputs = generate_hf(args.model, args.adapter, rows, example, args.max_tokens, args.seed)

        if args.out_preds:
            out_p = Path(args.out_preds)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8") as fh:
                for r, (text, usage) in zip(rows, outputs):
                    fh.write(json.dumps({"id": r.get("id", ""), "output": text, "usage": usage}, ensure_ascii=False) + "\n")

    for _, u in outputs:
        usage_totals["prompt_tokens"] += int(u.get("prompt_tokens", 0))
        usage_totals["completion_tokens"] += int(u.get("completion_tokens", 0))

    per_row = [score_row(r, out_text) for r, (out_text, _) in zip(rows, outputs)]
    extra_meta = {
        "data": args.data,
        "example": args.example or None,
        "seed": args.seed,
        "tokens_prompt": usage_totals["prompt_tokens"],
        "tokens_completion": usage_totals["completion_tokens"],
    }
    summary = summarize_results(args.model, per_row, extra=extra_meta)

    if args.out_summary:
        out_s = Path(args.out_summary)
        out_s.parent.mkdir(parents=True, exist_ok=True)
        out_s.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_details:
        out_d = Path(args.out_details)
        out_d.parent.mkdir(parents=True, exist_ok=True)
        with out_d.open("w", encoding="utf-8") as fh:
            for item in per_row:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
