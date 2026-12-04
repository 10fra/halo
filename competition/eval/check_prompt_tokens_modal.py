"""Verify exact token-ID parity between Halo SFT training rendering and eval rendering on Gemma 4."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

if modal.is_local():
    REPO_ROOT = Path(__file__).resolve().parents[2]
    COMPETITION_LOCAL = REPO_ROOT / "competition"
    DATA_LOCAL = REPO_ROOT / "data" / "processed"
else:
    COMPETITION_LOCAL = Path("/opt/tei_comp/competition")
    DATA_LOCAL = Path("/opt/tei_comp/data")

app = modal.App("halo-tei-token-check")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    })
    .add_local_dir(str(COMPETITION_LOCAL), remote_path="/opt/tei_comp/competition")
    .add_local_dir(str(DATA_LOCAL), remote_path="/opt/tei_comp/data")
)
volume = modal.Volume.from_name("halo-tei-runs", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=300)
def check_tokens() -> dict:
    import sys
    sys.path.insert(0, "/workspace")
    sys.path.insert(0, "/opt/tei_comp/competition")
    from transformers import AutoTokenizer
    from halo.data.chat_render import probe_tokenizer_specials, render_conversation, tokenize_rendered
    from tei_spec import SYSTEM_PROMPT, build_chat_messages

    model_id = "google/gemma-4-26B-A4B-it"
    tok = AutoTokenizer.from_pretrained(model_id)
    specials = probe_tokenizer_specials(tok)

    row = json.loads(Path("/opt/tei_comp/data/test.jsonl").open(encoding="utf-8").readline())
    train_row = {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["input"]},
            {"role": "assistant", "content": row["target"]},
        ]
    }

    # 1. Exact Halo SFT training render + tokenization
    train_rendered = render_conversation(
        tok, train_row["prompt"], train_row, conversation_field="prompt", add_generation_prompt=False
    )
    train_ids = list(tokenize_rendered(tok, train_rendered, for_generation=False)["input_ids"])

    # Locate the assistant prefix up to the start of "<TEI>" in training render
    marker = "<|turn>model\n"
    idx_marker = train_rendered.index(marker)
    idx_tei = train_rendered.index("<TEI>", idx_marker)
    train_prefix_str = train_rendered[:idx_tei]
    train_between_marker_and_tei = train_rendered[idx_marker:idx_tei]
    train_prefix_ids = list(tokenize_rendered(tok, train_prefix_str, for_generation=True)["input_ids"])

    # 2. Eval generation prompt with enable_thinking=False vs default
    eval_msgs = build_chat_messages(row["input"], example=None)
    eval_rendered_default = tok.apply_chat_template(eval_msgs, tokenize=False, add_generation_prompt=True)
    eval_rendered_nothink = tok.apply_chat_template(
        eval_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    eval_ids_default = list(tokenize_rendered(tok, eval_rendered_default, for_generation=True)["input_ids"])
    eval_ids_nothink = list(tokenize_rendered(tok, eval_rendered_nothink, for_generation=True)["input_ids"])
    eval_ids_raw_no_special = list(tok.encode(eval_rendered_nothink, add_special_tokens=False))
    eval_ids_raw_with_special = list(tok.encode(eval_rendered_nothink, add_special_tokens=True))

    return {
        "letter_id": row["id"],
        "specials": {
            "adds_leading_bos": specials.adds_leading_bos,
            "trailing_special_ids": list(specials.trailing_special_ids),
            "bos_token_id": tok.bos_token_id,
        },
        "train_between_marker_and_tei": train_between_marker_and_tei,
        "eval_default_tail": eval_rendered_default[-60:],
        "eval_nothink_tail": eval_rendered_nothink[-60:],
        "train_prefix_len": len(train_prefix_ids),
        "train_prefix_in_full_train": train_ids[: len(train_prefix_ids)] == train_prefix_ids,
        "eval_default_eq_train_prefix": eval_ids_default == train_prefix_ids,
        "eval_nothink_eq_train_prefix": eval_ids_nothink == train_prefix_ids,
        "eval_raw_no_special_eq_train_prefix": eval_ids_raw_no_special == train_prefix_ids,
        "eval_raw_with_special_eq_train_prefix": eval_ids_raw_with_special == train_prefix_ids,
        "first_10_train": train_ids[:10],
        "first_10_eval_raw_no_special": eval_ids_raw_no_special[:10],
        "first_10_eval_raw_with_special": eval_ids_raw_with_special[:10],
        "last_10_train_prefix": train_prefix_ids[-10:],
        "last_10_eval_nothink": eval_ids_nothink[-10:],
        "last_10_eval_default": eval_ids_default[-10:],
    }


@app.local_entrypoint()
def main(out_json: str = "") -> None:
    res = check_tokens.remote()
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
