"""Unified Modal vLLM 0.32.0 bf16 evaluation runner for base and tuned Gemma 4 26B-A4B.

Runs TEI letter encoding (0-shot and/or 1-shot, greedy temp=0, max_tokens=6000) and
frozen general-skills suites (IFEval 541 + GSM8K 500, greedy temp=0, max_tokens=2048)
on the exact same vLLM 0.32.0 bf16 stack with identical chat template and thinking off.

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/eval/modal_vllm_eval.py \
    --mode base --out-dir checkpoint3/vllm_base
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/eval/modal_vllm_eval.py \
    --mode tuned --model-path /mnt/halo/merged/full2ep \
    --out-dir checkpoint3/vllm_tuned
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

if modal.is_local():
    REPO_ROOT = Path(__file__).resolve().parents[2]
    COMPETITION_LOCAL = REPO_ROOT / "competition"
    DATA_LOCAL = REPO_ROOT / "data" / "processed"
    GS_LOCAL = REPO_ROOT / "data" / "general_skills"
else:
    COMPETITION_LOCAL = Path("/opt/tei_comp/competition")
    DATA_LOCAL = Path("/opt/tei_comp/data")
    GS_LOCAL = Path("/opt/tei_comp/general_skills")

app = modal.App("halo-tei-vllm-eval")

image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"],
    )
    .entrypoint([])
    .run_commands(
        "uv pip install --system --no-upgrade modal || python3 -m pip install --no-upgrade modal"
    )
    .env({
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(COMPETITION_LOCAL), remote_path="/opt/tei_comp/competition")
    .add_local_dir(str(DATA_LOCAL), remote_path="/opt/tei_comp/data")
    .add_local_dir(str(GS_LOCAL), remote_path="/opt/tei_comp/general_skills")
)

volume = modal.Volume.from_name("halo-tei-runs", create_if_missing=True, version=2)


def _runtime_hf_secret() -> list[modal.Secret]:
    token = os.environ.get("HF_TOKEN", "")
    return [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=_runtime_hf_secret(),
    timeout=3 * 3600,
)
def run_vllm_suite(
    model_path: str = "google/gemma-4-26B-A4B-it",
    run_dev10: bool = False,
    run_test_0shot: bool = True,
    run_test_1shot: bool = False,
    run_general_skills: bool = True,
    max_tei_tokens: int = 6000,
    max_gs_tokens: int = 2048,
    seed: int = 0,
) -> dict:
    import sys
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    sys.path.insert(0, "/opt/tei_comp/competition")
    sys.path.insert(0, "/opt/tei_comp/competition/eval")
    from general_skills import build_gsm8k_messages, build_ifeval_messages
    from tei_spec import build_chat_messages

    # Reload volume so freshly merged checkpoints committed by another job are visible.
    volume.reload()

    tok = AutoTokenizer.from_pretrained(model_path)

    def encode_messages(messages: list[dict[str, str]]) -> list[int]:
        try:
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return list(tok.encode(rendered, add_special_tokens=False))

    t_load = time.time()
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        seed=seed,
    )
    load_s = round(time.time() - t_load, 2)

    data_dir = Path("/opt/tei_comp/data")
    gs_dir = Path("/opt/tei_comp/general_skills")
    test_rows = _load_jsonl(data_dir / "test.jsonl")
    dev_rows = _load_jsonl(data_dir / "dev.jsonl")[:10]
    example = json.loads((data_dir / "example.json").read_text(encoding="utf-8"))

    # Capture first test prompt's token IDs for parity verification against Halo training tokenizer.
    sample_prompt_ids = encode_messages(build_chat_messages(test_rows[0]["input"], example=None))

    tei_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tei_tokens, seed=seed)
    gs_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_gs_tokens, seed=seed)

    def run_batch(
        rows: list[dict],
        id_key: str,
        msg_fn,
        params: SamplingParams,
    ) -> tuple[list[dict], float]:
        prompts = [TokensPrompt(prompt_token_ids=encode_messages(msg_fn(r))) for r in rows]
        t0 = time.time()
        outs = llm.generate(prompts, params, use_tqdm=True)
        elapsed = round(time.time() - t0, 2)
        records: list[dict] = []
        for r, o in zip(rows, outs):
            comp = o.outputs[0]
            records.append({
                id_key: r[id_key],
                "output": comp.text,
                "usage": {
                    "prompt_tokens": len(o.prompt_token_ids or []),
                    "completion_tokens": len(comp.token_ids or []),
                    "finish_reason": comp.finish_reason,
                },
            })
        return records, elapsed

    payload: dict = {
        "meta": {
            "model_path": model_path,
            "vllm_version": vllm.__version__,
            "transformers_version": transformers.__version__,
            "dtype": "bfloat16",
            "temperature": 0.0,
            "max_tei_tokens": max_tei_tokens,
            "max_gs_tokens": max_gs_tokens,
            "seed": seed,
            "load_elapsed_s": load_s,
            "sample_test0_id": test_rows[0]["id"],
            "sample_test0_prompt_len": len(sample_prompt_ids),
            "sample_test0_first10": sample_prompt_ids[:10],
            "sample_test0_last14": sample_prompt_ids[-14:],
        },
        "outputs": {},
        "timings_s": {},
    }

    if run_dev10:
        recs, dt = run_batch(dev_rows, "id", lambda r: build_chat_messages(r["input"], None), tei_params)
        payload["outputs"]["dev10_0shot"] = recs
        payload["timings_s"]["dev10_0shot"] = dt

    if run_test_0shot:
        recs, dt = run_batch(test_rows, "id", lambda r: build_chat_messages(r["input"], None), tei_params)
        payload["outputs"]["test150_0shot"] = recs
        payload["timings_s"]["test150_0shot"] = dt

    if run_test_1shot:
        recs, dt = run_batch(test_rows, "id", lambda r: build_chat_messages(r["input"], example), tei_params)
        payload["outputs"]["test150_1shot"] = recs
        payload["timings_s"]["test150_1shot"] = dt

    if run_general_skills:
        if_rows = _load_jsonl(gs_dir / "ifeval_541.jsonl")
        recs, dt = run_batch(if_rows, "key", build_ifeval_messages, gs_params)
        payload["outputs"]["ifeval541"] = recs
        payload["timings_s"]["ifeval541"] = dt

        gsm_rows = _load_jsonl(gs_dir / "gsm8k_500.jsonl")
        recs, dt = run_batch(gsm_rows, "id", build_gsm8k_messages, gs_params)
        payload["outputs"]["gsm8k500"] = recs
        payload["timings_s"]["gsm8k500"] = dt

    return payload


@app.function(image=image, timeout=120)
def check_vllm_env() -> dict:
    import sys, transformers, vllm
    return {
        "python": sys.version,
        "vllm_version": vllm.__version__,
        "transformers_version": transformers.__version__,
    }


@app.local_entrypoint()
def main(
    mode: str = "base",
    model_path: str = "google/gemma-4-26B-A4B-it",
    out_dir: str = "",
    seed: int = 0,
) -> None:
    if mode == "check":
        print(json.dumps(check_vllm_env.remote(), indent=2))
        return
    if mode == "base":
        res = run_vllm_suite.remote(
            model_path=model_path,
            run_dev10=False,
            run_test_0shot=True,
            run_test_1shot=True,
            run_general_skills=True,
            seed=seed,
        )
    elif mode == "tuned":
        res = run_vllm_suite.remote(
            model_path=model_path,
            run_dev10=True,
            run_test_0shot=True,
            run_test_1shot=False,
            run_general_skills=True,
            seed=seed,
        )
    elif mode == "dev10":
        res = run_vllm_suite.remote(
            model_path=model_path,
            run_dev10=True,
            run_test_0shot=False,
            run_test_1shot=False,
            run_general_skills=False,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    assert out_dir, "--out-dir is required"
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "meta.json").write_text(
        json.dumps({"meta": res["meta"], "timings_s": res["timings_s"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    for name, records in res["outputs"].items():
        with (out_p / f"preds_{name}.jsonl").open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"meta": res["meta"], "timings_s": res["timings_s"], "written": sorted(res["outputs"].keys())}, indent=2))
