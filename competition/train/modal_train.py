"""Run Halo SFT LoRA training and greedy HF evaluation for Gemma 4 26B-A4B on Modal (1x H200).

Usage (from host with MODAL_TOKEN_ID, MODAL_TOKEN_SECRET, and HF_TOKEN in environment):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx modal run competition/train/modal_train.py \
    --run-name smoke20 --max-steps 20 --eval-data dev.jsonl --eval-limit 10
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

if modal.is_local():
    REPO_ROOT = Path(__file__).resolve().parents[2]
    COMPETITION_LOCAL = REPO_ROOT / "competition"
    DATA_LOCAL = REPO_ROOT / "data" / "processed"
else:
    COMPETITION_LOCAL = Path("/opt/tei_comp/competition")
    DATA_LOCAL = Path("/opt/tei_comp/data")

app = modal.App("halo-tei-gemma4-lora")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(COMPETITION_LOCAL), remote_path="/opt/tei_comp/competition")
    .add_local_dir(str(DATA_LOCAL), remote_path="/opt/tei_comp/data")
)

volume = modal.Volume.from_name("halo-tei-runs", create_if_missing=True, version=2)


def _runtime_hf_secret() -> list[modal.Secret]:
    token = os.environ.get("HF_TOKEN", "")
    return [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


def _prepare_dataset_dict() -> Path:
    from datasets import Dataset, DatasetDict

    ds_dir = Path("/mnt/halo/data/wega_sft_ds")
    train_src = Path("/opt/tei_comp/data/train_sft.jsonl")
    dev_src = Path("/opt/tei_comp/data/dev_sft.jsonl")
    train_ds = Dataset.from_json(str(train_src))
    dev_ds = Dataset.from_json(str(dev_src))
    ds_dir.parent.mkdir(parents=True, exist_ok=True)
    DatasetDict({"train": train_ds, "test": dev_ds}).save_to_disk(str(ds_dir))
    return ds_dir


def _latest_checkpoint(output_dir: Path) -> Path:
    ckpts = sorted(
        [p for p in output_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if ckpts:
        return ckpts[-1]
    return output_dir


def _sample_gpu_mem_mib(stop_event, samples: list[int]) -> None:
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            for line in out.strip().splitlines():
                line = line.strip()
                if line.isdigit():
                    samples.append(int(line))
        except Exception:
            pass
        stop_event.wait(0.5)


def _stream_cmd(cmd: list[str], cwd: str, log_path: Path) -> tuple[int, str, int]:
    import threading

    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    mem_samples: list[int] = []
    stop_ev = threading.Event()
    mon = threading.Thread(target=_sample_gpu_mem_mib, args=(stop_ev, mem_samples), daemon=True)
    mon.start()
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lines.append(line)
            rc = proc.wait()
    finally:
        stop_ev.set()
        mon.join(timeout=2)
    peak_mib = max(mem_samples) if mem_samples else 0
    return rc, "".join(lines), peak_mib


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=_runtime_hf_secret(),
    timeout=4 * 3600,
)
def train_and_eval(
    run_name: str = "smoke20",
    max_steps: int = 20,
    eval_data: str = "dev.jsonl",
    eval_limit: int = 10,
    eval_seed: int = 0,
    skip_eval: bool = False,
    merge_adapter: bool = False,
) -> dict:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "logs", "eval", "data"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    ds_dir = _prepare_dataset_dict()

    out_dir = Path(f"/mnt/halo/checkpoints/{run_name}")
    log_path = Path(f"/mnt/halo/logs/{run_name}_train.log")
    cfg_path = "/opt/tei_comp/competition/train/gemma4_26b_tei_lora.yaml"

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "scripts/training/sft.py",
        cfg_path,
        f"--dataset={ds_dir}",
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.extend([
            f"--max_steps={max_steps}",
            f"--warmup_steps={min(2, max_steps)}",
            "--save_strategy=steps",
            f"--save_steps={max_steps}",
            f"--eval_steps={max_steps}",
        ])

    t0 = time.time()
    rc, train_log, train_peak_mib = _stream_cmd(cmd, cwd="/workspace", log_path=log_path)
    train_elapsed = round(time.time() - t0, 2)
    volume.commit()

    if rc != 0:
        return {
            "returncode": rc,
            "train_elapsed_s": train_elapsed,
            "train_peak_vram_mib": train_peak_mib,
            "train_peak_vram_gib": round(train_peak_mib / 1024.0, 2),
            "log_tail": train_log[-8000:],
        }

    ckpt_dir = _latest_checkpoint(out_dir)
    ckpt_files = sorted(p.name for p in ckpt_dir.iterdir()) if ckpt_dir.exists() else []
    result: dict = {
        "returncode": 0,
        "run_name": run_name,
        "train_elapsed_s": train_elapsed,
        "train_peak_vram_mib": train_peak_mib,
        "train_peak_vram_gib": round(train_peak_mib / 1024.0, 2),
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_files": ckpt_files,
        "log_tail": train_log[-10000:],
    }

    if merge_adapter:
        merged_dir = Path(f"/mnt/halo/merged/{run_name}")
        merged_dir.parent.mkdir(parents=True, exist_ok=True)
        merge_log = Path(f"/mnt/halo/logs/{run_name}_merge.log")
        merge_cmd = [
            "python3",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(ckpt_dir),
            "--output_dir",
            str(merged_dir),
            "--streaming",
        ]
        t_m = time.time()
        m_rc, m_log, _ = _stream_cmd(merge_cmd, cwd="/workspace", log_path=merge_log)
        result["merge_returncode"] = m_rc
        result["merge_elapsed_s"] = round(time.time() - t_m, 2)
        result["merged_dir"] = str(merged_dir)
        volume.commit()
        if m_rc != 0:
            result["merge_log_tail"] = m_log[-6000:]
            return result

    if not skip_eval:
        eval_out_dir = Path(f"/mnt/halo/eval/{run_name}")
        eval_out_dir.mkdir(parents=True, exist_ok=True)
        eval_summary_path = eval_out_dir / "summary.json"
        eval_preds_path = eval_out_dir / "preds.jsonl"
        eval_details_path = eval_out_dir / "details.jsonl"
        eval_log_path = Path(f"/mnt/halo/logs/{run_name}_eval.log")

        eval_cmd = [
            "python3",
            "/opt/tei_comp/competition/eval/score.py",
            "--data",
            f"/opt/tei_comp/data/{eval_data}",
            "--backend",
            "hf",
            "--model",
            "google/gemma-4-26B-A4B-it",
            "--adapter",
            str(ckpt_dir),
            "--seed",
            str(eval_seed),
            "--out-preds",
            str(eval_preds_path),
            "--out-summary",
            str(eval_summary_path),
            "--out-details",
            str(eval_details_path),
        ]
        if eval_limit > 0:
            eval_cmd.extend(["--limit", str(eval_limit)])

        t1 = time.time()
        eval_rc, eval_log, eval_peak_mib = _stream_cmd(eval_cmd, cwd="/workspace", log_path=eval_log_path)
        eval_elapsed = round(time.time() - t1, 2)
        volume.commit()
        result["eval_returncode"] = eval_rc
        result["eval_elapsed_s"] = eval_elapsed
        result["eval_peak_vram_mib"] = eval_peak_mib
        result["eval_peak_vram_gib"] = round(eval_peak_mib / 1024.0, 2)
        if eval_rc == 0 and eval_summary_path.exists():
            result["eval_summary"] = json.loads(eval_summary_path.read_text(encoding="utf-8"))
        else:
            result["eval_log_tail"] = eval_log[-6000:]

    return result


@app.local_entrypoint()
def main(
    run_name: str = "smoke20",
    max_steps: int = 20,
    eval_data: str = "dev.jsonl",
    eval_limit: int = 10,
    eval_seed: int = 0,
    skip_eval: bool = False,
    merge_adapter: bool = False,
    out_json: str = "",
) -> None:
    res = train_and_eval.remote(
        run_name=run_name,
        max_steps=max_steps,
        eval_data=eval_data,
        eval_limit=eval_limit,
        eval_seed=eval_seed,
        skip_eval=skip_eval,
        merge_adapter=merge_adapter,
    )
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_print = {k: v for k, v in res.items() if k not in ("log_tail", "eval_log_tail")}
    print(json.dumps(summary_print, ensure_ascii=False, indent=2))
    if res.get("returncode", 1) != 0:
        print("=== TRAIN LOG TAIL ===\n" + res.get("log_tail", ""))
        raise SystemExit(res.get("returncode", 1))
    if not skip_eval and res.get("eval_returncode", 1) != 0:
        print("=== EVAL LOG TAIL ===\n" + res.get("eval_log_tail", ""))
        raise SystemExit(res.get("eval_returncode", 1))
