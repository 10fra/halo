"""Prepare the Halo SFT DatasetDict and evaluation JSONL files from Hugging Face.

Downloads the public WeGA TEI letter splits (CC BY 4.0) from Hugging Face (or
reads a local directory via --local-dir), saves evaluation splits to
`--eval-out`, and writes the Halo conversation `DatasetDict` to `--sft-out`.

Usage (inside the Halo container, from the repo root):
  python3 competition/data/prepare_hf_dataset.py \
    --repo-id 13fragments/wega-tei-letters \
    --sft-out ./data/wega_sft_ds \
    --eval-out ./data/processed
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
COMPETITION_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(COMPETITION_DIR))

from tei_spec import SYSTEM_PROMPT  # noqa: E402

DATA_FILES = ("train.jsonl", "dev.jsonl", "test.jsonl", "example.json")


def fetch_file(repo_id: str, revision: str, filename: str, dest: Path, local_dir: Path | None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if local_dir is not None:
        src = local_dir / filename
        if not src.exists():
            src = local_dir / "data" / filename
        if not src.exists():
            raise FileNotFoundError(f"Missing {filename} under {local_dir}")
        shutil.copy2(src, dest)
        return dest

    try:
        from huggingface_hub import hf_hub_download

        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=f"data/{filename}",
                repo_type="dataset",
                revision=revision,
            )
        )
        shutil.copy2(cached, dest)
        return dest
    except Exception:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/data/{filename}"
        urllib.request.urlretrieve(url, dest)
        return dest


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def to_sft_records(rows: list[dict]) -> list[dict]:
    return [
        {
            "id": row["id"],
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["input"]},
                {"role": "assistant", "content": row["target"]},
            ],
        }
        for row in rows
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Halo SFT dataset and eval files from Hugging Face.")
    parser.add_argument("--repo-id", default="13fragments/wega-tei-letters", help="Hugging Face dataset repo ID")
    parser.add_argument("--revision", default="main", help="Dataset branch, tag, or commit revision")
    parser.add_argument("--local-dir", type=Path, help="Read splits from a local directory instead of downloading")
    parser.add_argument("--sft-out", type=Path, default=Path("data/wega_sft_ds"), help="Output DatasetDict directory")
    parser.add_argument("--eval-out", type=Path, default=Path("data/processed"), help="Output JSONL directory")
    parser.add_argument("--skip-dataset-dict", action="store_true", help="Write JSONL files only (no HF datasets dep)")
    args = parser.parse_args()

    for fname in DATA_FILES:
        fetch_file(args.repo_id, args.revision, fname, args.eval_out / fname, args.local_dir)

    train_sft = to_sft_records(load_jsonl(args.eval_out / "train.jsonl"))
    dev_sft = to_sft_records(load_jsonl(args.eval_out / "dev.jsonl"))
    write_jsonl(args.eval_out / "train_sft.jsonl", train_sft)
    write_jsonl(args.eval_out / "dev_sft.jsonl", dev_sft)

    if not args.skip_dataset_dict:
        from datasets import Dataset, DatasetDict

        ds_dict = DatasetDict({
            "train": Dataset.from_list(train_sft),
            "test": Dataset.from_list(dev_sft),
        })
        args.sft_out.mkdir(parents=True, exist_ok=True)
        ds_dict.save_to_disk(str(args.sft_out))

    print(
        json.dumps(
            {
                "repo_id": args.repo_id,
                "train_rows": len(train_sft),
                "dev_rows": len(dev_sft),
                "eval_out": str(args.eval_out),
                "sft_out": None if args.skip_dataset_dict else str(args.sft_out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
