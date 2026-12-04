# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track `opt-hf`
- Model `Qwen/Qwen3.5-4B`
- Category `data-processing`
- Custom benchmark for vision-language data preparation
- Best-use tracks set to none
- Team lead: @10fra
- Public fork branch `vlm-preparation`

## What changed and why

Halo's vision-language row map decodes each stored image once. It encodes each normalized image before giving it to Arrow, which avoids a second encoding of the first image in the list. The length filter reads the columns it needs to render text, so images stay encoded during that pass. The change in `halo/` spans 43 lines.

## Result

Preparation rose from 61.9963 to 144.9275 input rows/s at 16 workers on 2,000 distinct pages. Median time fell from 32.26 s to 13.80 s, a 57.2% reduction. Each point used five cold runs per side and a rendered text limit of 512 tokens. The clock covered the complete preparation call, with the input and processor already loaded.

| Corpus | Workers | Base median (s) | Change median (s) |
|---|---:|---:|---:|
| 2,000 distinct pages | 1 | 132.93 | 50.42 |
| 2,000 distinct pages | 16 | 32.26 | 13.80 |
| 2,000 distinct pages | 24 | 28.91 | 13.22 |
| 2,210 repeated rows | 1 | 114.11 | 41.94 |
| 2,210 repeated rows | 16 | 14.17 | 7.44 |
| 2,210 repeated rows | 24 | 13.75 | 7.79 |

Retained rows, stored bytes, token IDs, and all training batches matched on both corpora.

## How to reproduce

Run the same command from the base checkout and from `vlm-preparation`. The command pins the [2,000-page dataset copy](https://huggingface.co/datasets/13fragments/halo-vlm-preparation-pages) at commit `3662be30`. The command downloads and caches the corpus and processor before preparation. It then prints a SHA-256 digest of every stored row, so the two trees can be compared.

<details>
<summary>Reproduction command</summary>

```bash
bash <<'BASH'
set -eu
mkdir -p /dev/shm/halo_bench
scratch=$(mktemp -d /dev/shm/halo_bench/vlm_prepare.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export HF_DATASETS_CACHE="$scratch/datasets" TMPDIR="$scratch"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=
export TOKENIZERS_PARALLELISM=false HF_DATASETS_DISABLE_PROGRESS_BARS=1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
import hashlib, os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from datasets import DatasetDict, load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoProcessor
from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
from halo.data.turn_markers import resolve_eos_token_ids

corpus = os.getenv("VLM_CORPUS_DIR") or Path(snapshot_download(
    repo_id="13fragments/halo-vlm-preparation-pages", repo_type="dataset",
    revision="3662be30eb14b3eb3477b083de71afcec8bb7ae3", token=False, allow_patterns=["corpus/*"],
)) / "corpus"
model = os.getenv("VLM_PROCESSOR_DIR") or snapshot_download(
    "Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    allow_patterns=["*.json", "*.txt", "*.jinja"], token=False,
)
processor = AutoProcessor.from_pretrained(model, local_files_only=True)
tokenizer = processor.tokenizer
config = AutoConfig.from_pretrained(model, local_files_only=True)
rows = DatasetDict(train=load_from_disk(str(corpus)))
assert len(rows["train"]) == 2000, "Expected 2,000 source rows"
args = SimpleNamespace(
    dataset="dh-unibe/image-text_kurrent-xix", conversation_field="texts", images_field="images",
    system_prompt=None, model_supports_system_role=True, tools_field=None, reasoning_effort_field=None,
    interleaved_thinking=False, train_on_completions_only=True, assistant_message_template="<|im_start|>assistant\n",
)
eos = resolve_eos_token_ids(tokenizer, config, None)
start = perf_counter()
train = prepare_vlm_dataset(rows, args, processor, tokenizer, 512, 16, eos_token_ids=eos)["train"]
print(f"prepare_s={perf_counter() - start:.6f} rows_kept={len(train)}", flush=True)
digest = hashlib.sha256()
def feed(value):
    if isinstance(value, (bytes, bytearray)):
        digest.update(value)
    elif isinstance(value, dict):
        for key in sorted(value):
            feed(key)
            feed(value[key])
    elif isinstance(value, list):
        for item in value:
            feed(item)
    else:
        digest.update(repr(value).encode())
for batch in train.with_format("arrow").iter(batch_size=64):
    for row in batch.to_pylist():
        feed(row)
print(f"stored_rows_sha256={digest.hexdigest()}")
PY
BASH
```

</details>

The measurements used one AMD Ryzen AI Max+ 395 workstation with 16 physical cores, outside the Halo image. The command needs no GPU. On that workstation, one launch took 43 s on the base and 18 s with the change, after a one-time 2.6 GB download. Both printed the same stored-row digest.

## What it builds on

- MIT-licensed Kurrent scans and transcripts. [dh-unibe/image-text_kurrent-xix at revision 20743e9f](https://huggingface.co/datasets/dh-unibe/image-text_kurrent-xix/tree/20743e9f)
- Apache-2.0 processor files. [Qwen/Qwen3.5-4B at revision 851bf6e8](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e8)

## Limits

The map uses private lazy-row attributes in `datasets` 5.0.1, the version pinned in `uv.lock`. An attribute rename in a later 5.x release stops preparation with an `AttributeError` before it returns any rows. Lossy JPEG re-encoding at quality 75 is a separate upstream defect. Full training time is unmeasured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @10fra, 2026-12-04
