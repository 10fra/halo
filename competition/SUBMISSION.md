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

The timed command is pending owner selection. From `vlm-preparation`, rebuild the distinct corpus before starting a timed run.

```bash
HF_DATASETS_CACHE=/dev/shm/halo_bench python competition/fetch_vlm_corpus.py "$HALO_DATA_ROOT/vlm-corpus"
```

The measurements used one AMD Ryzen AI Max+ 395 workstation with 16 physical cores, outside the Halo image.

## What it builds on

- MIT-licensed Kurrent scans and transcripts. [dh-unibe/image-text_kurrent-xix at revision 20743e9f](https://huggingface.co/datasets/dh-unibe/image-text_kurrent-xix/tree/20743e9f)
- Apache-2.0 processor files. [Qwen/Qwen3.5-4B at revision 851bf6e8](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e8)

## Limits

The map uses private lazy-row attributes in `datasets` 5.0.1, the version pinned in `uv.lock`. An attribute rename in a later 5.x release stops preparation with an `AttributeError` before it returns any rows. Lossy JPEG re-encoding at quality 75 is a separate upstream defect. Full training time is unmeasured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
