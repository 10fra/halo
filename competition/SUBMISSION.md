# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): not applicable (`ft-gemma`)
- Reference row (optimization tracks): not applicable (`ft-gemma`)
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@10fra`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Historical archives encode transcribed 19th-century correspondence in Text Encoding Initiative (TEI) XML, where any silent change to original spelling, punctuation, or word order is a defect. We added a deterministic data builder (`competition/data/`), Halo SFT LoRA config (`competition/train/gemma4_26b_tei_lora.yaml`), and unified vLLM/OpenAI-compatible evaluation pipeline (`competition/eval/`) without modifying Halo core training code. Using 1,376 addressee-disjoint letters from the public Carl-Maria-von-Weber-Gesamtausgabe (WeGA v4.14.0, CC BY 4.0) with strict `strip_tei_body(target) == input` fidelity and stated-only headers, we trained a 22 MB rank-16 language-model-only LoRA adapter (`q_proj`, `k_proj`, `v_proj`, `o_proj`; 108 vision projections excluded) for 2 epochs (144 steps, 67.60 GiB peak VRAM, 490.8 s on 1x H200). Zero-shot tuned output beats the stronger one-shot base model on valid TEI rate, diplomatic fidelity, structure, entities, and headers while preserving general instruction-following and math skills. Prior work evaluates prompted LLMs on TEI and already documents text changes and modern-spelling bias (Strutz 2026; Scholger et al. 2024; De Cristofaro and Zilio 2025; Scholger and Strutz 2026); this entry adds an open fine-tuned adapter, public addressee-disjoint splits, deterministic text repair, and single-GPU reproduction (~$5).

## Result

Headline metric: **Valid TEI subset rate** on 150 addressee-disjoint WeGA test letters (`google/gemma-4-26B-A4B-it`, `vllm==0.32.0` bf16, 1x H200, greedy `temperature=0.0`, `max_tokens=6000`, `enable_thinking=False`, 1 training run with seed `42`, `repeats: 1`): **77.33%** (base 1-shot, stronger base setup) -> **99.33%** (tuned 0-shot, final step 144).

- Valid TEI subset: `77.33%` -> `99.33%` (well-formed XML: `89.33%` -> `99.33%`)
- Letters with silent word edits (all, of 150; lower is better): `44` -> `12` (`28` -> `11` well-formed only; `3.21` -> `0.69` edited words/1k well-formed only)
- Letters with silent word edits + text repair (all, of 150; lower is better): `16` -> `1` (exact word sequence + repair: `89.33%` -> `99.33%`; raw exact sequence: `69.33%` -> `92.0%`)
- Structure F1 (without `signed`): `0.8496` -> `0.9067`; Entity F1: `0.7205` -> `0.7756` (`persName`: `0.6687` -> `0.7127`; `placeName`: `0.8116` -> `0.888`); Header micro exact F1: `0.7352` -> `0.8225`
- General skills (same vLLM 0.32.0 bf16 stack): IFEval prompt-level strict (541) `89.65%` -> `89.28%`; IFEval prompt-level loose (541) `91.31%` -> `91.5%`; GSM8K exact (500, seed 42) `97.6%` -> `97.6%`

## How to reproduce

```bash
# Train (inside public.ecr.aws/whitecircle/halo:hopper-1.3.0, 1x H100/H200, ~13.3 min projected from 20-step clean checkout on H200; 9.5 min actual full run)
python3 competition/data/prepare_hf_dataset.py --repo-id 13fragments/wega-tei-letters --sft-out ./data/wega_sft_ds --eval-out ./data/processed && torchrun --nproc_per_node=1 scripts/training/sft.py competition/train/gemma4_26b_tei_lora.yaml --report_to=none

# Evaluate tuned adapter (inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, 1x H200, ~6 min)
bash competition/eval/run_vllm_eval.sh --model google/gemma-4-26B-A4B-it --adapter 13fragments/gemma-4-26b-a4b-wega-tei-lora --data data/processed/test.jsonl --repair --out-dir outputs/eval_tuned
```

Needs 1 GPU (measured on 1x H200; peak training VRAM 67.60 GiB also fits 1x H100 80 GB), taking 13.3 minutes projected from a clean-checkout 20-step run (3.6 s dataset prep + 185.5 s for 20 steps; actual 144-step full run took 9.5 minutes wall time).

## What it builds on

- Carl-Maria-von-Weber-Gesamtausgabe (WeGA) data package v4.14.0, Zenodo record `21039464` (https://zenodo.org/records/21039464, CC BY 4.0)
- `edition humboldt digital` (v12.0.0 metadata, commit `31d7194`, 2026-11-04), BBAW, DOI `10.5281/zenodo.10457931` (CC BY-SA 4.0; 50-letter OOD test)
- `google/gemma-4-26B-A4B-it` (https://huggingface.co/google/gemma-4-26B-A4B-it, Apache 2.0)
- White Circle Halo 1.3.0 (https://github.com/whitecircle/halo)
- Google IFEval (https://huggingface.co/datasets/google/IFEval, Apache 2.0) and OpenAI GSM8K (https://huggingface.co/datasets/openai/gsm8k, MIT)

## Limits

- Deterministic text repair alone removes every silent edit from well-formed base output (0/134), though it cannot fix malformed XML (16/150, 10.7%) or disallowed tags (18/150, 12.0%); the tuned adapter alone still edits 11/149 well-formed letters (`0.69` words/1k) plus 1 malformed letter (`A045208`), so archival use should pair the adapter with text repair (1/150 edited overall, 0/149 well-formed).
- Two initial targets were missed: entity F1 reached `0.7756` (target >= 0.85, bounded by WeGA `<persName>`/`<rs>` conventions) and well-formed edited words reached `0.69/1k` (target < 0.5/1k).
- Validate-and-retry + repair on untuned base (`184` calls) reaches `96.7%` valid TEI and `5/150` edited, leaving single-pass inference (`150` calls) and entity/structure/header F1 as the adapter's remaining gains. Single run (`seed=42`); on 50 OOD Humboldt letters (CC BY-SA 4.0), valid TEI drops to `92.0%` (`70.0%` base; `+22.0 pts`, 95% CI `+8` to `+36`) and silent edits drop (`23/50 -> 8/50`, `25.15 -> 1.69` wf edited/1k), while tagging F1 differences are inside the noise. Running bf16 (~52 GB weights) requires one 80 GB GPU; quantized serving is untested.
- Evaluation uses the Gemma 4 Hugging Face chat template with `enable_thinking=False`, appending a 4-token empty channel (`<|channel>thought\n<channel|>`) not present after `<|turn>model\n` during Halo SFT.

## Acknowledgment

- Rules read and accepted by: @10fra, 2026-12-04
