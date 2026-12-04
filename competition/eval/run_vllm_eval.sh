#!/usr/bin/env bash
# Single-command non-Modal TEI evaluation via `vllm serve` + `score.py --backend openai-compat`.
#
# Run inside the Halo vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`)
# or any single-GPU host with vLLM 0.32+ and Python 3.10+. Invoke through `bash`:
#
#   # Base model (1-shot worked example)
#   bash competition/eval/run_vllm_eval.sh \
#     --model google/gemma-4-26B-A4B-it \
#     --data data/processed/test.jsonl \
#     --example data/processed/example.json \
#     --out-dir outputs/eval_base_1shot
#
#   # Tuned LoRA adapter (0-shot training format, online LoRA)
#   bash competition/eval/run_vllm_eval.sh \
#     --model google/gemma-4-26B-A4B-it \
#     --adapter 13fragments/gemma-4-26b-a4b-wega-tei-lora \
#     --data data/processed/test.jsonl \
#     --repair \
#     --out-dir outputs/eval_tuned_0shot
set -euo pipefail

MODEL="google/gemma-4-26B-A4B-it"
ADAPTER=""
DATA="data/processed/test.jsonl"
EXAMPLE=""
OUT_DIR="outputs/eval_run"
SEED="0"
PORT="8000"
WORKERS="10"
LIMIT=""
REPAIR="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --example) EXAMPLE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --repair) REPAIR="1"; shift ;;
    -h|--help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"
SERVER_LOG="$OUT_DIR/vllm_server.log"

SERVE_CMD=(
  vllm serve "$MODEL"
  --dtype bfloat16
  --max-model-len 16384
  --chat-template-content-format string
  --gpu-memory-utilization 0.90
  --port "$PORT"
)
SERVED_NAME="$MODEL"
if [[ -n "$ADAPTER" ]]; then
  SERVE_CMD+=(--enable-lora --max-lora-rank 16 --lora-modules "tei-lora=$ADAPTER")
  SERVED_NAME="tei-lora"
fi

echo "Starting vLLM server: ${SERVE_CMD[*]}" >&2
"${SERVE_CMD[@]}" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

for _ in $(seq 1 300); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM server exited unexpectedly. Last 40 log lines:" >&2
    tail -n 40 "$SERVER_LOG" >&2
    exit 1
  fi
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=2)" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

if ! python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=2)" >/dev/null 2>&1; then
  echo "Timed out waiting for vLLM server on port ${PORT}." >&2
  tail -n 40 "$SERVER_LOG" >&2
  exit 1
fi

SCORE_CMD=(
  python3 competition/eval/score.py
  --data "$DATA"
  --backend openai-compat
  --base-url "http://127.0.0.1:${PORT}/v1"
  --model "$SERVED_NAME"
  --workers "$WORKERS"
  --seed "$SEED"
  --out-preds "$OUT_DIR/preds.jsonl"
  --out-summary "$OUT_DIR/summary.json"
  --out-details "$OUT_DIR/details.jsonl"
)
if [[ -n "$EXAMPLE" ]]; then
  SCORE_CMD+=(--example "$EXAMPLE")
fi
if [[ -n "$LIMIT" ]]; then
  SCORE_CMD+=(--limit "$LIMIT")
fi

"${SCORE_CMD[@]}"

if [[ "$REPAIR" == "1" ]]; then
  python3 competition/eval/text_repair.py \
    --data "$DATA" \
    --predictions "$OUT_DIR/preds.jsonl" \
    --out "$OUT_DIR/preds_repaired.jsonl"
  REPAIR_SCORE_CMD=(
    python3 competition/eval/score.py
    --data "$DATA"
    --predictions "$OUT_DIR/preds_repaired.jsonl"
    --model "${SERVED_NAME}+repair"
    --out-summary "$OUT_DIR/summary_repaired.json"
    --out-details "$OUT_DIR/details_repaired.jsonl"
  )
  if [[ -n "$LIMIT" ]]; then
    REPAIR_SCORE_CMD+=(--limit "$LIMIT")
  fi
  "${REPAIR_SCORE_CMD[@]}"
fi
