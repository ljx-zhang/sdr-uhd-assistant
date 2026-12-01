#!/usr/bin/env bash
# Launch an OpenAI-compatible vLLM backend on the lab Linux A100 server.
#
# Usage on the A100 server:
#   MODEL=Qwen/Qwen2.5-7B-Instruct PORT=8000 bash scripts/run_vllm_server.sh
#
# Then forward the port from your laptop:
#   ssh -L 8000:127.0.0.1:8000 <user>@<lab-a100-ip>
#
# And start the local FastAPI gateway against vLLM:
#   $env:LLM_BASE_URL="http://127.0.0.1:8000"
#   $env:LLM_MODEL="Qwen/Qwen2.5-7B-Instruct"
#   sdr-assistant serve --port 8001

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$MODEL}"

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --enable-prefix-caching
