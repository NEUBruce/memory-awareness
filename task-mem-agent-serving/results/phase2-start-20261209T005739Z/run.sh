#!/usr/bin/env bash
set -euo pipefail
phase2_run=$(dirname "$(realpath "$0")")
cd "$phase2_run/../.."
export LD_LIBRARY_PATH="$phase2_run/runtime:${LD_LIBRARY_PATH:-}"
exec /home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/.venv/bin/python -m agentserve.phase2 start \
  --out "$phase2_run" --tau2-root /home/hal217/private/tau2-bench-verified \
  --server /home/hal217/private/CSE291A/llama.cpp/build/bin/llama-server \
  --model ../../models/Qwen3-8B-Q4_K_M.gguf
