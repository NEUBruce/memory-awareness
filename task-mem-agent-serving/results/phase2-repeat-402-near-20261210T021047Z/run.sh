#!/usr/bin/env bash
set -euo pipefail
phase2_run=$(dirname "$(realpath "$0")")
cd "$phase2_run/../.."
phase2_python=/home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/.venv/bin/python
export SSL_CERT_FILE
SSL_CERT_FILE=$("$phase2_python" -m certifi)
export LD_LIBRARY_PATH="$phase2_run/runtime:${LD_LIBRARY_PATH:-}"
if [[ -d "$phase2_run/source/agentserve" ]]; then
  export PYTHONPATH="$phase2_run/source:${PYTHONPATH:-}"
else
  export PYTHONPATH="$PWD:${PYTHONPATH:-}"
fi
exec "$phase2_python" -P -m agentserve.phase2 heldout \
  --out "$phase2_run" --tau2-root /home/hal217/private/tau2-bench-verified \
  --server /home/hal217/private/CSE291A/llama.cpp/build/bin/llama-server \
  --model ../../models/Qwen3-8B-Q4_K_M.gguf \
  --selection "$phase2_run/dev-selection.json" \
  --heldout-seed 402 --heldout-scene near-mixed
