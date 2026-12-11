#!/usr/bin/env bash
set -euo pipefail
phase2_run=$(dirname "$(realpath "$0")")
cd "$phase2_run/../.."
phase2_python=/home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/.venv/bin/python
export SSL_CERT_FILE
SSL_CERT_FILE=$("$phase2_python" -m certifi)
export LD_LIBRARY_PATH="$phase2_run/runtime:${LD_LIBRARY_PATH:-}"
if [[ -f "$phase2_run/protocol.json" ]]; then
  export PYTHONPATH="$phase2_run/source:${PYTHONPATH:-}"
else
  export PYTHONPATH="$PWD:${PYTHONPATH:-}"
fi
exec "$phase2_python" -P -m agentserve.phase2 start \
  --out "$phase2_run" --tau2-root /home/hal217/private/tau2-bench-verified \
  --server /home/hal217/private/CSE291A/llama.cpp/build/bin/llama-server \
  --model ../../models/Qwen3-8B-Q4_K_M.gguf \
  --fifo-smoke-from /home/hal217/teams/option-1-group-20/repo/task-mem-agent-serving/results/phase2-start-20261209T005937Z
