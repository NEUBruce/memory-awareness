#!/usr/bin/env bash
# Record real agent traffic: run tau2-bench-Verified with the local model behind
# the logging proxy. llama-server must already be running on SERVER_URL
# (start it with server/launch.sh in another terminal).
#
#   bash workload/collect.sh            # all 50 airline tasks
#   NUM_TASKS=5 bash workload/collect.sh   # quick smoke test
#
# Env knobs:
#   TAU2_DIR    path to the tau2-bench-verified checkout (default $TEAM/tau2-bench-verified)
#   DOMAIN      airline (default) | retail | telecom
#   NUM_TASKS   limit number of tasks (default: all)
#   CONC        concurrent simulations (default 4; the dataset builder untangles them)
#   MAX_STEPS   tau2 max steps per simulation (default 100)
#   NAME        run name; tau2 saves to $TAU2_DIR/data/simulations/$NAME.json
#               (re-running with the same NAME resumes)
#   MODEL_NAME  name sent to the server (default qwen3-8b; llama-server ignores it)
#
# Outputs (in this repo), one pair per NAME so a smoke test never mixes into the real run:
#   logs/bodies_$NAME.jsonl  every request/response that went through the proxy
#   logs/proxy_$NAME.csv     per-request timing rows
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)

TAU2_DIR=${TAU2_DIR:-${TEAM:-$HOME}/tau2-bench-verified}
DOMAIN=${DOMAIN:-airline}
CONC=${CONC:-4}
MAX_STEPS=${MAX_STEPS:-100}
NAME=${NAME:-collect_${DOMAIN}}
MODEL_NAME=${MODEL_NAME:-qwen3-8b}
SERVER_URL=${SERVER_URL:-http://127.0.0.1:8080}
PROXY_PORT=${PROXY_PORT:-9000}

if ! curl -sf "$SERVER_URL/health" >/dev/null; then
  echo "llama-server is not reachable at $SERVER_URL — start it first (bash server/launch.sh)." >&2
  exit 1
fi
if ! command -v tau2 >/dev/null; then
  echo "'tau2' command not found. Activate the tau2 venv first: source $TAU2_DIR/.venv/bin/activate" >&2
  exit 1
fi

mkdir -p logs
python3 proxy/proxy.py --port "$PROXY_PORT" --upstream "$SERVER_URL" --k 64 \
  --log-csv "logs/proxy_$NAME.csv" --log-bodies "logs/bodies_$NAME.jsonl" \
  --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
  > "logs/proxy_$NAME.out" 2>&1 &
PROXY_PID=$!
trap 'kill $PROXY_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 50); do
  curl -sf "http://127.0.0.1:$PROXY_PORT/admin/stats" >/dev/null && break
  sleep 0.2
done

LLM_ARGS="{\"api_base\": \"http://127.0.0.1:$PROXY_PORT/v1\", \"api_key\": \"dummy\", \"temperature\": 0.0}"
EXTRA=()
if [[ -n "${NUM_TASKS:-}" ]]; then EXTRA+=(--num-tasks "$NUM_TASKS"); fi

echo "[collect] domain=$DOMAIN conc=$CONC max_steps=$MAX_STEPS name=$NAME"
echo "[collect] progress (requests so far): wc -l $REPO/logs/bodies_$NAME.jsonl"
cd "$TAU2_DIR"
tau2 run \
  --domain "$DOMAIN" \
  --agent-llm "openai/$MODEL_NAME" --agent-llm-args "$LLM_ARGS" \
  --user-llm "openai/$MODEL_NAME" --user-llm-args "$LLM_ARGS" \
  --num-trials 1 --max-concurrency "$CONC" --max-steps "$MAX_STEPS" \
  --save-to "$NAME" "${EXTRA[@]}"

SIM="$TAU2_DIR/data/simulations/$NAME.json"
echo "[collect] done. tau2 results: $SIM"
echo "[collect] next: python3 workload/build_dataset.py --bodies logs/bodies_$NAME.jsonl --sims $SIM"
