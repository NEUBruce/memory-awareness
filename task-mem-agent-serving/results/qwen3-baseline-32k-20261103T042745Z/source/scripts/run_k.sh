#!/usr/bin/env bash
# Usage: ./scripts/run_k.sh 2 configs/experiment.yaml results/K2-run1
# Assumes llama-server already runs on :8080 with fixed S/context/model settings.
set -euo pipefail
K="${1:?Usage: $0 K CONFIG OUT_DIR}"
CONFIG="${2:?Missing config YAML}"
OUT="${3:?Missing output directory}"
mkdir -p "$(dirname "$OUT")"
# Resolve output to absolute path for gateway logs; driver refuses nonempty folders.
OUT="$(python -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$OUT")"
mkdir -p "$OUT"
if [[ -e "$OUT/metadata.json" || -e "$OUT/tasks.jsonl" || -e "$OUT/gateway.log" ]]; then
  echo "Output directory already contains run data: $OUT" >&2
  exit 1
fi
export AGENT_K="$K"
export AGENT_UPSTREAM="${AGENT_UPSTREAM:-http://127.0.0.1:8080}"
export AGENT_REQUEST_LOG="$OUT/requests.jsonl"
if ! curl -fsS --max-time 5 "$AGENT_UPSTREAM/v1/models" >/dev/null; then
  echo "Inference backend is not ready: $AGENT_UPSTREAM/v1/models" >&2
  exit 1
fi
uvicorn agentserve.gateway:app --host 127.0.0.1 --port 8001 >"$OUT/gateway.log" 2>&1 &
GATEWAY_PID=$!
python -m agentserve.monitor ${LLAMA_PID:+--pid "$LLAMA_PID"} \
  --metrics-url "$AGENT_UPSTREAM/metrics" --out "$OUT/memory.jsonl" --interval 0.5 \
  >"$OUT/monitor.log" 2>&1 &
MONITOR_PID=$!
cleanup() {
  kill "$GATEWAY_PID" "$MONITOR_PID" 2>/dev/null || true
  wait "$GATEWAY_PID" "$MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT
for i in $(seq 1 50); do
  if curl -fsS 'http://127.0.0.1:8001/healthz' >/dev/null 2>&1; then break; fi
  if ! kill -0 "$GATEWAY_PID" 2>/dev/null; then
    echo 'Gateway startup failed. Inspect gateway.log' >&2; exit 1
  fi
  sleep 0.2
done
curl -fsS 'http://127.0.0.1:8001/healthz' >/dev/null
# Refuse to accidentally connect to a stale gateway process with the wrong K.
python - "$K" <<'PY_CHECK'
import json, sys, urllib.request
actual=json.load(urllib.request.urlopen('http://127.0.0.1:8001/scheduler/status',timeout=2))['limit']
if actual != int(sys.argv[1]):
    raise SystemExit(f'Gateway K={actual}, but experiment requested K={sys.argv[1]}')
PY_CHECK
if ! kill -0 "$GATEWAY_PID" 2>/dev/null; then
  echo 'New gateway failed to bind; port 8001 may already be in use' >&2; exit 1
fi
python -m agentserve.driver --config "$CONFIG" --k "$K" --out "$OUT"
