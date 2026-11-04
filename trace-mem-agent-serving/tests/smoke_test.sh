#!/usr/bin/env bash
# End-to-end check of the whole pipeline with the FAKE server (no GPU, ~1–2 min).
# Everything goes to tests_out/, nothing touches data/ or results/.
#
#   bash tests/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MOCK=1 MOCK_TIME_SCALE=0.05
OUT=tests_out
rm -rf "$OUT" && mkdir -p "$OUT/logs"
PORT_S=18080; PORT_P=19000
cleanup() { kill ${MPID:-} ${PPID2:-} 2>/dev/null || true; }
trap cleanup EXIT

echo "== 1/4 fake tau2 traffic through the logging proxy"
python3 mock/mock_llama_server.py -c 32768 -np 8 --kv-unified --port $PORT_S > "$OUT/logs/mock.out" 2>&1 &
MPID=$!
python3 proxy/proxy.py --port $PORT_P --upstream http://127.0.0.1:$PORT_S --k 64 \
  --log-csv "$OUT/logs/proxy.csv" --log-bodies "$OUT/logs/bodies.jsonl" > "$OUT/logs/proxy.out" 2>&1 &
PPID2=$!
sleep 1.5
python3 tests/fake_tau2.py --proxy http://127.0.0.1:$PORT_P --tasks 20 --conc 5 --sims-out "$OUT/logs/sims.json"
cleanup; sleep 0.5

echo "== 2/4 build dataset"
python3 workload/build_dataset.py --bodies "$OUT/logs/bodies.jsonl" --sims "$OUT/logs/sims.json" --out "$OUT/data" \
  | grep -E "^\[dataset\]"

echo "== 3/4 tiny sweeps (unified + static)"
for MODE in unified static; do
  python3 experiments/sweep.py --mode $MODE --ctx 16384 --ks 2,4 --mixes dev_long --data "$OUT/data" \
    --agents 6 --duration 8 --drain 6 --tool-delay 0.05 --user-delay 0.2 \
    --server-port $PORT_S --proxy-port $PORT_P --out "$OUT/results/$MODE" | grep -E "replay\]|WARNING" || true
done

echo "== 4/4 analysis"
python3 analysis/analyze.py "$OUT/results/unified" "$OUT/results/static" --out "$OUT/summary" --warmup 2 | tail -8
ls "$OUT/summary"/fig_*.png >/dev/null && echo "SMOKE TEST PASSED — outputs in $OUT/"
