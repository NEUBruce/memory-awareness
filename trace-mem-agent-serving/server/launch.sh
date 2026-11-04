#!/usr/bin/env bash
# Start llama-server by hand (for collection and debugging).
#
#   CTX=32768 NP=8 KVU=1 bash server/launch.sh
#
# CTX  total KV budget in tokens (-c)        default 32768
# NP   number of slots (-np)                 default 8
# KVU  1 = --kv-unified, 0 = --no-kv-unified default 1
# PORT default 8080
# Binary / model / extra flags come from LLAMA_SERVER, MODEL, SERVER_EXTRA
# (see common/serverctl.py). MOCK=1 starts the fake server instead.
set -euo pipefail
cd "$(dirname "$0")/.."
CTX=${CTX:-32768}
NP=${NP:-8}
KVU=${KVU:-1}
PORT=${PORT:-8080}
mkdir -p logs
CMD=$(python3 -c "
import sys, shlex
sys.path.insert(0, '.')
from common.serverctl import server_cmd
print(' '.join(shlex.quote(c) for c in server_cmd($CTX, $NP, bool($KVU), port=$PORT)))
")
echo "[launch] $CMD"
eval "$CMD" 2>&1 | tee logs/server.log
