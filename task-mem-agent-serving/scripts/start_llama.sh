#!/usr/bin/env bash
# Must keep model, slots, context, cache, precision unchanged across K trials.
set -euo pipefail
: "${LLAMA_SERVER:?Set LLAMA_SERVER=/path/to/llama-server}"
: "${MODEL_GGUF:?Set MODEL_GGUF=/path/to/model.gguf}"
exec "$LLAMA_SERVER" \
    -m "$MODEL_GGUF" --alias edge-agent --jinja \
    --host 127.0.0.1 --port 8080 \
    --parallel "${BACKEND_SLOTS:-8}" \
    --ctx-size "${BACKEND_CTX:-32768}" \
    --metrics
