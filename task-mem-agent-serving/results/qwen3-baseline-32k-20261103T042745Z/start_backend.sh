#!/usr/bin/env bash
set -euo pipefail
exec /home/hal217/private/CSE291A/llama.cpp/build/bin/llama-server -m /tmp/agentserve-models/Qwen3-8B-Q4_K_M/Qwen3-8B-Q4_K_M.gguf --alias edge-agent --jinja --host 127.0.0.1 --port 8080 --parallel 4 --ctx-size 131072 --gpu-layers all --fit off --flash-attn on --cache-ram 0 --no-context-shift --threads 6 --threads-batch 6 --metrics --chat-template-kwargs '{"enable_thinking":true}' --reasoning-format deepseek --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --seed 300
