#!/usr/bin/env bash
cd "$(dirname "$0")"
BASE="--ctx 32768 --agents 12 --user-delay 3.5"
# ① 主实验：短/长/混合 × K=1,2,4,8，每组 10 分钟
python3 experiments/sweep.py --mode unified $BASE --duration 600 --ks 1,2,4,8 --mixes dev_short,dev_long,dev_mixed --tool-delay 0.5 --out results/e3_main
# ② 步骤间空闲：工具延迟 0 秒 / 2 秒
python3 experiments/sweep.py --mode unified $BASE --duration 360 --ks 2,8 --mixes dev_mixed --tool-delay 0 --out results/e4_tool0
python3 experiments/sweep.py --mode unified $BASE --duration 360 --ks 2,8 --mixes dev_mixed --tool-delay 2 --out results/e4_tool2
# ③ 关闭前缀缓存
python3 experiments/sweep.py --mode unified $BASE --duration 360 --ks 2,8 --mixes dev_mixed --tool-delay 0.5 --cache-prompt 0 --out results/e5_nocache
# ④ llama.cpp 原生按槽位平分 KV
python3 experiments/sweep.py --mode static $BASE --duration 360 --ks 1,2,4,8 --mixes dev_mixed --tool-delay 0.5 --out results/e6_static
echo "ALL DONE"
