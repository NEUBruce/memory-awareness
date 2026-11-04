# Memory-Aware Agent Edge Serving

CSE 291A course project, Option 1.

Multi-step LLM agents re-send their whole conversation on every step, so each request is longer than the last and holds more KV-cache memory. On a memory-constrained server, a fixed concurrency limit either leaves the GPU idle or overcommits memory.

**Research question:** When does fixed-concurrency serving become inefficient for mixed agent workloads, and can memory-aware adaptive concurrency complete more agent work while keeping memory bounded?

This repository contains Phase 1:
- a FIFO scheduler with fixed concurrency K, placed in front of llama.cpp;
- a dataset recorded from real τ²-bench agent runs;
- a closed-loop replay harness, the experiment scripts, and all raw results.

## Repository layout

| Path | What it does |
|---|---|
| `server/launch.sh` | Start llama-server by hand (used for data collection and checks) |
| `proxy/proxy.py` | Scheduler proxy: FIFO queue with at most K requests in flight; logs every request. `POST /admin/set_k` changes K at runtime (for Phase 2) |
| `monitor/monitor.py` | Samples GPU memory, llama.cpp `/slots` and `/metrics`, and the proxy queue every 0.2 s |
| `workload/collect.sh` | Runs τ²-bench through the logging proxy and records every request |
| `workload/build_dataset.py` | Turns the recording into the dataset: traces, task table, dev / held-out mixes, statistics |
| `runner/replay.py` | Replays recorded tasks with N concurrent agents, controlled tool delay and user think time |
| `experiments/e1_memory.py` | E1: GPU memory breakdown (weights, KV cache, compute buffers) |
| `experiments/sweep.py` | Workload mix × K sweeps; starts and stops server, proxy and monitor; resumable |
| `run_phase1.sh` | All Phase 1 replay experiments (E3–E6) in one script |
| `analysis/analyze.py` | Per-experiment summary tables, best K, figures |
| `analysis/window_summary.py` | One table for all runs on a common time window |
| `data/` | The dataset |
| `logs/` | Raw recording of the collection run |
| `results/` | Raw and summarized results of all Phase 1 experiments |
| `mock/`, `tests/` | Fake llama-server and an end-to-end smoke test (no GPU needed) |

## Requirements

- **Machine:** Linux with an NVIDIA GPU of 24 GB or more.
  - We used UCSD DataHub, profile *(Group option-1-group-20) … scipy-ml-notebook (8 CPU, 16G RAM, 1 GPU)*.
  - The dataset was collected on an NVIDIA A30 (24 GB). The experiments ran on a 1g.24gb MIG slice of an RTX PRO 6000 Blackwell.
- **Build tools:** CUDA toolkit, CMake and gcc to build llama.cpp. We used CUDA 12.0 from the conda environment of the DataHub image.
- **Python 3.10+.** Experiment code uses only the standard library. Analysis needs `pandas`, `numpy` and `matplotlib`, which are preinstalled on DataHub.
- **Disk:** about 10 GB (model 5 GB, llama.cpp build, τ²-bench environment).

## Setup

### 1. Environment variables

All paths hang off one base directory, `TEAM`. On DataHub this is the shared group folder; anywhere else, any directory works.

```bash
cat >> ~/.bashrc <<'EOF'
export TEAM=~/teams/option-1-group-20
export HF_HOME=$TEAM/hf_cache
export LLAMA_SERVER=$TEAM/llama.cpp/build/bin/llama-server
export MODEL=$TEAM/models/Qwen3-8B-Q4_K_M.gguf
export TAU2_DIR=$TEAM/tau2-bench-verified
export PATH=$HOME/.local/bin:$PATH
umask 002   # lets group members edit shared files
EOF
source ~/.bashrc
```

New DataHub terminals do not always read `~/.bashrc`, so run `source ~/.bashrc` in every new terminal.

### 2. Clone this repository

```bash
cd $TEAM
git clone https://github.com/<owner>/<repo>.git mem-agent-serving
cd mem-agent-serving
```

### 3. Build llama.cpp

```bash
cd $TEAM
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 785322d17
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DGGML_NATIVE=OFF \
  -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,/opt/conda/lib"
cmake --build build --target llama-server -j 8
ls -lh build/bin/llama-server
```

Why these flags:
- **`CMAKE_CUDA_ARCHITECTURES=80`:** compiles for the A30 (sm_80) and also embeds PTX. On newer GPUs such as Blackwell, the driver JIT-compiles that PTX when the server starts. All our experiments used this one build, so results are comparable with each other. For best speed on your own GPU, set its architecture instead (for example `120` for RTX PRO 6000 Blackwell, which needs CUDA ≥ 12.8).
- **`GGML_NATIVE=OFF`:** avoids CPU instructions specific to the build machine. DataHub can move a container to a different CPU, and a native build then crashes with `SIGILL` (exit code -4).
- **`BUILD_SHARED_LIBS=OFF` and the rpath:** avoid loader errors with the conda CUDA libraries in `/opt/conda/lib`. If CUDA is installed system-wide, drop the rpath flag.

### 4. Download the model

Qwen3-8B, Q4_K_M quantization, about 5 GB:

```bash
pip install --user -U huggingface_hub
mkdir -p $TEAM/models
hf download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf --local-dir $TEAM/models
ls -lh $MODEL
```

### 5. Check the server

Terminal 1:

```bash
cd $TEAM/mem-agent-serving
CTX=32768 NP=16 KVU=1 bash server/launch.sh
```

Terminal 2:

```bash
curl -s localhost:8080/health
curl -s localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":16}'
```

Press Ctrl-C in terminal 1 to stop the server. The experiment scripts start and stop their own server.

Every server these scripts start gets `-ngl 99 --jinja --metrics -t 8 -tb 8 --reasoning off --no-context-shift`. To change this:
- set `SERVER_EXTRA` to replace the last two flags;
- set `LLAMA_THREADS` to change the thread count.

See `common/serverctl.py` for details.

### 6. Smoke test (no GPU)

```bash
cd $TEAM/mem-agent-serving
bash tests/smoke_test.sh
```

This runs the whole pipeline against a fake server in 1–2 minutes and should end with `SMOKE TEST PASSED`. All output goes to `tests_out/`.

### 7. τ²-bench (only to re-collect the dataset)

```bash
cd $TEAM
git clone https://github.com/amazon-agi/tau2-bench-verified
cd tau2-bench-verified
git checkout 864350a
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install mcp
deactivate
```

The airline tasks, policy and database are in `$TAU2_DIR/data/tau2/domains/airline/` (`tasks.json`, `policy.md`, `db.json`).

## Dataset

The dataset is included in this repository, so the experiments do not need τ²-bench.

Files larger than 50 MB are stored gzip-compressed. Restore them once after cloning:

```bash
cd $TEAM/mem-agent-serving
find . -name "*.gz" -not -path "./.git/*" | while read f; do [ -e "${f%.gz}" ] || gunzip -k "$f"; done
```

**How it was made.** We ran all 50 airline tasks of τ²-Bench-Verified (commit `864350a`):
- Qwen3-8B on llama.cpp played both the customer-service agent and the user simulator, with temperature 0 and thinking off.
- A logging proxy recorded all 1,486 requests.
- We keep only the 1,004 agent calls. In real use the user is a human, so user-simulator calls are used only to estimate user think time.
- τ²-bench re-sends the whole conversation on every call, so call n+1 starts with exactly the messages of call n. Chaining calls by this prefix relation rebuilds all 50 tasks.

| File | Content |
|---|---|
| `data/traces.jsonl` | One agent call per line: full messages, tools, input and output token counts. The replay reads this |
| `data/tasks.csv` | One task per line: steps, context growth, tokens, τ²-bench reward, length class, split |
| `data/mixes/*.json` | Task lists: `dev_short`, `dev_long`, `dev_mixed`, `heldout_short`, `heldout_long`, `heldout_mixed` |
| `data/dataset_stats.json`, `data/fig_dataset.png` | Summary statistics and figure |
| `data/raw/collect_airline.json` | τ²-bench's own results (full conversations, rewards) |
| `logs/bodies_collect_airline.jsonl` | Every request and response recorded by the proxy, including user-simulator calls |
| `logs/proxy_collect_airline.csv` | Timing and token counts of every recorded request |

| Statistic | Value |
|---|---|
| Tasks / agent calls | 50 / 1,004 |
| Agent calls per task | median 12, P90 50 |
| Input tokens per call | median 7,379, P90 14,194, max 23,929 |
| Output tokens per call | median 44, P90 155 |
| Input : output tokens | 119 : 1 |
| Final context, short / long tasks | median 6,466 / 10,877 tokens |
| Task success (τ²-bench reward) | 14% |

Tasks are split into short and long at the median final context (about 8k tokens). Each class is then split into dev and held-out halves with matched lengths, 25 tasks per split.

**Phase 1 uses only `dev_*`. The `heldout_*` mixes are reserved for the final Phase 2 evaluation.**

### Re-collecting (optional)

Terminal 1 starts the server used for collection (shared 64k pool, 8 slots):

```bash
cd $TEAM/mem-agent-serving
CTX=65536 NP=8 KVU=1 bash server/launch.sh
```

Terminal 2 runs the collection and builds the dataset:

```bash
source $TAU2_DIR/.venv/bin/activate
cd $TEAM/mem-agent-serving
NAME=smoke NUM_TASKS=3 bash workload/collect.sh   # quick check
bash workload/collect.sh                          # all 50 airline tasks, about 30 min
python3 workload/build_dataset.py --bodies logs/bodies_collect_airline.jsonl \
  --sims $TAU2_DIR/data/simulations/collect_airline.json
```

- Each `NAME` gets its own logs (`logs/bodies_<NAME>.jsonl`), so a smoke run never mixes into the real data.
- Re-running with the same `NAME` resumes: τ²-bench skips tasks that are already finished.
- To check progress, run `wc -l logs/bodies_collect_airline.jsonl` (one line per request).
- `build_dataset.py` prints the final context of long tasks and how many of them fit in different `-c` budgets; use this to choose `--ctx`. We chose 32,768 so that about three long tasks fill the pool and K ≥ 4 creates memory pressure.
- When collection is done, stop the server with Ctrl-C. The experiment scripts start their own server.

To run the user simulator on another OpenAI-compatible API, set `USER_LLM` and `USER_LLM_ARGS`. Put the API key only in `OPENAI_API_KEY`, never in `USER_LLM_ARGS`: τ²-bench prints these arguments and saves them in its results file.

## Running the experiments

Make sure no other llama-server is running on port 8080 (`pkill -f llama-server`). For each configuration, the scripts start the server, the proxy and the monitor, run the replay, and stop everything again.

### E1: memory breakdown (about 10 min)

```bash
python3 experiments/e1_memory.py --ctx 8192,16384,32768,65536 --np 1,4,8
```

The run covers 24 configurations at 20–40 s each and writes `results/e1/e1_memory.csv` and `results/e1/fig_e1_memory.png`.

The script adds `-lv 4` so that the server prints the size of each buffer. If the log still has no sizes, it falls back to an estimate: total GPU memory from `nvidia-smi`, minus the model file size, minus the KV size from the formula. Such rows are marked `estimate` in the `source` column, and their compute column then also includes CUDA context overhead.

### E3–E6: replay sweeps (about 3 hours)

```bash
nohup bash run_phase1.sh > results_phase1.log 2>&1 &
grep -E "replay\]|ALL DONE" results_phase1.log | tail -5
```

`nohup` keeps the job running after the browser tab is closed. `tail -f results_phase1.log` shows live output; Ctrl-C there only stops the viewing, not the experiments.

All runs share the same setup:
- KV budget 32,768 tokens (about 4.5 GB);
- 12 concurrent agents, closed loop;
- user think time 3.5 s;
- the first 60 s are excluded from all metrics.

| Exp. | Varies | Output |
|---|---|---|
| E3 | mix (short, long, mixed) × K ∈ {1, 2, 4, 8}; shared KV pool, tool delay 0.5 s | `results/e3_main/` |
| E4 | tool delay 0 s and 2 s; mixed, K ∈ {2, 8} | `results/e4_tool0/`, `results/e4_tool2/` |
| E5 | prefix cache off; mixed, K ∈ {2, 8} | `results/e5_nocache/` |
| E6 | llama.cpp static split (`-np K`, each request gets 32,768 / K tokens); mixed, K ∈ {1, 2, 4, 8} | `results/e6_static/` |

Two KV layouts are compared:
- **Shared pool (E3–E5):** the server runs with 16 slots that share one KV pool, and the proxy admits at most K requests at a time.
- **Static split (E6):** llama.cpp itself has only K slots, and each slot gets an equal share of the pool.

Our E3 runs lasted 600 s and the others 360 s. All comparisons use the 60–360 s window (see Analysis).

**Resuming.** If the job is interrupted, run the same command again: configurations that already have a `DONE` file are skipped. First delete any run directory without `DONE`, because the proxy appends to its log.

Each run directory, `results/<exp>/<mix>/k<K>_r0/`, contains:
- `config.json` and `meta.json`: settings and start/stop times;
- `requests_client.csv`: every agent call as seen by the client;
- `tasks.csv`: every task, with status ok / failed / timeout and wasted tokens;
- `proxy.csv`: queue and service time, token and cache counts per request;
- `monitor.jsonl`: time series of slots, memory and queue;
- `server.log`, `replay.log`: logs.

### Running a single configuration

```bash
python3 experiments/sweep.py --mode unified --ctx 32768 --agents 12 --user-delay 3.5 \
  --duration 360 --ks 2 --mixes dev_mixed --tool-delay 0.5 --out results/try
```

## Analysis

All runs on one window (this produces the tables in the report):

```bash
python3 analysis/window_summary.py results > results/overview_360.txt
```

Per-experiment summary tables, best K and figures:

```bash
python3 analysis/analyze.py results/e3_main --out results/summary_e3_main
```

This writes `summary_runs.csv`, `summary.csv`, `best_k.csv`, `summary.md` and `fig_throughput / latency / failures / memory / timeline.png`.

Metric definitions:
- **window:** `analyze.py` measures from 60 s after the start (`--warmup`) to the end of the replay. `window_summary.py` uses 60–360 s for every run.
- **tasks/min:** tasks completed per minute in the window.
- **completion rate:** ok / (ok + failed + timeout).
- **cache hit:** cached prompt tokens / all prompt tokens.
- **wasted work:** tokens already processed for tasks that eventually failed, as a share of all processed tokens.
- **KV demand:** the summed prompt + output tokens of the requests running on the server at the same moment, divided by `-c`. Above 100% means the proxy admitted more than the KV budget holds, so the server has to queue internally or fail.
- **best K:** the K with the most tasks/min among those with ≥ 95% completion. `best_k.csv` also lists the smallest K that reaches 95% of peak throughput.

## Phase 1 findings in brief

- **Throughput is compute-bound.** With K = 1 the server already finishes a call every 1.4–1.9 s, and larger K barely raises throughput.
- **Over-admission fails late.** At K = 4, long tasks fail at steps 8–21 when their combined context outgrows the pool: 20% completion and 85% wasted work. At K = 8, all mixes collapse from the first step.
- **The safe K depends on context length.** Best fixed K is 2 for short tasks (K = 4 is still safe) and 1–2 for long and mixed. Overall, the best fixed K is 2.
- **Prefix reuse roughly doubles throughput.** Without the prompt cache, tokens/s drop by 50%. Tool delay (0–2 s) has no effect at this load.
- **The static split looks faster only because it rejects long requests.** At K = 4 it reaches 65% completion.
- **Memory pressure is invisible in GPU memory.** llama.cpp preallocates the KV cache at startup, so pressure shows up as pool occupancy and failed requests, not as a rising GPU memory curve.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `address already in use` | `pkill -f llama-server; pkill -f proxy/proxy.py` |
| Server exits with code -4 (`SIGILL`) | The CPU changed. Rebuild llama.cpp with `-DGGML_NATIVE=OFF` |
| `libcudart.so` or similar not found | Rebuild with the rpath flag, or `export LD_LIBRARY_PATH=/opt/conda/lib:$LD_LIBRARY_PATH` |
| `hf: command not found` | `export PATH=$HOME/.local/bin:$PATH` |
| `ModuleNotFoundError: mcp` when running τ²-bench | `pip install mcp` inside the τ²-bench venv |
| CMake fails on CURL or OpenSSL | Add `-DLLAMA_CURL=OFF`. The model is loaded from a local file, so downloads through the server are not needed |
| `/slots` or `/metrics` return nothing | The monitor records empty values and every other metric is unaffected. KV demand comes from the proxy log, so it is always available |
| Want to test without a GPU | Set `MOCK=1`: every script then uses the fake server in `mock/` |
