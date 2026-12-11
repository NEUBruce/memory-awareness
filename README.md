# Memory-Aware Agent Edge Serving

CSE 291A course project, Option 1. This repository covers Phase 1 (FIFO baseline and profiling) and Phase 2 (memory-aware admission).

**Final report:** [`reports/final-report-en/final-report.en.pdf`](reports/final-report-en/final-report.en.pdf) (LaTeX source and figure script in the same folder). Phase 1 report: [`phase-1-report.pdf`](phase-1-report.pdf).

**Research question:** When does fixed-concurrency serving become inefficient for mixed agent workloads, and can memory-aware adaptive concurrency complete more agent work while keeping memory bounded?

Multi-step LLM agents re-send their whole conversation on every step, so each request is longer than the last and needs more KV-cache memory. We serve such agents with llama.cpp behind a FIFO scheduler that admits at most K requests at a time, and measure where fixed K stops working.

Two complementary experiments study this question:
- a **trace-driven replay**, built for controlled comparison;
- **live τ²-bench runs**, built for realism and task quality.

## Repository layout

```text
.
├── trace-mem-agent-serving/   Trace-driven replay: code, dataset, raw results (README in English)
│   └── phase2_replay/         Phase 2 replay scheduler: FIFO, Budget, Budget+Slot
├── task-mem-agent-serving/    Live τ²-bench task runs: agentserve package, configs, reports, raw results (README in Chinese)
└── reports/                   Final report (English and Chinese), Phase 1 combined analysis
```

Each folder is self-contained, with its own README, setup steps and results.

## The two experiments

| | [Trace-driven replay](trace-mem-agent-serving/) | [Live τ²-bench runs](task-mem-agent-serving/) |
|---|---|---|
| Method | The agent calls of all 50 τ²-Bench-Verified airline tasks (1,004 calls) are recorded once. Every configuration replays the same calls, closed-loop, with controlled tool delay and user think time | Agents solve real τ² tasks online through a FIFO gateway. Each task is scored by the τ² evaluator |
| Domains | airline | airline, retail, telecom |
| Model | Qwen3-8B Q4_K_M, thinking off, temperature 0 | Qwen3-8B Q4_K_M, thinking on, temperature 0.6 |
| User simulator | Not needed during replay (human think time 3.5 s) | External OpenAI-compatible API |
| KV budget | 32,768-token shared pool. Server runs 16 slots and the proxy admits K requests; a static-split variant uses `-np K` | 131,072-token pool with at most 32,768 tokens per request (pilot and slot calibration) |
| Hardware | 1g.24gb MIG slice of RTX PRO 6000 Blackwell (UCSD DataHub) | NVIDIA A30 24 GB (pilot), Blackwell MIG (high-concurrency runs) |
| Scale | 22 configurations: K ∈ {1, 2, 4, 8} × short / long / mixed tasks, plus tool-delay, prefix-cache and KV-layout ablations | Pilot K = 1/2/4; three-domain profile (18 tasks); 4/8-slot calibration (24 runs); high-concurrency sweep (144 runs, 138 scored); supplement (168 runs, all scored) |
| Strengths | Identical workload in every run (run-to-run difference below 0.3%), so K can be compared fairly | Task success rate, long thinking outputs, several domains; separates N, K and S |
| Limits | Content is fixed, so no task success; short outputs only | Generation paths differ between runs; few samples per condition, so P95 is descriptive only |

Both experiments use three separate knobs, and only K is swept in each experiment:

| Symbol | Meaning |
|---|---|
| N | Number of agent tasks running at the same time |
| K | Number of LLM requests the scheduler lets into llama.cpp at once |
| S | Number of llama.cpp slots |

## Phase 1 findings

1. **The memory bottleneck is the shared KV pool, and GPU memory does not show it.**
   - llama.cpp preallocates the KV cache at startup, so peak GPU memory is flat across K: about 22.8 GiB in every live condition, and fixed per KV budget in replay experiment E1.
   - Pressure appears as pool occupancy and then as failed requests.
2. **Too many requests in flight fail on capacity, and the failures come late.**
   - Replay: at K = 4, long tasks fail at steps 8–21 once their combined context outgrows the 32k pool (20% completion, 85% of their work wasted); at K = 8, every mix collapses.
   - Live runs: S16/K16 hit shared-KV capacity failures, and K12 produced recoverable capacity errors.
3. **The safe K depends on the KV budget and on context length.**
   - Replay with the 32k pool: best fixed K = 2. Short tasks stay safe at K = 4; long tasks do not.
   - Live runs with the larger pool: S16/K8 is recommended as the fixed-concurrency reference.
4. **How much extra concurrency pays depends on the request mix.**
   - Replayed calls are prefill-heavy (input : output = 119 : 1). Compute is already saturated at K = 1–2, so larger K adds little throughput.
   - Live runs with long thinking outputs still gain from more concurrency: at equal success (2/8), batch time was 708 s for S4/K4, 578 s for S8/K4 and 478 s for S8/K8.
5. **Context reuse matters, but it competes for the same pool.**
   - Turning the prefix cache off halves replay throughput.
   - In the live runs, more slots at the same K shortened batch time (S4/K4 vs S8/K4).
   - Retained contexts occupy the same KV pool that running requests need.
6. **Task quality did not change with K in the live runs** (1/4 in the pilot and 2/8 in the calibration at every K). The 8B model limits success.

**Phase 2 direction (from Phase 1):** admit requests by a token budget — each task's current context plus its expected growth, including thinking output — rather than by request count or GPU memory. Keep retention (S) separate from execution (K) so that prefixes stay resident. Compare against the best fixed K tuned on development tasks: replay gives the fair comparison, live runs measure task success, and held-out tasks are used for the final evaluation.

## Phase 2: memory-aware admission

We compare three admission policies in front of llama.cpp:

| Policy | Rule | Where |
|---|---|---|
| FIFO-K | Strict FIFO, at most K requests in flight (Phase 1 baseline) | both |
| Budget | FIFO plus a token gate: a request of size W = prompt + generation reserve G enters only if the reservations of all running requests plus W fit into the pool minus a fixed margin | both |
| Budget+Slot | Budget plus task-level accounting: each admitted task keeps one llama.cpp slot (`id_slot`), idle tasks' retained histories count against the pool, resident tasks get growth headroom, later-arriving idle tasks are evicted when space runs out, and a reused slot is erased first if its old context is larger than the new reservation | replay only |

**Main results** (details in the final report):

- **Replay, 32,768-token pool, cap 4.** FIFO-4 completes 1/13 long and 13/25 mixed tasks; Budget raises this to 8/13 and 22/25, 21/25 but is slower than tuned FIFO-1. Budget+Slot completes every task in every scenario, with 40–45% higher mixed and 56% higher long-task throughput than FIFO-1, and cuts new prompt tokens per step from about 3,900 to 600. Costs: no gain on short-only batches, and longer waits for short tasks in closed-loop mixed load.
- **Live, 131,072-token pool, thinking on.** In a burst of 24 tasks, Budget reduces backend capacity events from 8 to 1 relative to FIFO-16. On held-out tasks the budget never binds; Budget and tuned FIFO-8 each succeed on 10/24 in the two near-saturation pairs, and token counting costs 73–84 ms per request at P95.

**Phase 2 code and results:**

| Part | Code | Results |
|---|---|---|
| Replay | [`trace-mem-agent-serving/phase2_replay/`](trace-mem-agent-serving/phase2_replay/) (stdlib only; see its README for commands; groups A/K2/B/C/D = FIFO-1/FIFO-2/FIFO-4/Budget/Budget+Slot) | `trace-mem-agent-serving/results/phase2_replay/summary.csv` and one folder per run; first Budget+Slot prototype in `results/phase2_replay_D_before_fix/`; logs `phase2_dev.log`, `phase2_all.log` |
| Live | `task-mem-agent-serving/agentserve/admission.py`, `gateway.py`, `phase2.py`, `phase2_report.py` | `task-mem-agent-serving/results/phase2-dev-*`, `phase2-heldout-*`, `phase2-repeat-*`, `phase2-stress-*`, `phase2-heldout-report-summary.csv` |

Tests without a GPU: `python3 phase2_replay/test_scheduler.py` (from `trace-mem-agent-serving/`) and `pip install -e '.[test]' && pytest` (from `task-mem-agent-serving/`).

## Getting started

Both parts use llama.cpp with CUDA, the Qwen3-8B Q4_K_M GGUF model and τ²-Bench-Verified. The server configurations differ (thinking mode, KV budget, slots), so reproduce each experiment with its own scripts and frozen configs:

- **Trace replay:** [`trace-mem-agent-serving/README.md`](trace-mem-agent-serving/README.md) covers building llama.cpp, downloading the model, restoring the dataset, running all experiments, and producing the tables. No external API is needed; τ²-bench is required only to re-record the dataset.
- **Live runs:** [`task-mem-agent-serving/README.md`](task-mem-agent-serving/README.md) covers setting up the `agentserve` environment, starting the backend with the frozen command and running each K condition. The user simulator calls an external API: put the key only in `OPENAI_API_KEY`. Real runs use API quota.

## Where the results are

| Experiment | Main files |
|---|---|
| Trace replay | `trace-mem-agent-serving/results/overview_360.txt` (all 22 runs on one time window); per-run raw data in `results/<exp>/<mix>/k<K>_r0/`; dataset in `data/` |
| Phase 2 | See the Phase 2 table above |
| Live runs | Phase 1 report `task-mem-agent-serving/docs/phase1-report.zh-CN.md`; metrics `results/phase1-report-analysis/metrics.json`; reports for the high-concurrency sweep, the supplement, the slot calibration and the domain profile in the matching `results/*/REPORT.md` |

## Upstream projects

- [τ²-Bench-Verified](https://github.com/amazon-agi/tau2-bench-verified)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Qwen3-8B GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF)
