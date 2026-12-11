# Phase 2: token-budget admission and pinned slots

Replay experiments for Phase 2. Nothing outside this folder is changed: the Phase 1 code stays as it was, and the request bodies are still built by `runner/replay.py`.

| Group | Policy | |
|---|---|---|
| A | `fifo`, best fixed K from the dev runs | tuned baseline |
| B | `fifo`, K = 4 | same concurrency cap as C and D, no budget |
| C | `budget`, K_max = 4 | strict FIFO + token budget |
| D | `slot`, K_max = 4 | token budget + one pinned llama.cpp slot per task |

| File | What it does |
|---|---|
| `scheduler.py` | The admission policies |
| `proxy.py` | Scheduler proxy in front of llama-server, all groups use it |
| `replay.py` | Replays every task of a mix exactly once, until all are over |
| `run.py` | Runs a stage: starts server, proxy and monitor for every run; resumable |
| `summarize.py` | One row per run: `results/phase2_replay/summary.csv` |
| `check_slot.py` | Checks that `id_slot` keeps a task's history cached (about 3 min) |
| `overnight.sh` | Waits for a running stage, then runs everything that is left |
| `test_scheduler.py` | Scheduler tests, no GPU needed |
| `mock_server.py` | Fake llama-server with a KV model, for testing with `MOCK=1` |

Run from `trace-mem-agent-serving/`:

```bash
python3 phase2_replay/test_scheduler.py        # no GPU
python3 phase2_replay/check_slot.py            # GPU, ~3 min
nohup python3 phase2_replay/run.py dev     > phase2_dev.log     2>&1 &
nohup python3 phase2_replay/run.py main    > phase2_main.log    2>&1 &   # after dev
nohup python3 phase2_replay/run.py arrival > phase2_arrival.log 2>&1 &   # after main
python3 phase2_replay/summarize.py
```

Fixed for all groups: Qwen3-8B Q4_K_M, 32,768-token shared pool, 16 slots, 12 agents, tool delay 0.5 s, user delay 3.5 s, time cap 45 min per run. Budget: 5% margin, 512 tokens reserved per request. The dev stage uses only `dev_*` tasks; `main` and `arrival` use only `heldout_*` tasks.
