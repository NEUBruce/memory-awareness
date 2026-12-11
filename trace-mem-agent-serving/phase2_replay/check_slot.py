#!/usr/bin/env python3
"""Does pinning a task to a llama.cpp slot (id_slot) really keep its history cached?

Interleaves a few dev tasks, one request at a time, under three setups:
  1. Phase 1 flags, no id_slot      (what Phase 1 measured)
  2. Phase 2 flags, no id_slot      (the flags alone)
  3. Phase 2 flags, with id_slot    (group D)
and prints how many prompt tokens each step had to recompute. About 3 minutes.

    python3 phase2_replay/check_slot.py
"""

import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import serverctl  # noqa: E402
from phase2_replay import backend  # noqa: E402
from runner.replay import build_body, load_tasks  # noqa: E402

PORT = 8080
N_TASKS, N_STEPS = 4, 6


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:200]


def measure(tasks, pin):
    fresh, reused = [], 0
    prev = {}
    for i in range(N_STEPS):
        for s, steps in enumerate(tasks):
            body = json.loads(build_body(steps[i], "inline", 1))
            if pin:
                body["id_slot"] = s
            st, r = post("/v1/chat/completions", body)
            if st != 200:
                sys.exit(f"request failed: HTTP {st} {r}")
            p = r["usage"]["prompt_tokens"]
            n = r["timings"].get("prompt_n", p)
            if i > 0:
                fresh.append(n)
                reused += (p - n) >= prev[s] - 64     # nearly the whole previous prompt came from the cache
            prev[s] = p
    return sum(fresh) / len(fresh), reused / len(fresh)


def main():
    backend.preflight(PORT)
    all_tasks = load_tasks(os.path.join(ROOT, "data"))
    with open(os.path.join(ROOT, "data/mixes/dev_short.json")) as f:
        keys = [k for k in json.load(f)["task_keys"] if len(all_tasks[k]) >= N_STEPS][:N_TASKS]
    tasks = [all_tasks[k] for k in keys]
    out = tempfile.mkdtemp(prefix="check_slot_")
    print(f"{len(tasks)} dev tasks x {N_STEPS} steps, interleaved. Server logs: {out}\n")
    res, erase = {}, None
    for name, flags, pin in (("1. Phase 1 flags, no id_slot ", "phase1", False),
                             ("2. Phase 2 flags, no id_slot ", "phase2", False),
                             ("3. Phase 2 flags, with id_slot", "phase2", True)):
        srv = backend.start(os.path.join(out, name[0] + ".log"), PORT, flags)
        try:
            t = time.time()
            res[name[0]] = measure(tasks, pin)
            print(f"{name}: recomputed {res[name[0]][0]:6.0f} tokens per step, "
                  f"own history reused in {100 * res[name[0]][1]:3.0f}% of steps  ({time.time() - t:.0f}s)", flush=True)
            if pin:
                erase = post("/slots/0?action=erase", {})[0]
        finally:
            serverctl.stop_process(srv)
            time.sleep(2)
    print(f"\nslot erase: HTTP {erase}")
    ok = res["3"][1] >= 0.8
    print("RESULT:", "PASS - id_slot works, keep group D" if ok else "FAIL - id_slot does not keep the history")
    if erase != 200:
        print("WARNING: slot erase does not work in this llama.cpp build")


if __name__ == "__main__":
    main()
