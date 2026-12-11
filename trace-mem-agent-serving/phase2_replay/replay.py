#!/usr/bin/env python3
"""Replay every task of a mix exactly once and run until all of them are over.

Phase 1 replayed an endless stream of tasks inside a fixed time window. That
rewards finishing short tasks first, and tasks cut off at the end of the window
drop out of the statistics. Here each policy gets the same finite list of tasks,
and the time to finish the whole list is the main result.

  closed : --agents N agents take tasks from the list as soon as they are free
  open   : tasks arrive as a Poisson process with --rate tasks/minute

Task order and arrival times depend only on --seed, never on the policy.
A step that fails ends its task (no retry), as in Phase 1. Whatever is not
finished after --cap seconds is reported as unfinished.

The request bodies are the ones of Phase 1 (runner/replay.py builds them).
"""

import argparse
import asyncio
import csv
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import minihttp  # noqa: E402
from runner.replay import build_body, load_tasks  # noqa: E402

REQ = ["inst", "task_key", "step", "n_steps", "t_send", "t_recv", "latency_s", "status", "error",
       "prompt_tokens", "completion_tokens"]
TASK = ["inst", "task_key", "length_class", "n_steps", "steps_done", "t_arrive", "t_end", "e2e_s",
        "status", "fail_reason", "tokens_done"]


class Runner:
    def __init__(self, a, tasks, keys, classes):
        self.a, self.tasks, self.classes = a, tasks, classes
        self.order = list(keys)
        random.Random(a.seed).shuffle(self.order)
        self.host, self.port = minihttp.split_url(a.proxy)
        self.bodies = {(k, i): build_body(st, "inline", 1) for k in keys for i, st in enumerate(tasks[k])}
        os.makedirs(a.out, exist_ok=True)
        self.rf = open(os.path.join(a.out, "requests_client.csv"), "w", newline="", buffering=1)
        self.tf = open(os.path.join(a.out, "tasks.csv"), "w", newline="", buffering=1)
        self.rw, self.tw = csv.DictWriter(self.rf, REQ), csv.DictWriter(self.tf, TASK)
        self.rw.writeheader()
        self.tw.writeheader()
        self.counts = {"ok": 0, "failed": 0, "unfinished": 0, "not_started": 0}
        self.started = set()
        self.n_done = 0

    async def post(self, path, body, headers=None, timeout=None):
        return await minihttp.request(self.host, self.port, "POST", path, body, headers=headers, timeout=timeout)

    async def run_task(self, key):
        inst = str(self.order.index(key) + 1)
        self.started.add(key)
        steps = self.tasks[key]
        t0, status, reason, done, tokens = time.time(), "ok", "", 0, 0
        try:
            for i, st in enumerate(steps):
                t_send, err, resp = time.time(), "", {}
                try:
                    code, _, raw = await self.post("/v1/chat/completions", self.bodies[key, i],
                                                   {"X-Client-Tag": f"inst={inst};task={key};step={i}"},
                                                   self.a.request_timeout)
                    try:
                        resp = json.loads(raw.decode("utf-8"))
                    except Exception:
                        resp = {}
                except asyncio.TimeoutError:
                    code, err = -1, "request timeout"
                except (OSError, EOFError) as e:
                    code, err = -2, f"connection error {e!r}"
                if code != 200 and not err:
                    e = resp.get("error") if isinstance(resp, dict) else None
                    err = f"HTTP {code} " + str(e.get("message", "") if isinstance(e, dict) else e or "")[:200]
                u = (resp.get("usage") or {}) if code == 200 and isinstance(resp, dict) else {}
                t_recv = time.time()
                self.rw.writerow({"inst": inst, "task_key": key, "step": i, "n_steps": len(steps),
                                  "t_send": f"{t_send:.6f}", "t_recv": f"{t_recv:.6f}",
                                  "latency_s": f"{t_recv - t_send:.6f}", "status": code, "error": err,
                                  "prompt_tokens": u.get("prompt_tokens", ""),
                                  "completion_tokens": u.get("completion_tokens", "")})
                if code != 200:
                    status, reason = "failed", f"step {i}: {err}"
                    break
                done += 1
                tokens += int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0)
                if i + 1 < len(steps):
                    d = self.a.tool_delay if st.get("ends_with_tool_call") else self.a.user_delay
                    await asyncio.sleep(d)
        except asyncio.CancelledError:
            status, reason = "unfinished", "time cap reached"
            raise
        finally:
            t1 = time.time()
            self.counts[status] += 1
            self.n_done += 1
            self.tw.writerow({"inst": inst, "task_key": key, "length_class": self.classes.get(key, ""),
                              "n_steps": len(steps), "steps_done": done, "t_arrive": f"{t0:.6f}",
                              "t_end": f"{t1:.6f}", "e2e_s": f"{t1 - t0:.3f}", "status": status,
                              "fail_reason": reason, "tokens_done": tokens})
            print(f"[replay] {self.n_done}/{len(self.order)} task {key} {status} "
                  f"({done}/{len(steps)} steps, {t1 - t0:.0f}s) {reason}", flush=True)
        try:
            await self.post("/admin/task_end", json.dumps({"inst": inst}).encode(), timeout=10)
        except Exception as e:
            print(f"[replay] task_end failed: {e!r}", flush=True)

    async def closed(self):
        todo = list(self.order)
        rng = random.Random(self.a.seed + 2000)

        async def agent(delay):
            await asyncio.sleep(delay)
            while todo:
                await self.run_task(todo.pop(0))

        n = min(self.a.agents, len(todo))
        await asyncio.gather(*(agent(rng.uniform(0, self.a.stagger)) for _ in range(n)))

    async def open(self):
        rng = random.Random(self.a.seed + 1000)
        running = []
        for key in self.order:
            await asyncio.sleep(rng.expovariate(self.a.rate / 60.0))
            running.append(asyncio.create_task(self.run_task(key)))
        await asyncio.gather(*running)

    async def run(self):
        t0 = time.time()
        capped = False
        try:
            await asyncio.wait_for(self.closed() if self.a.arrival == "closed" else self.open(), self.a.cap)
        except asyncio.TimeoutError:
            capped = True
            # open-loop tasks are separate asyncio tasks: make sure they are gone
            rest = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in rest:
                t.cancel()
            await asyncio.gather(*rest, return_exceptions=True)
        t1 = time.time()
        for key in self.order:
            if key not in self.started:
                self.counts["not_started"] += 1
                self.tw.writerow({"inst": self.order.index(key) + 1, "task_key": key,
                                  "length_class": self.classes.get(key, ""), "n_steps": len(self.tasks[key]),
                                  "steps_done": 0, "status": "not_started", "fail_reason": "time cap reached",
                                  "tokens_done": 0})
        meta = {"args": vars(self.a), "t0": t0, "t_end": t1, "makespan_s": t1 - t0, "capped": capped,
                "planned": len(self.order), "counts": self.counts, "order": self.order}
        with open(os.path.join(self.a.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        self.rf.close()
        self.tf.close()
        return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--mix", default="dev_mixed")
    ap.add_argument("--proxy", default="http://127.0.0.1:9000")
    ap.add_argument("--arrival", choices=["closed", "open"], default="closed")
    ap.add_argument("--agents", type=int, default=12)
    ap.add_argument("--rate", type=float, default=2.0, help="open loop: tasks per minute")
    ap.add_argument("--cap", type=float, default=2700, help="stop after this many seconds")
    ap.add_argument("--stagger", type=float, default=5.0)
    ap.add_argument("--tool-delay", type=float, default=0.5)
    ap.add_argument("--user-delay", type=float, default=3.5)
    ap.add_argument("--request-timeout", type=float, default=3600,
                    help="longer than --cap on purpose: waiting in the queue must not count as a failure")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tasks", type=int, default=0, help="only the first N tasks of the mix (testing)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tasks = load_tasks(a.data)
    with open(os.path.join(a.data, "mixes", f"{a.mix}.json")) as f:
        keys = [k for k in json.load(f)["task_keys"] if k in tasks]
    if a.max_tasks:
        keys = keys[:a.max_tasks]
    if not keys:
        sys.exit(f"mix {a.mix} has no tasks in {a.data}/traces.jsonl")
    with open(os.path.join(a.data, "tasks.csv"), newline="") as f:
        classes = {r["task_key"]: r["length_class"] for r in csv.DictReader(f)}
    m = asyncio.run(Runner(a, {k: tasks[k] for k in keys}, keys, classes).run())
    print(f"[replay] DONE {a.mix} seed={a.seed}: {m['makespan_s']:.0f}s {json.dumps(m['counts'])}", flush=True)


if __name__ == "__main__":
    main()
