#!/usr/bin/env python3
"""Replay recorded agent tasks against the proxy (the "agent runner").

Each task is a list of recorded agent steps. A replayed task sends step 0,
waits for the answer, sleeps a controlled delay (tool delay if that step ended
in a tool call, user delay otherwise), sends step 1, and so on. Content is
fixed by the trace; only timing is live. That keeps the server stateless (it
gets the full context every step, as in the real agent) and makes every
experiment see exactly the same workload.

Arrival modes
  closed : --agents N agents; each starts a new task as soon as its last one ends
  open   : tasks arrive as a Poisson process with --rate tasks/minute

A step that fails (HTTP error, e.g. context too large) or times out ends its
task; the tokens the task already consumed are counted as wasted work.

Output (in --out): requests_client.csv, tasks.csv, meta.json

    python3 runner/replay.py --data data --mix dev_mixed --agents 8 --duration 300 --out results/test
"""

import argparse
import asyncio
import csv
import itertools
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import minihttp  # noqa: E402

REQ_FIELDS = ["inst", "task_key", "agent", "step", "n_steps", "t_send", "t_recv", "latency_s",
              "status", "error", "prompt_tokens", "completion_tokens",
              "trace_prompt_tokens", "trace_completion_tokens", "ends_with_tool_call"]
TASK_FIELDS = ["inst", "task_key", "agent", "n_steps", "steps_done", "t_start", "t_end",
               "duration_s", "status", "fail_reason", "tokens_done", "wasted_tokens"]

TOOLS_HEADER = ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")


def flatten_messages(messages, tools):
    """Render tool schemas, tool calls and tool results as plain text (Qwen-style tags).

    The prompt the server sees is nearly identical to the native tool format, but
    the request has no `tools` field, so the server never tries to parse the
    (fixed-length, meaningless) replay output as a tool call.
    """
    out = []
    tool_block = ""
    if tools:
        tool_block = TOOLS_HEADER + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools) + "\n</tools>"
    have_system = False
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if not isinstance(content, str):
            content = "" if content is None else json.dumps(content, ensure_ascii=False)
        if role == "system":
            out.append({"role": "system", "content": content + tool_block})
            have_system = True
        elif role == "assistant":
            text = content
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or tc
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                call = json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False)
                text += ("\n" if text else "") + "<tool_call>\n" + call + "\n</tool_call>"
            out.append({"role": "assistant", "content": text})
        elif role == "tool":
            piece = "<tool_response>\n" + content + "\n</tool_response>"
            if out and out[-1].get("_tool"):
                out[-1]["content"] += "\n" + piece
            else:
                out.append({"role": "user", "content": piece, "_tool": True})
        else:
            out.append({"role": role or "user", "content": content})
    if tools and not have_system:
        out.insert(0, {"role": "system", "content": tool_block.strip()})
    for m in out:
        m.pop("_tool", None)
    return out


def build_body(step, tools_mode, cache_prompt):
    n_out = max(1, int(step.get("completion_tokens") or 1))
    if tools_mode == "native":
        msgs = []
        for m in step["messages"]:
            m = {k: v for k, v in m.items() if v is not None}
            msgs.append(m)
        body = {"messages": msgs, "max_tokens": n_out, "temperature": 0}
        if step.get("tools"):
            body["tools"] = step["tools"]
    else:
        body = {"messages": flatten_messages(step["messages"], step.get("tools")),
                "max_tokens": n_out, "temperature": 0, "ignore_eos": True}
    body["cache_prompt"] = bool(cache_prompt)
    body["chat_template_kwargs"] = {"enable_thinking": False}
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def load_tasks(data_dir):
    tasks = {}
    with open(os.path.join(data_dir, "traces.jsonl")) as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                tasks.setdefault(s["task_key"], []).append(s)
    for k in tasks:
        tasks[k].sort(key=lambda s: s["step"])
    return tasks


class Replayer:
    def __init__(self, args, tasks, mix_keys):
        self.a = args
        self.tasks = tasks
        self.mix_keys = mix_keys
        self.rng = random.Random(args.seed)
        self.host, self.port = minihttp.split_url(args.proxy)
        self.inst_ids = itertools.count(1)
        self._order = []
        os.makedirs(args.out, exist_ok=True)
        self.req_f = open(os.path.join(args.out, "requests_client.csv"), "w", newline="", buffering=1)
        self.task_f = open(os.path.join(args.out, "tasks.csv"), "w", newline="", buffering=1)
        self.req_w = csv.DictWriter(self.req_f, fieldnames=REQ_FIELDS)
        self.task_w = csv.DictWriter(self.task_f, fieldnames=TASK_FIELDS)
        self.req_w.writeheader()
        self.task_w.writeheader()
        self.counts = {"ok": 0, "failed": 0, "timeout": 0, "cancelled": 0, "dropped": 0}
        self.open_tasks = 0
        self.body_cache = {}

    def next_task_key(self):
        if not self._order:
            self._order = list(self.mix_keys)
            self.rng.shuffle(self._order)
        return self._order.pop()

    def body_for(self, key, i):
        ck = (key, i)
        if ck not in self.body_cache:
            self.body_cache[ck] = build_body(self.tasks[key][i], self.a.tools_mode, self.a.cache_prompt)
        return self.body_cache[ck]

    async def run_task(self, key, agent):
        inst = next(self.inst_ids)
        steps = self.tasks[key]
        t_start = time.time()
        status, reason, done, tokens = "ok", "", 0, 0
        self.open_tasks += 1
        try:
            for i, st in enumerate(steps):
                t_send = time.time()
                row = {"inst": inst, "task_key": key, "agent": agent, "step": i, "n_steps": len(steps),
                       "t_send": f"{t_send:.6f}", "trace_prompt_tokens": st.get("prompt_tokens"),
                       "trace_completion_tokens": st.get("completion_tokens"),
                       "ends_with_tool_call": int(bool(st.get("ends_with_tool_call")))}
                try:
                    code, _h, resp = await minihttp.request(
                        self.host, self.port, "POST", "/v1/chat/completions", self.body_for(key, i),
                        headers={"X-Client-Tag": f"inst={inst};task={key};step={i}"},
                        timeout=self.a.request_timeout)
                except asyncio.TimeoutError:
                    code, resp = -1, b""
                    status, reason = "timeout", f"step {i}: request timeout"
                except (ConnectionError, OSError) as e:
                    code, resp = -2, b""
                    status, reason = "failed", f"step {i}: connection error {e!r}"
                t_recv = time.time()
                row.update(t_recv=f"{t_recv:.6f}", latency_s=f"{t_recv - t_send:.6f}", status=code)
                parsed = None
                try:
                    parsed = json.loads(resp.decode("utf-8")) if resp else None
                except Exception:
                    parsed = None
                if code == 200 and isinstance(parsed, dict):
                    u = parsed.get("usage") or {}
                    row["prompt_tokens"] = u.get("prompt_tokens")
                    row["completion_tokens"] = u.get("completion_tokens")
                    tokens += int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0)
                    done += 1
                    self.req_w.writerow(row)
                else:
                    if code > 0:
                        msg = ""
                        if isinstance(parsed, dict):
                            err = parsed.get("error")
                            msg = err.get("message", "") if isinstance(err, dict) else str(err or "")
                        status, reason = "failed", f"step {i}: HTTP {code} {msg[:200]}"
                    row["error"] = reason
                    self.req_w.writerow(row)
                    break
                if i + 1 < len(steps):
                    await asyncio.sleep(self.a.tool_delay if st.get("ends_with_tool_call") else self.a.user_delay)
        except asyncio.CancelledError:
            status, reason = "cancelled", "stopped at end of run"
            raise
        finally:
            self.open_tasks -= 1
            t_end = time.time()
            self.counts[status] = self.counts.get(status, 0) + 1
            self.task_w.writerow({"inst": inst, "task_key": key, "agent": agent, "n_steps": len(steps),
                                  "steps_done": done, "t_start": f"{t_start:.6f}", "t_end": f"{t_end:.6f}",
                                  "duration_s": f"{t_end - t_start:.3f}", "status": status,
                                  "fail_reason": reason, "tokens_done": tokens,
                                  "wasted_tokens": tokens if status in ("failed", "timeout") else 0})

    async def closed_loop(self, t_stop):
        async def agent(aid):
            # stagger agent start so they do not all hit step 0 at the same instant
            await asyncio.sleep(self.rng.uniform(0, self.a.stagger))
            while time.time() < t_stop:
                await self.run_task(self.next_task_key(), aid)
        return [asyncio.create_task(agent(i)) for i in range(self.a.agents)]

    async def open_loop(self, t_stop):
        spawned = []
        rate_per_s = self.a.rate / 60.0

        async def arrivals():
            while True:
                await asyncio.sleep(self.rng.expovariate(rate_per_s))
                if time.time() >= t_stop:
                    return
                if self.open_tasks >= self.a.max_open:
                    self.counts["dropped"] += 1
                    continue
                spawned.append(asyncio.create_task(self.run_task(self.next_task_key(), -1)))

        gen = asyncio.create_task(arrivals())
        return [gen], spawned

    async def run(self):
        t0 = time.time()
        t_stop = t0 + self.a.duration
        spawned = []
        if self.a.arrival == "closed":
            workers = await self.closed_loop(t_stop)
        else:
            workers, spawned = await self.open_loop(t_stop)
        await asyncio.sleep(self.a.duration)
        # stop starting new work; let in-flight tasks finish up to --drain seconds
        pending = [w for w in workers + spawned if not w.done()]
        if pending:
            done, pending = await asyncio.wait(pending, timeout=self.a.drain)
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        # tasks spawned during the drain window (open loop)
        rest = [s for s in spawned if not s.done()]
        for s in rest:
            s.cancel()
        if rest:
            await asyncio.gather(*rest, return_exceptions=True)
        t_end = time.time()
        meta = {"args": vars(self.a), "t0": t0, "t_stop": t_stop, "t_end": t_end,
                "counts": self.counts, "mix_size": len(self.mix_keys)}
        with open(os.path.join(self.a.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        self.req_f.close()
        self.task_f.close()
        return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--mix", default="dev_mixed", help="name of data/mixes/<mix>.json")
    ap.add_argument("--proxy", default="http://127.0.0.1:9000")
    ap.add_argument("--arrival", choices=["closed", "open"], default="closed")
    ap.add_argument("--agents", type=int, default=8, help="closed loop: number of concurrent agents")
    ap.add_argument("--rate", type=float, default=4.0, help="open loop: task arrivals per minute")
    ap.add_argument("--max-open", type=int, default=64, help="open loop: drop arrivals beyond this many open tasks")
    ap.add_argument("--duration", type=float, default=300, help="seconds during which new tasks start")
    ap.add_argument("--drain", type=float, default=120, help="seconds to let running tasks finish")
    ap.add_argument("--stagger", type=float, default=5.0, help="closed loop: random start offset per agent (s)")
    ap.add_argument("--tool-delay", type=float, default=0.5, help="sleep after a step that called a tool (s)")
    ap.add_argument("--user-delay", type=float, default=2.0, help="sleep after a step that replied to the user (s)")
    ap.add_argument("--request-timeout", type=float, default=600)
    ap.add_argument("--tools-mode", choices=["inline", "native"], default="inline")
    ap.add_argument("--cache-prompt", type=int, default=1, help="1 = let llama.cpp reuse a slot's prompt cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/replay_test")
    args = ap.parse_args()

    tasks = load_tasks(args.data)
    mix = json.load(open(os.path.join(args.data, "mixes", f"{args.mix}.json")))
    keys = [k for k in mix["task_keys"] if k in tasks]
    if not keys:
        sys.exit(f"mix {args.mix} has no tasks present in traces.jsonl")
    print(f"[replay] mix={args.mix} ({len(keys)} tasks) arrival={args.arrival} "
          f"{'agents=' + str(args.agents) if args.arrival == 'closed' else 'rate=' + str(args.rate) + '/min'} "
          f"duration={args.duration}s", flush=True)
    meta = asyncio.run(Replayer(args, tasks, keys).run())
    c = meta["counts"]
    print(f"[replay] done in {meta['t_end'] - meta['t0']:.0f}s: ok={c['ok']} failed={c['failed']} "
          f"timeout={c['timeout']} cancelled={c['cancelled']} dropped={c['dropped']}", flush=True)


if __name__ == "__main__":
    main()
