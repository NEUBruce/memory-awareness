#!/usr/bin/env python3
"""Fake llama-server with a KV model, for testing the Phase 2 code without a GPU.

Unlike mock/mock_llama_server.py it models what Phase 2 depends on: id_slot,
per-slot prompt reuse, idle contexts that occupy the shared pool, slot erase,
and the collapse when active requests outgrow the pool (every active request
gets HTTP 500). Timing constants are fitted to the Phase 1 logs, but the numbers
it produces are NOT measurements. MOCK_TIME_SCALE=0.02 runs 50x faster.
"""

import argparse
import asyncio
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import minihttp  # noqa: E402

CHARS = 4.0          # characters per token
PREFILL = 0.33e-3    # s per prompt token
STEP = {1: .0153, 2: .0179, 3: .0215, 4: .025}   # s per decode step at n active slots


class Mock:
    def __init__(self, a):
        self.a = a
        self.scale = float(os.environ.get("MOCK_TIME_SCALE", "1"))
        self.text = [""] * a.np          # what each slot holds
        self.tok = [0] * a.np
        self.busy = [None] * a.np        # running request: dict
        self.wait = []
        self.collapses = 0

    @staticmethod
    def lcp(x, y):
        n = min(len(x), len(y))
        if x[:n] == y[:n]:
            return n
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if x[:mid] == y[:mid] else (lo, mid - 1)
        return lo

    def place(self):
        for r in list(self.wait):
            if r["id"] >= 0:
                s = r["id"] % self.a.np
                if self.busy[s]:
                    continue
            else:
                idle = [i for i in range(self.a.np) if not self.busy[i]]
                if not idle:
                    return
                s = max(idle, key=lambda i: (self.lcp(self.text[i], r["text"]), -i))
            self.wait.remove(r)
            hit = int(self.lcp(self.text[s], r["text"]) / CHARS) if r["cache"] else 0
            r.update(slot=s, cache_n=min(hit, r["p"] - 1), out=0, started=False)
            r["pf"] = r["p"] - r["cache_n"]
            self.busy[s], self.text[s] = r, r["text"]
            # like llama.cpp, the slot keeps its OLD tokens until its own prompt
            # processing starts, and they cannot be purged because the slot is busy

    async def loop(self):
        while True:
            self.place()
            act = [r for r in self.busy if r]
            if not act:
                await asyncio.sleep(0.002)
                continue
            room, used = 2048, 0
            for r in act:
                if r["pf"] > 0 and room > 0:
                    if not r["started"]:
                        r["started"], self.tok[r["slot"]] = True, r["cache_n"]
                    x = min(room, r["pf"])
                    r["pf"] -= x
                    room -= x
                    used += x
                    self.tok[r["slot"]] += x
                    r["fresh"] = True
                else:
                    r["fresh"] = False
            dec = [r for r in act if r["pf"] <= 0 and not r["fresh"]]
            for r in dec:
                r["out"] += 1
                self.tok[r["slot"]] += 1
            # pool full: purge idle slots (lowest id first), then give up on everybody
            while sum(self.tok) > self.a.ctx:
                idle = [i for i in range(self.a.np) if not self.busy[i] and self.tok[i]]
                if not idle:
                    self.collapses += 1
                    for r in act:
                        s = r["slot"]
                        self.busy[s], self.text[s], self.tok[s] = None, "", 0
                        r["fut"].set_result((500, {"error": {"code": 500,
                                                             "message": "Context size has been exceeded."}}))
                    dec = act = []
                    break
                self.text[idle[0]], self.tok[idle[0]] = "", 0
            n = len(dec)
            dt = used * PREFILL + (STEP.get(n, .025 + .0035 * (n - 4)) if n else 0)
            await asyncio.sleep(dt * self.scale)
            for r in dec:
                if r["out"] >= r["n"]:
                    self.busy[r["slot"]] = None
                    r["fut"].set_result((200, {
                        "choices": [{"index": 0, "finish_reason": "length",
                                     "message": {"role": "assistant", "content": "mock"}}],
                        "usage": {"prompt_tokens": r["p"], "completion_tokens": r["out"]},
                        "timings": {"prompt_n": r["p"] - r["cache_n"], "cache_n": r["cache_n"], "prompt_ms": 0,
                                    "predicted_n": r["out"], "predicted_ms": 0}}))

    async def handle(self, rd, wr):
        try:
            req = await minihttp.read_request(rd)
            if req is None:
                return
            path, _, q = req.path.partition("?")
            if path == "/health":
                return await minihttp.send_response(wr, 200, {"status": "ok"})
            if path == "/metrics":
                return await minihttp.send_response(wr, 200, f"llamacpp:requests_processing "
                                                             f"{sum(map(bool, self.busy))}\n", "text/plain")
            if path == "/slots":
                return await minihttp.send_response(wr, 200, [
                    {"id": i, "is_processing": bool(self.busy[i]), "n_past": self.tok[i]} for i in range(self.a.np)])
            if path.startswith("/slots/") and "action=erase" in q:
                if not self.a.slot_save_path:
                    return await minihttp.send_response(wr, 501, {"error": {"message": "needs --slot-save-path"}})
                s = int(path.split("/")[2])
                if not self.busy[s]:
                    self.text[s], self.tok[s] = "", 0
                return await minihttp.send_response(wr, 200, {"id_slot": s})
            b = req.json()
            text = "\x00".join(m["role"] + m["content"] for m in b["messages"])
            r = dict(id=int(b.get("id_slot", -1)), text=text, p=int(len(text) / CHARS),
                     n=max(1, int(b.get("max_tokens") or 16)), cache=b.get("cache_prompt", True),
                     fut=asyncio.get_running_loop().create_future())
            self.wait.append(r)
            st, body = await r["fut"]
            await minihttp.send_response(wr, st, body)
        finally:
            await minihttp.close_writer(wr)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", dest="ctx", type=int, default=32768)
    ap.add_argument("-np", dest="np", type=int, default=16)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--slot-save-path", default="")
    a, _ = ap.parse_known_args()
    m = Mock(a)
    srv = await asyncio.start_server(m.handle, a.host, a.port, limit=2**24, backlog=1024)
    print("mock listening", flush=True)
    async with srv:
        await m.loop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
