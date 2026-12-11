#!/usr/bin/env python3
"""Phase 2 scheduler proxy in front of llama-server.

All four experiment groups run through this one proxy, so they share the same
code path and logging; only --policy / --k differ:

    A, B   --policy fifo   --k K     strict FIFO, the Phase 1 rule
    C      --policy budget --k 4     FIFO + token budget
    D      --policy slot   --k 4     token budget + one pinned slot per task

The task a request belongs to comes from the header  X-Client-Tag: inst=..;task=..;step=..
(as in Phase 1). The client posts {"inst": ".."} to /admin/task_end when a task is over.
Standard library only.
"""

import argparse
import asyncio
import csv
import json
import os
import signal
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import minihttp  # noqa: E402
from phase2_replay.scheduler import Job, PromptEstimator, Scheduler  # noqa: E402

SCHEDULED_PATHS = {"/v1/chat/completions", "/chat/completions"}

FIELDS = ["req_id", "inst", "task", "step", "t_arrive", "t_dispatch", "t_done", "queue_s", "service_s",
          "status", "error", "slot", "est_prompt", "reserved_w", "reserved_total", "inflight",
          "wait_reasons", "erased", "erase_ms", "decide_us",
          "prompt_tokens", "completion_tokens", "prompt_n", "cache_n", "prompt_ms",
          "predicted_n", "predicted_ms", "finish_reason", "over_reserved"]


def parse_tag(tag):
    out = {}
    for part in (tag or "").split(";"):
        k, _, v = part.partition("=")
        if v:
            out[k.strip()] = v.strip()
    return out


class Proxy:
    def __init__(self, a):
        self.a = a
        self.up = minihttp.split_url(a.upstream)
        self.s = Scheduler(a.policy, a.k, a.pool, a.margin, a.slots, growth=2 * a.reserve)
        self.est = PromptEstimator()
        self.grants = {}                # job.id -> Future
        self.n = 0
        self.completed = self.errors = 0
        self.erase_ok = self.erase_fail = 0
        os.makedirs(os.path.dirname(os.path.abspath(a.log_csv)), exist_ok=True)
        self.f = open(a.log_csv, "w", newline="", buffering=1)
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS)
        self.w.writeheader()

    # ------------------------------------------------------------ dispatch
    def pump(self):
        for job, erase in self.s.poll():
            fut = self.grants.pop(job.id, None)
            if fut is None or fut.done():
                self.s.release(job, 0)  # the client went away in the meantime
                continue
            fut.set_result(erase)

    async def erase(self, slots):
        """Drop the cached context of idle slots. Needs llama-server --slot-save-path."""
        for s in slots:
            try:
                st, _, _ = await minihttp.request(*self.up, "POST", f"/slots/{s}?action=erase", b"{}", timeout=10)
            except Exception:
                st = 0
            if st == 200:
                self.erase_ok += 1
            else:
                self.erase_fail += 1

    async def scheduled(self, req, reader, writer):
        self.n += 1
        rid = self.n
        t_arrive = time.time()
        tag = parse_tag(req.headers.get("x-client-tag"))
        inst = tag.get("inst") or f"anon{rid}"
        row = dict.fromkeys(FIELDS, "")
        row.update(req_id=rid, inst=inst, task=tag.get("task", ""), step=tag.get("step", ""),
                   t_arrive=f"{t_arrive:.6f}")
        try:
            body = req.json()
            assert isinstance(body, dict)
        except Exception:
            return await minihttp.send_response(writer, 400, {"error": {"message": "invalid JSON body"}})
        if body.get("stream"):
            return await minihttp.send_response(writer, 400, {"error": {"message": "streaming is not supported"}})

        c0 = time.perf_counter()
        size = self.est.measure(body)
        est = self.est.estimate(inst, size)
        job = Job(inst, est, self.a.reserve)
        fut = asyncio.get_running_loop().create_future()
        self.grants[job.id] = fut
        self.s.submit(job)
        self.pump()
        row["decide_us"] = f"{(time.perf_counter() - c0) * 1e6:.0f}"

        # wait for our turn; leave the queue if the client hangs up
        gone = asyncio.create_task(reader.read(1))
        try:
            await asyncio.wait({fut, gone}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not fut.done():
                self.grants.pop(job.id, None)
                self.s.cancel(job)
                self.s.release(job, 0)
                fut.cancel()
                self.pump()
            gone.cancel()
        if fut.cancelled():
            row.update(status=499, error="client left the queue", t_done=f"{time.time():.6f}",
                       wait_reasons="+".join(sorted(job.reasons)), est_prompt=est, reserved_w=job.w)
            self.w.writerow(row)
            return

        erase = fut.result()
        row.update(reserved_total=self.s.reserved, inflight=len(self.s.active))
        status, rb, err, ctx = 0, b"", "", 0
        t_dispatch = time.time()
        try:
            if erase:
                await self.erase(erase)
                row["erase_ms"] = f"{(time.time() - t_dispatch) * 1000:.1f}"
            if job.slot is not None:
                body["id_slot"] = job.slot
                payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            else:
                payload = req.body
            try:
                status, _, rb = await minihttp.request(*self.up, "POST", req.path, payload, timeout=self.a.timeout)
            except asyncio.TimeoutError:
                status, err = 504, "upstream timeout"
            except Exception as e:
                status, err = 502, f"upstream error: {e!r}"
            if err:
                rb = json.dumps({"error": {"message": err, "code": status}}).encode()
            try:
                resp = json.loads(rb.decode("utf-8")) if rb else {}
            except Exception:
                resp = {}
            if not isinstance(resp, dict):
                resp = {}
            if status == 200:
                u, tm = resp.get("usage") or {}, resp.get("timings") or {}
                p, c = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
                ctx = p + c
                self.est.learn(inst, size, p)
                row.update(prompt_tokens=p, completion_tokens=c, over_reserved=max(0, ctx - job.w))
                row.update({k: tm[k] for k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms")
                            if k in tm})
                ch = resp.get("choices") or [{}]
                row["finish_reason"] = ch[0].get("finish_reason", "")
            elif not err:
                e = resp.get("error")
                err = str(e.get("message", e) if isinstance(e, dict) else e or rb[:200])
        finally:
            t_done = time.time()
            self.s.release(job, ctx)
            self.pump()
        await minihttp.send_response(writer, status, rb)

        self.completed += 1
        self.errors += status != 200
        row.update(t_dispatch=f"{t_dispatch:.6f}", t_done=f"{t_done:.6f}", queue_s=f"{t_dispatch - t_arrive:.6f}",
                   service_s=f"{t_done - t_dispatch:.6f}", status=status, error=err[:300],
                   slot="" if job.slot is None else job.slot, est_prompt=est, reserved_w=job.w,
                   wait_reasons="+".join(sorted(job.reasons)), erased=len(erase))
        self.w.writerow(row)

    # --------------------------------------------------------------- admin
    def stats(self):
        d = self.s.stats()
        d.update(completed=self.completed, errors=self.errors, erase_ok=self.erase_ok, erase_fail=self.erase_fail,
                 poll_us_mean=round(1e6 * self.s.decide_s / max(1, self.s.polls), 1))
        return d

    async def admin(self, req, writer):
        if req.path.startswith("/admin/task_end") and req.method == "POST":
            inst = str((req.json() or {}).get("inst", ""))
            self.s.task_end(inst)
            self.est.forget(inst)
            self.pump()
            return await minihttp.send_response(writer, 200, {"ok": True})
        if req.path.startswith("/admin/stats"):
            return await minihttp.send_response(writer, 200, self.stats())
        await minihttp.send_response(writer, 404, {"error": "unknown admin path"})

    async def passthrough(self, req, writer):
        try:
            st, h, b = await minihttp.request(*self.up, req.method, req.path, req.body, timeout=30)
            await minihttp.send_response(writer, st, b, content_type=h.get("content-type", "application/json"))
        except Exception as e:
            await minihttp.send_response(writer, 502, {"error": f"upstream error: {e!r}"})

    async def handle(self, reader, writer):
        try:
            req = await minihttp.read_request(reader)
            if req is None:
                return
            path = req.path.split("?")[0]
            if path.startswith("/admin/"):
                await self.admin(req, writer)
            elif req.method == "POST" and path in SCHEDULED_PATHS:
                await self.scheduled(req, reader, writer)
            else:
                await self.passthrough(req, writer)
        except Exception as e:  # one bad request must not kill the proxy
            print(f"[proxy] request failed: {e!r}", flush=True)
            try:
                await minihttp.send_response(writer, 500, {"error": {"message": f"proxy error: {e!r}"}})
            except Exception:
                pass
        finally:
            await minihttp.close_writer(writer)


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument("--policy", choices=["fifo", "budget", "slot"], default="fifo")
    ap.add_argument("--k", type=int, default=2, help="max requests in flight")
    ap.add_argument("--pool", type=int, default=32768, help="KV pool size in tokens (llama-server -c)")
    ap.add_argument("--margin", type=float, default=0.05, help="share of the pool kept free")
    ap.add_argument("--reserve", type=int, default=512, help="tokens reserved for the output of each request")
    ap.add_argument("--slots", type=int, default=16, help="llama-server -np")
    ap.add_argument("--timeout", type=float, default=900.0, help="upstream timeout per request (s)")
    ap.add_argument("--log-csv", default="proxy.csv")
    a = ap.parse_args()
    p = Proxy(a)
    server = await asyncio.start_server(p.handle, a.host, a.port, limit=2**24, backlog=1024)
    print(f"[proxy] {a.policy} k={a.k} budget={p.s.budget} on http://{a.host}:{a.port} -> {a.upstream}", flush=True)
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    await stop.wait()
    server.close()
    print(f"[proxy] stopped {json.dumps(p.stats())}", flush=True)
    p.f.close()


if __name__ == "__main__":
    asyncio.run(main())
