#!/usr/bin/env python3
"""Scheduler proxy in front of llama-server: FIFO queue + concurrency limit K.

Every inference request goes through a FIFO gate that admits at most K requests
to the server at once. This is the Phase 1 baseline ("FIFO + fixed concurrency").
Phase 2 can change K at runtime through POST /admin/set_k without restarting
anything.

For every request the proxy writes one CSV row with its timestamps (arrive,
dispatch, done), queueing time, status, token counts and llama.cpp timings.
With --log-bodies it also stores the full request and response as JSONL; that
is how the tau2-bench traces are recorded.

Standard library only. Example:
    python3 proxy/proxy.py --port 9000 --upstream http://127.0.0.1:8080 --k 4 \
        --log-csv results/run/proxy.csv
"""

import argparse
import asyncio
import collections
import csv
import itertools
import json
import os
import signal
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import minihttp  # noqa: E402

SCHEDULED_PATHS = {
    "/v1/chat/completions", "/chat/completions",
    "/v1/completions", "/completions", "/completion",
}

CSV_FIELDS = [
    "req_id", "client_tag", "path", "t_arrive", "t_dispatch", "t_done",
    "queue_s", "service_s", "total_s", "status", "error",
    "k_at_dispatch", "inflight_at_dispatch", "queued_at_arrive",
    "prompt_tokens", "completion_tokens",
    "prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms",
    "finish_reason", "stream", "t_first_byte",
]


class FifoGate:
    """Admits at most k holders at a time, strictly in arrival order."""

    def __init__(self, k):
        self.k = max(1, int(k))
        self.inflight = 0
        self.waiters = collections.deque()

    @property
    def waiting(self):
        return sum(1 for f in self.waiters if not f.done())

    async def acquire(self):
        if self.inflight < self.k and not self.waiters:
            self.inflight += 1
            return
        fut = asyncio.get_running_loop().create_future()
        self.waiters.append(fut)
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.release()  # slot was handed to us right before cancellation
            else:
                try:
                    self.waiters.remove(fut)
                except ValueError:
                    pass
            raise

    def release(self):
        self.inflight -= 1
        self._wake()

    def set_k(self, k):
        self.k = max(1, int(k))
        self._wake()

    def _wake(self):
        while self.waiters and self.inflight < self.k:
            fut = self.waiters.popleft()
            if fut.done():
                continue
            self.inflight += 1
            fut.set_result(True)


class Proxy:
    def __init__(self, args):
        self.args = args
        self.up_host, self.up_port = minihttp.split_url(args.upstream)
        self.gate = FifoGate(args.k)
        self.ids = itertools.count(1)
        self.extra_body = json.loads(args.extra_body) if args.extra_body else {}
        self.completed = 0
        self.errors = 0
        self.t_start = time.time()

        os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)), exist_ok=True)
        new = not os.path.exists(args.log_csv) or os.path.getsize(args.log_csv) == 0
        self.csv_f = open(args.log_csv, "a", newline="", buffering=1)
        self.csv_w = csv.DictWriter(self.csv_f, fieldnames=CSV_FIELDS)
        if new:
            self.csv_w.writeheader()
        self.body_f = None
        if args.log_bodies:
            os.makedirs(os.path.dirname(os.path.abspath(args.log_bodies)), exist_ok=True)
            self.body_f = open(args.log_bodies, "a", buffering=1)

    # ------------------------------------------------------------------ admin
    def stats(self):
        return {
            "k": self.gate.k,
            "inflight": self.gate.inflight,
            "queued": self.gate.waiting,
            "completed": self.completed,
            "errors": self.errors,
            "uptime_s": round(time.time() - self.t_start, 3),
        }

    async def handle_admin(self, req, writer):
        if req.path.startswith("/admin/stats"):
            return await minihttp.send_response(writer, 200, self.stats())
        if req.path.startswith("/admin/set_k") and req.method == "POST":
            try:
                k = int((req.json() or {})["k"])
            except Exception:
                return await minihttp.send_response(writer, 400, {"error": "body must be {\"k\": int}"})
            self.gate.set_k(k)
            return await minihttp.send_response(writer, 200, self.stats())
        return await minihttp.send_response(writer, 404, {"error": "unknown admin path"})

    # ----------------------------------------------------------- passthrough
    async def passthrough(self, req, writer):
        try:
            status, headers, body = await minihttp.request(
                self.up_host, self.up_port, req.method, req.path, req.body,
                headers={"Content-Type": req.headers.get("content-type", "application/json")},
                timeout=30,
            )
            ctype = headers.get("content-type", "application/json")
            await minihttp.send_response(writer, status, body, content_type=ctype)
        except Exception as e:
            await minihttp.send_response(writer, 502, {"error": f"upstream error: {e!r}"})

    # -------------------------------------------------------------- scheduled
    async def scheduled(self, req, writer):
        rid = next(self.ids)
        t_arrive = time.time()
        queued_at_arrive = self.gate.waiting
        tag = req.headers.get("x-client-tag", "")
        row = {f: "" for f in CSV_FIELDS}
        row.update(req_id=rid, client_tag=tag, path=req.path, t_arrive=f"{t_arrive:.6f}",
                   queued_at_arrive=queued_at_arrive)

        body_json = None
        body_bytes = req.body
        try:
            body_json = req.json()
        except Exception:
            body_json = None
        if isinstance(body_json, dict) and self.extra_body:
            for k, v in self.extra_body.items():
                if isinstance(v, dict) and isinstance(body_json.get(k), dict):
                    merged = dict(v)
                    merged.update(body_json[k])
                    body_json[k] = merged
                elif k not in body_json:
                    body_json[k] = v
            body_bytes = json.dumps(body_json).encode("utf-8")
        stream = bool(isinstance(body_json, dict) and body_json.get("stream"))
        row["stream"] = int(stream)

        await self.gate.acquire()
        t_dispatch = time.time()
        row.update(t_dispatch=f"{t_dispatch:.6f}", k_at_dispatch=self.gate.k,
                   inflight_at_dispatch=self.gate.inflight)
        status, resp_bytes, resp_json, err = 0, b"", None, ""
        try:
            if stream:
                status, err = await self._relay_stream(req, body_bytes, writer, row)
            else:
                try:
                    status, headers, resp_bytes = await minihttp.request(
                        self.up_host, self.up_port, "POST", req.path, body_bytes,
                        timeout=self.args.timeout,
                    )
                except asyncio.TimeoutError:
                    status, err = 504, "upstream timeout"
                    resp_bytes = json.dumps({"error": {"message": err, "code": 504}}).encode()
                except Exception as e:
                    status, err = 502, f"upstream error: {e!r}"
                    resp_bytes = json.dumps({"error": {"message": err, "code": 502}}).encode()
        finally:
            self.gate.release()
        t_done = time.time()

        if not stream:
            try:
                resp_json = json.loads(resp_bytes.decode("utf-8")) if resp_bytes else None
            except Exception:
                resp_json = None
            if status != 200 and not err:
                err = _error_message(resp_json, resp_bytes)
            _fill_usage(row, resp_json)
            await minihttp.send_response(writer, status, resp_bytes)

        self.completed += 1
        if status != 200:
            self.errors += 1
        row.update(t_done=f"{t_done:.6f}", queue_s=f"{t_dispatch - t_arrive:.6f}",
                   service_s=f"{t_done - t_dispatch:.6f}", total_s=f"{t_done - t_arrive:.6f}",
                   status=status, error=err[:300])
        self.csv_w.writerow(row)
        if self.body_f is not None:
            self.body_f.write(json.dumps({
                "req_id": rid, "client_tag": tag, "path": req.path,
                "t_arrive": t_arrive, "t_dispatch": t_dispatch, "t_done": t_done,
                "status": status, "request": body_json, "response": resp_json,
            }) + "\n")

    async def _relay_stream(self, req, body_bytes, writer, row):
        """Relay an SSE response chunk by chunk; record time to first byte."""
        try:
            status, headers, up_r, up_w = await minihttp.open_stream(
                self.up_host, self.up_port, "POST", req.path, body_bytes)
        except Exception as e:
            await minihttp.send_response(writer, 502, {"error": f"upstream error: {e!r}"})
            return 502, f"upstream error: {e!r}"
        head = [f"HTTP/1.1 {status} {minihttp.REASONS.get(status, 'OK')}",
                f"Content-Type: {headers.get('content-type', 'text/event-stream')}",
                "Transfer-Encoding: chunked", "Connection: close"]
        writer.write(("\r\n".join(head) + "\r\n\r\n").encode("latin-1"))
        first = True
        last_payload = b""
        try:
            async for chunk in minihttp.iter_body_chunks(up_r, headers):
                if first:
                    row["t_first_byte"] = f"{time.time():.6f}"
                    first = False
                last_payload = (last_payload + chunk)[-8192:]
                writer.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                await writer.drain()
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except Exception as e:
            return status, f"stream relay error: {e!r}"
        finally:
            await minihttp.close_writer(up_w)
        # best effort: the final SSE event carries usage/timings in llama.cpp
        for line in reversed(last_payload.split(b"\n")):
            line = line.strip()
            if line.startswith(b"data:") and b"[DONE]" not in line:
                try:
                    _fill_usage(row, json.loads(line[5:].strip()))
                except Exception:
                    pass
                break
        return status, ""

    # ---------------------------------------------------------------- server
    async def handle(self, reader, writer):
        try:
            req = await minihttp.read_request(reader)
            if req is None:
                return
            if req.path.startswith("/admin/"):
                await self.handle_admin(req, writer)
            elif req.method == "POST" and req.path.split("?")[0] in SCHEDULED_PATHS:
                await self.scheduled(req, writer)
            else:
                await self.passthrough(req, writer)
        except Exception as e:  # never let one bad request kill the proxy
            try:
                await minihttp.send_response(writer, 500, {"error": f"proxy error: {e!r}"})
            except Exception:
                pass
        finally:
            await minihttp.close_writer(writer)


def _error_message(resp_json, resp_bytes):
    if isinstance(resp_json, dict):
        e = resp_json.get("error")
        if isinstance(e, dict):
            return str(e.get("message", e))
        if e:
            return str(e)
    return resp_bytes[:200].decode("utf-8", "replace")


def _fill_usage(row, resp):
    if not isinstance(resp, dict):
        return
    usage = resp.get("usage") or {}
    row["prompt_tokens"] = usage.get("prompt_tokens", row.get("prompt_tokens", ""))
    row["completion_tokens"] = usage.get("completion_tokens", row.get("completion_tokens", ""))
    t = resp.get("timings") or {}
    for k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms"):
        if k in t:
            row[k] = t[k]
    choices = resp.get("choices") or []
    if choices and isinstance(choices[0], dict):
        row["finish_reason"] = choices[0].get("finish_reason", "")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument("--k", type=int, default=4, help="max concurrent requests admitted to the server")
    ap.add_argument("--log-csv", default="logs/proxy.csv")
    ap.add_argument("--log-bodies", default="", help="optional JSONL path for full request/response bodies")
    ap.add_argument("--timeout", type=float, default=900.0, help="upstream timeout per request (s)")
    ap.add_argument("--extra-body", default="",
                    help='JSON merged into every request body, e.g. \'{"chat_template_kwargs":{"enable_thinking":false}}\'')
    args = ap.parse_args()

    proxy = Proxy(args)
    server = await asyncio.start_server(proxy.handle, args.host, args.port, limit=2**24, backlog=1024)
    print(f"[proxy] listening on http://{args.host}:{args.port} -> {args.upstream} (K={args.k})", flush=True)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass
    async with server:
        await stop.wait()
    proxy.csv_f.close()
    if proxy.body_f:
        proxy.body_f.close()
    print(f"[proxy] stopped. {proxy.stats()}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
