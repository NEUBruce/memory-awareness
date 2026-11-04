#!/usr/bin/env python3
"""A fake llama-server for testing the pipeline without a GPU.

It accepts the same command-line flags we pass to the real llama-server
(-c, -np, --kv-unified/--no-kv-unified, --host, --port; others are ignored),
prints llama.cpp-style buffer-size lines at startup, and serves
/v1/chat/completions, /health, /slots and /metrics with a crude timing and
KV-capacity model:

* per-sequence context = c (unified) or c / np (static split);
  a prompt longer than that gets HTTP 400, like llama.cpp;
* in unified mode a request waits until enough KV cells are free;
* latency = prompt / prefill_tps + output / (decode_tps / slowdown(active)).

The numbers are NOT meant to match a real GPU. Use it only to check that the
scripts run end to end. MOCK_TIME_SCALE=0.05 makes everything 20x faster.
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import minihttp  # noqa: E402

KV_BYTES_PER_TOKEN = 147456  # Qwen3-8B fp16: 2 * 36 layers * 8 kv heads * 128 dim * 2 bytes


def est_tokens(body):
    n = 0
    for m in body.get("messages") or []:
        c = m.get("content") or ""
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        n += len(c) // 4 + 6
        if m.get("tool_calls"):
            n += len(json.dumps(m["tool_calls"])) // 4
    if body.get("tools"):
        n += len(json.dumps(body["tools"])) // 4
    if isinstance(body.get("prompt"), str):
        n += len(body["prompt"]) // 4
    return max(n, 1)


class Mock:
    def __init__(self, a):
        self.a = a
        self.n_ctx = a.ctx
        self.np = a.np
        self.unified = a.kv_unified
        self.per_seq = a.ctx if self.unified else a.ctx // a.np
        self.slot_sem = asyncio.Semaphore(a.np)
        self.kv_used = 0
        self.kv_cond = asyncio.Condition()
        self.active = 0
        self.busy = [False] * a.np
        self.slot_tokens = [0] * a.np
        self.n_done = 0
        self.scale = float(os.environ.get("MOCK_TIME_SCALE", a.time_scale))

    def _alloc_slot(self):
        for i, b in enumerate(self.busy):
            if not b:
                self.busy[i] = True
                return i
        return 0

    async def chat(self, req, writer):
        body = req.json() or {}
        n_prompt = est_tokens(body)
        max_tokens = int(body.get("max_tokens") or body.get("n_predict") or 0)
        seed = int(hashlib.md5(json.dumps(body.get("messages", "")).encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        if body.get("ignore_eos") and max_tokens > 0:
            n_gen = max_tokens
        else:
            n_gen = rng.randint(20, 150)
            if max_tokens > 0:
                n_gen = min(n_gen, max_tokens)

        if n_prompt >= self.per_seq:
            return await minihttp.send_response(writer, 400, {"error": {
                "code": 400, "type": "exceed_context_size_error",
                "message": f"the request exceeds the available context size ({n_prompt} >= {self.per_seq} tokens)",
                "n_prompt_tokens": n_prompt, "n_ctx": self.per_seq}})
        finish = "stop"
        if n_prompt + n_gen > self.per_seq:
            n_gen = self.per_seq - n_prompt
            finish = "length"
        need = n_prompt + n_gen

        async with self.slot_sem:
            if self.unified:
                async with self.kv_cond:
                    await self.kv_cond.wait_for(lambda: self.kv_used + need <= self.n_ctx)
                    self.kv_used += need
            slot = self._alloc_slot()
            self.slot_tokens[slot] = need
            self.active += 1
            try:
                slowdown = 1.0 + self.a.decode_slowdown * (self.active - 1)
                prompt_s = n_prompt / self.a.prefill_tps
                decode_s = n_gen / (self.a.decode_tps / slowdown)
                await asyncio.sleep((prompt_s + decode_s) * self.scale)
            finally:
                self.active -= 1
                self.busy[slot] = False
                self.slot_tokens[slot] = 0
                if self.unified:
                    async with self.kv_cond:
                        self.kv_used -= need
                        self.kv_cond.notify_all()
        self.n_done += 1

        message = {"role": "assistant", "content": None}
        if body.get("tools") and rng.random() < 0.5:
            name = body["tools"][0].get("function", {}).get("name", "tool")
            message["tool_calls"] = [{"id": f"call_{seed % 10**8}", "type": "function",
                                      "function": {"name": name, "arguments": "{}"}}]
            finish = "tool_calls" if finish == "stop" else finish
        else:
            message["content"] = "mock reply " + "lorem " * min(n_gen, 40)
        resp = {
            "id": f"chatcmpl-mock-{self.n_done}", "object": "chat.completion",
            "created": int(time.time()), "model": "mock",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_gen,
                      "total_tokens": n_prompt + n_gen},
            "timings": {"prompt_n": n_prompt, "cache_n": 0,
                        "prompt_ms": 1000 * n_prompt / self.a.prefill_tps,
                        "predicted_n": n_gen,
                        "predicted_ms": 1000 * n_gen / self.a.decode_tps},
        }
        await minihttp.send_response(writer, 200, resp)

    async def handle(self, reader, writer):
        try:
            req = await minihttp.read_request(reader)
            if req is None:
                return
            p = req.path.split("?")[0]
            if p == "/health":
                await minihttp.send_response(writer, 200, {"status": "ok"})
            elif p == "/slots":
                await minihttp.send_response(writer, 200, [
                    {"id": i, "n_ctx": self.per_seq, "is_processing": self.busy[i],
                     "n_past": self.slot_tokens[i]} for i in range(self.np)])
            elif p == "/metrics":
                ratio = self.kv_used / self.n_ctx if self.unified else sum(self.slot_tokens) / self.n_ctx
                txt = (f"llamacpp:requests_processing {self.active}\n"
                       f"llamacpp:kv_cache_usage_ratio {ratio:.4f}\n"
                       f"llamacpp:kv_cache_tokens {self.kv_used if self.unified else sum(self.slot_tokens)}\n")
                await minihttp.send_response(writer, 200, txt, content_type="text/plain")
            elif p in ("/v1/models", "/models"):
                await minihttp.send_response(writer, 200, {"object": "list", "data": [{"id": "mock"}]})
            elif req.method == "POST" and p in ("/v1/chat/completions", "/chat/completions"):
                await self.chat(req, writer)
            else:
                await minihttp.send_response(writer, 404, {"error": "not found"})
        finally:
            await minihttp.close_writer(writer)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--ctx-size", dest="ctx", type=int, default=32768)
    ap.add_argument("-np", "--parallel", dest="np", type=int, default=4)
    ap.add_argument("-kvu", "--kv-unified", dest="kv_unified", action="store_true", default=None)
    ap.add_argument("-no-kvu", "--no-kv-unified", dest="kv_unified", action="store_false")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--prefill-tps", type=float, default=2500.0)
    ap.add_argument("--decode-tps", type=float, default=45.0)
    ap.add_argument("--decode-slowdown", type=float, default=0.12)
    ap.add_argument("--time-scale", type=float, default=1.0)
    a, _unknown = ap.parse_known_args()
    if a.kv_unified is None:
        a.kv_unified = False
    m = Mock(a)
    kv_mib = a.ctx * KV_BYTES_PER_TOKEN / 2**20
    print("load_tensors:        CUDA0 model buffer size =  4955.54 MiB", flush=True)
    print("load_tensors:   CPU_Mapped model buffer size =   333.84 MiB", flush=True)
    print(f"llama_kv_cache:      CUDA0 KV buffer size = {kv_mib:8.2f} MiB", flush=True)
    print(f"llama_context:      CUDA0 compute buffer size = {300 + 4 * a.np:8.2f} MiB", flush=True)
    print(f"llama_context:  CUDA_Host compute buffer size = {40 + a.np:8.2f} MiB", flush=True)
    print(f"srv  load_model: n_slots = {a.np}, n_ctx_seq = {m.per_seq}, kv_unified = {a.kv_unified}", flush=True)
    server = await asyncio.start_server(m.handle, a.host, a.port, limit=2**24, backlog=1024)
    print(f"main: server is listening on http://{a.host}:{a.port} - starting the main loop", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
