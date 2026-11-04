#!/usr/bin/env python3
"""Imitate tau2-bench traffic (for testing only).

Runs N fake customer-service conversations concurrently through the proxy:
agent calls carry a <policy> system prompt + tools; tool calls get fake tool
results; text replies trigger a user-simulator call (<scenario> system prompt,
no tools). The message lists grow exactly like tau2's (full history re-sent
every call). Also writes a tau2-style results JSON so build_dataset.py can
attach task ids and rewards.

    python3 tests/fake_tau2.py --proxy http://127.0.0.1:9000 --tasks 12 --conc 4 --sims-out logs/fake_sims.json
"""

import argparse
import asyncio
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import minihttp  # noqa: E402

POLICY = "<instructions>\nYou are a customer service agent.\n</instructions>\n<policy>\n" + \
    ("Airline policy paragraph about baggage, cancellations and changes. " * 120) + "\n</policy>"
TOOLS = [{"type": "function", "function": {
    "name": name, "description": f"{name} tool " * 10,
    "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}
    for name in ["get_user_details", "get_reservation_details", "search_direct_flight",
                 "update_reservation_flights", "cancel_reservation", "send_certificate"]]


async def post(host, port, body):
    code, _, resp = await minihttp.request(host, port, "POST", "/v1/chat/completions", body, timeout=600)
    return code, json.loads(resp) if resp else None


async def conversation(i, host, port, rng, sims):
    first = f"Hi, I am customer #{i}. I need to change reservation R{i:04d}. " + "details " * rng.randint(5, 40)
    msgs = [{"role": "system", "content": POLICY},
            {"role": "assistant", "content": "Hi! How can I help you today?", "tool_calls": None},
            {"role": "user", "content": first}]
    user_view = [{"role": "system", "content": "Simulate a customer.\n<scenario>\nchange flight\n</scenario>"}]
    n_agent = rng.randint(4, 14 if i % 2 else 26)
    for _ in range(n_agent):
        code, r = await post(host, port, {"model": "x", "messages": msgs, "tools": TOOLS,
                                          "tool_choice": "auto", "temperature": 0.0})
        if code != 200:
            break
        m = r["choices"][0]["message"]
        if m.get("tool_calls"):
            tcs = [{"id": tc["id"], "name": tc["function"]["name"], "type": "function",
                    "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}
                   for tc in m["tool_calls"]]
            msgs.append({"role": "assistant", "content": m.get("content"), "tool_calls": tcs})
            for tc in tcs:
                msgs.append({"role": "tool", "content": json.dumps({"result": "ok " * rng.randint(20, 300)}),
                             "tool_call_id": tc["id"]})
        else:
            msgs.append({"role": "assistant", "content": m.get("content"), "tool_calls": None})
            user_view.append({"role": "user", "content": m.get("content")})
            code, u = await post(host, port, {"model": "x", "messages": user_view, "temperature": 0.0})
            reply = (u or {}).get("choices", [{}])[0].get("message", {}).get("content") or "ok"
            user_view.append({"role": "assistant", "content": reply})
            msgs.append({"role": "user", "content": reply})
    sims.append({"task_id": str(i), "trial": 0, "termination_reason": "user_stop",
                 "reward_info": {"reward": float(rng.random() < 0.4)},
                 "messages": [{"role": "assistant", "content": "Hi! How can I help you today?"},
                              {"role": "user", "content": first}]})


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="http://127.0.0.1:9000")
    ap.add_argument("--tasks", type=int, default=12)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--sims-out", default="logs/fake_sims.json")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    host, port = minihttp.split_url(a.proxy)
    rng = random.Random(a.seed)
    sims = []
    sem = asyncio.Semaphore(a.conc)

    async def one(i):
        async with sem:
            await conversation(i, host, port, random.Random(rng.random()), sims)

    await asyncio.gather(*(one(i) for i in range(a.tasks)))
    os.makedirs(os.path.dirname(os.path.abspath(a.sims_out)), exist_ok=True)
    json.dump({"simulations": sims}, open(a.sims_out, "w"))
    print(f"[fake_tau2] {len(sims)} conversations done, sims -> {a.sims_out}")


if __name__ == "__main__":
    asyncio.run(main())
