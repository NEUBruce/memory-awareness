"""Sample edge model memory and llama.cpp metrics without imposing a cache model."""
from __future__ import annotations
import argparse
import asyncio
import time
from pathlib import Path

import httpx
import psutil

from .common import append_jsonl, epoch


def parse_prometheus(text):
    metrics = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        try:
            name, value = line.split(None, 1)
            if name in ("llamacpp:requests_processing", "llamacpp:requests_deferred",
                        "llamacpp:prompt_tokens_total", "llamacpp:tokens_predicted_total"):
                metrics[name.replace(":", "_")] = float(value.strip())
        except (ValueError, IndexError):
            continue
    return metrics


async def monitor_loop(pid: int | None, out: Path, *, metrics_url: str | None,
                       interval: float, stop: asyncio.Event):
    proc = psutil.Process(pid) if pid else None
    async with httpx.AsyncClient(timeout=2.0) as client:
        while not stop.is_set():
            record = {"epoch": epoch(), "system_available_bytes": psutil.virtual_memory().available}
            if proc is not None:
                try:
                    mem = proc.memory_info()
                    record.update(process_rss_bytes=mem.rss, process_vms_bytes=mem.vms)
                    if hasattr(proc, "memory_full_info"):
                        full = proc.memory_full_info()
                        record["process_uss_bytes"] = getattr(full, "uss", None)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    record["process_error"] = "unavailable"
            if metrics_url:
                try:
                    resp = await client.get(metrics_url)
                    resp.raise_for_status()
                    record.update(parse_prometheus(resp.text))
                except httpx.HTTPError as exc:
                    record["metrics_error"] = type(exc).__name__
            append_jsonl(out, record)
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pid", type=int, help="PID of llama-server, not gateway/agent")
    p.add_argument("--out", required=True)
    p.add_argument("--metrics-url", default="http://127.0.0.1:8080/metrics")
    p.add_argument("--interval", type=float, default=0.5)
    a = p.parse_args()
    if a.interval <= 0:
        p.error("--interval must be >0")
    async def run():
        stop = asyncio.Event()
        try:
            await monitor_loop(a.pid, Path(a.out), metrics_url=a.metrics_url,
                               interval=a.interval, stop=stop)
        except asyncio.CancelledError:
            stop.set()
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
