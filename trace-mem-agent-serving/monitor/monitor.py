#!/usr/bin/env python3
"""Sample GPU memory, llama-server slot state, /metrics and proxy queue every ~200 ms.

Writes one JSON object per line:
  {"t": unix_time, "gpu_mem_mib": .., "gpu_util": .., "slots_busy": .., "slots_total": ..,
   "slot_tokens": .., "metrics": {"llamacpp:...": value, ...}, "proxy": {"k":..,"inflight":..,"queued":..}}

Fields that are unavailable on a given setup (e.g. GPU memory under MIG, or a
/metrics name your llama.cpp version does not export) are simply null/missing.
Stop with Ctrl-C / SIGTERM, or pass --duration.
"""

import argparse
import json
import os
import signal
import subprocess
import threading
import time
import urllib.request

STOP = threading.Event()


def get(url, timeout=1.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:
        return None


class GpuSampler(threading.Thread):
    """Streams `nvidia-smi --query-gpu ... -lms` output; keeps the latest reading."""

    def __init__(self, interval_ms):
        super().__init__(daemon=True)
        self.interval_ms = interval_ms
        self.latest = (None, None)
        self.proc = None

    def run(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits", f"-lms={self.interval_ms}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except FileNotFoundError:
            return
        for line in self.proc.stdout:
            if STOP.is_set():
                break
            parts = [p.strip() for p in line.split(",")]
            try:
                mem = float(parts[0])
            except (ValueError, IndexError):
                mem = None
            try:
                util = float(parts[1])
            except (ValueError, IndexError):
                util = None
            self.latest = (mem, util)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def parse_metrics(text):
    out = {}
    if not text:
        return out
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("llamacpp:"):
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def parse_slots(text):
    try:
        slots = json.loads(text)
    except Exception:
        return None, None, None
    if not isinstance(slots, list):
        return None, None, None
    busy = sum(1 for s in slots if s.get("is_processing") or s.get("state") == 1)
    tokens = 0
    found = False
    for s in slots:
        n = slot_tokens(s)
        if n is not None:
            tokens += n
            found = True
    return busy, len(slots), (tokens if found else None)


def slot_tokens(s):
    """Tokens a slot currently holds in the KV cache (busy or idle-with-cache).

    Newer llama-server builds report n_prompt_tokens (+ next_token.n_decoded);
    older ones report n_past. Returns None if the build exposes neither.
    """
    for key in ("n_past", "n_tokens", "n_ctx_used"):
        if isinstance(s.get(key), (int, float)):
            return s[key]
    if isinstance(s.get("n_prompt_tokens"), (int, float)):
        n = s["n_prompt_tokens"]
        nt = s.get("next_token")
        if isinstance(nt, list) and nt:
            nt = nt[0]
        if isinstance(nt, dict) and isinstance(nt.get("n_decoded"), (int, float)):
            n += nt["n_decoded"]
        return n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--proxy", default="http://127.0.0.1:9000")
    ap.add_argument("--interval", type=float, default=0.2)
    ap.add_argument("--out", default="logs/monitor.jsonl")
    ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = until stopped")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    gpu = GpuSampler(int(args.interval * 1000))
    gpu.start()
    t_end = time.time() + args.duration if args.duration > 0 else None
    with open(args.out, "a", buffering=1) as f:
        while not STOP.is_set():
            t = time.time()
            busy, total, tokens = parse_slots(get(args.server + "/slots"))
            metrics = parse_metrics(get(args.server + "/metrics"))
            proxy = None
            ptxt = get(args.proxy + "/admin/stats") if args.proxy else None
            if ptxt:
                try:
                    proxy = json.loads(ptxt)
                except Exception:
                    proxy = None
            mem, util = gpu.latest
            f.write(json.dumps({"t": round(t, 4), "gpu_mem_mib": mem, "gpu_util": util,
                                "slots_busy": busy, "slots_total": total, "slot_tokens": tokens,
                                "metrics": metrics, "proxy": proxy}) + "\n")
            if t_end and time.time() >= t_end:
                break
            STOP.wait(max(0.0, args.interval - (time.time() - t)))
    gpu.stop()


if __name__ == "__main__":
    main()
