#!/usr/bin/env python3
"""E1: where does GPU memory go in llama-server?

Starts the server once per (ctx, np, kv mode), reads the buffer sizes llama.cpp
prints at startup (model / KV / compute), records total GPU memory and the
per-request context limit reported by /slots, then stops the server.

Output: results/e1/e1_memory.csv and results/e1/fig_e1_memory.png

    python3 experiments/e1_memory.py --ctx 8192,16384,32768,65536 --np 1,4,8
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import serverctl  # noqa: E402

BUF_RE = re.compile(r"(\S+)\s+(model|KV|compute|output|RS)\s+buffer size\s*=\s*([\d.]+)\s*MiB")


def parse_buffers(log_text):
    gpu = {"model": 0.0, "KV": 0.0, "compute": 0.0, "output": 0.0, "RS": 0.0}
    host = dict(gpu)
    for dev, kind, mib in BUF_RE.findall(log_text):
        target = gpu if (dev.startswith("CUDA") and not dev.startswith("CUDA_Host")) or dev.startswith(("Metal", "Vulkan", "ROCm")) else host
        target[kind] += float(mib)
    return gpu, host


def slot_ctx(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as r:
            slots = json.loads(r.read())
        return slots[0].get("n_ctx") if slots else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="8192,16384,32768,65536")
    ap.add_argument("--np", default="1,4,8")
    ap.add_argument("--modes", default="unified,static")
    ap.add_argument("--out", default="results/e1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--kv-bytes-per-token", type=int, default=147456,
                    help="for the estimate when the log has no buffer lines; Qwen3-8B fp16 = 2*36*8*128*2")
    args = ap.parse_args()
    # default llama-server verbosity hides the per-buffer size lines; -lv 4 usually shows them
    if "SERVER_EXTRA" not in os.environ and os.environ.get("MOCK") != "1":
        os.environ["SERVER_EXTRA"] = "--reasoning off --no-context-shift -lv 4"
    model_path = os.path.expanduser(os.environ.get("MODEL", ""))
    model_mib = os.path.getsize(model_path) / 2**20 if model_path.endswith(".gguf") and os.path.exists(model_path) else None
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "e1_memory.csv")
    fields = ["ctx", "np", "mode", "n_ctx_per_request", "gpu_model_mib", "gpu_kv_mib",
              "gpu_compute_mib", "gpu_other_mib", "host_compute_mib", "gpu_used_total_mib", "source", "status"]
    rows = []
    for ctx in [int(x) for x in args.ctx.split(",")]:
        for np_ in [int(x) for x in args.np.split(",")]:
            for mode in args.modes.split(","):
                tag = f"c{ctx}_np{np_}_{mode}"
                log = os.path.join(args.out, f"server_{tag}.log")
                row = {"ctx": ctx, "np": np_, "mode": mode}
                print(f"[e1] {tag} ...", flush=True)
                proc = None
                baseline = serverctl.gpu_memory_used_mib() or 0.0
                try:
                    proc = serverctl.start_server(ctx, np_, mode == "unified", log, port=args.port)
                    time.sleep(3)
                    row["n_ctx_per_request"] = slot_ctx(args.port)
                    row["gpu_used_total_mib"] = serverctl.gpu_memory_used_mib()
                    row["status"] = "ok"
                except Exception as e:
                    row["status"] = "failed: " + str(e).splitlines()[0][:120]
                finally:
                    serverctl.stop_process(proc)
                    time.sleep(2)
                text = open(log).read() if os.path.exists(log) else ""
                gpu, host = parse_buffers(text)
                row.update(gpu_model_mib=round(gpu["model"], 1), gpu_kv_mib=round(gpu["KV"], 1),
                           gpu_compute_mib=round(gpu["compute"], 1),
                           gpu_other_mib=round(gpu["output"] + gpu["RS"], 1),
                           host_compute_mib=round(host["compute"], 1), source="log")
                if gpu["KV"] == 0 and row.get("gpu_used_total_mib"):
                    # this llama.cpp build did not print buffer sizes at this log level: estimate instead
                    used = row["gpu_used_total_mib"] - baseline
                    kv = ctx * args.kv_bytes_per_token / 2**20
                    mdl = model_mib or 0.0
                    row.update(gpu_model_mib=round(mdl, 1), gpu_kv_mib=round(kv, 1),
                               gpu_compute_mib=round(max(0.0, used - mdl - kv), 1), source="estimate")
                rows.append(row)
                print(f"      -> model {row['gpu_model_mib']} MiB, KV {row['gpu_kv_mib']} MiB, "
                      f"compute {row['gpu_compute_mib']} MiB, per-request ctx {row.get('n_ctx_per_request')}, "
                      f"{row['status']}", flush=True)
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    for r in rows:
                        w.writerow({k: r.get(k, "") for k in fields})
    print(f"[e1] wrote {csv_path}")
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
        from plots import plot_e1
        fig = plot_e1(csv_path, os.path.join(args.out, "fig_e1_memory.png"))
        print(f"[e1] wrote {fig}")
    except Exception as e:
        print(f"[e1] plotting skipped: {e!r}")


if __name__ == "__main__":
    main()
