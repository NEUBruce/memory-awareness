#!/usr/bin/env python3
"""Run the Phase 1 sweep: workload mix x concurrency limit K (x repetitions).

For every configuration it starts llama-server, the proxy (FIFO + K) and the
monitor, runs the replay, then stops everything. Results go to
<out>/<mix>/k<K>_r<rep>/. Finished configurations are skipped, so you can
re-run the same command after an interruption and it continues where it stopped.

Two server layouts (the two "fixed concurrency" baselines):
  unified : one shared KV pool of --ctx tokens, many slots; the proxy enforces K
  static  : -np K with the KV cache split evenly, ctx/K tokens per request

    python3 experiments/sweep.py --mode unified --ctx 32768 --ks 1,2,4,8 \
        --mixes dev_short,dev_long,dev_mixed --agents 8 --duration 300 --out results/e3_unified
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import serverctl  # noqa: E402

ROOT = serverctl.ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["unified", "static"], default="unified")
    ap.add_argument("--ctx", type=int, default=32768, help="total KV budget in tokens (-c)")
    ap.add_argument("--np-unified", type=int, default=16, help="slots in unified mode (>= max K)")
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--mixes", default="dev_short,dev_long,dev_mixed")
    ap.add_argument("--data", default="data")
    ap.add_argument("--arrival", choices=["closed", "open"], default="closed")
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--rate", type=float, default=4.0, help="open loop tasks/minute")
    ap.add_argument("--duration", type=float, default=300)
    ap.add_argument("--drain", type=float, default=120)
    ap.add_argument("--tool-delay", type=float, default=0.5)
    ap.add_argument("--user-delay", type=float, default=2.0)
    ap.add_argument("--cache-prompt", type=int, default=1)
    ap.add_argument("--request-timeout", type=float, default=600)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/e3_unified")
    ap.add_argument("--server-port", type=int, default=8080)
    ap.add_argument("--proxy-port", type=int, default=9000)
    ap.add_argument("--no-restart", action="store_true",
                    help="unified mode: keep one server for all runs (faster, but prompt caches carry over)")
    args = ap.parse_args()

    ks = [int(k) for k in args.ks.split(",")]
    mixes = args.mixes.split(",")
    for m in mixes:
        p = os.path.join(args.data, "mixes", f"{m}.json")
        if not os.path.exists(p):
            sys.exit(f"missing {p} — run workload/build_dataset.py first")
    runs = [(k, m, r) for k in ks for m in mixes for r in range(args.reps)]
    est_min = len(runs) * (args.duration + args.drain * 0.5 + 45) / 60
    print(f"[sweep] mode={args.mode} ctx={args.ctx} {len(runs)} runs, roughly {est_min:.0f} min total", flush=True)
    os.makedirs(args.out, exist_ok=True)

    server = None
    server_np = None
    srv_url = f"http://127.0.0.1:{args.server_port}"
    proxy_url = f"http://127.0.0.1:{args.proxy_port}"
    try:
        for idx, (k, mix, rep) in enumerate(runs, 1):
            run_dir = os.path.join(args.out, mix, f"k{k}_r{rep}")
            if os.path.exists(os.path.join(run_dir, "DONE")):
                print(f"[sweep] ({idx}/{len(runs)}) {mix} K={k} rep={rep}: already done, skipping", flush=True)
                continue
            os.makedirs(run_dir, exist_ok=True)
            np_ = k if args.mode == "static" else max(args.np_unified, max(ks))
            need_restart = server is None or server.poll() is not None or server_np != np_ or \
                (args.mode == "unified" and not args.no_restart)
            if need_restart:
                serverctl.stop_process(server)
                time.sleep(2)
                print(f"[sweep] starting server: -c {args.ctx} -np {np_} {args.mode}", flush=True)
                server = serverctl.start_server(args.ctx, np_, args.mode == "unified",
                                                os.path.join(run_dir, "server.log"), port=args.server_port)
                server_np = np_

            config = {"mode": args.mode, "ctx": args.ctx, "np": np_, "k": k, "mix": mix, "rep": rep,
                      "arrival": args.arrival, "agents": args.agents, "rate": args.rate,
                      "duration": args.duration, "tool_delay": args.tool_delay,
                      "user_delay": args.user_delay, "cache_prompt": args.cache_prompt}
            with open(os.path.join(run_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2)

            proxy = serverctl.start_python("proxy/proxy.py", [
                "--port", args.proxy_port, "--upstream", srv_url, "--k", k,
                "--log-csv", os.path.join(run_dir, "proxy.csv"),
                "--timeout", args.request_timeout], os.path.join(run_dir, "proxy.out"))
            if not serverctl.wait_http(proxy_url + "/admin/stats", 20):
                serverctl.stop_process(proxy)
                sys.exit("proxy did not start, see " + os.path.join(run_dir, "proxy.out"))
            monitor = serverctl.start_python("monitor/monitor.py", [
                "--server", srv_url, "--proxy", proxy_url,
                "--out", os.path.join(run_dir, "monitor.jsonl")], os.path.join(run_dir, "monitor.out"))

            print(f"[sweep] ({idx}/{len(runs)}) {mix} K={k} rep={rep} ...", flush=True)
            cmd = [sys.executable, os.path.join(ROOT, "runner", "replay.py"),
                   "--data", args.data, "--mix", mix, "--proxy", proxy_url,
                   "--arrival", args.arrival, "--agents", str(args.agents), "--rate", str(args.rate),
                   "--duration", str(args.duration), "--drain", str(args.drain),
                   "--tool-delay", str(args.tool_delay), "--user-delay", str(args.user_delay),
                   "--cache-prompt", str(args.cache_prompt),
                   "--request-timeout", str(args.request_timeout),
                   "--seed", str(args.seed + rep), "--out", run_dir]
            with open(os.path.join(run_dir, "replay.log"), "w") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            serverctl.stop_process(monitor)
            serverctl.stop_process(proxy)
            tail = open(os.path.join(run_dir, "replay.log")).read().strip().splitlines()
            print("         " + (tail[-1] if tail else f"replay exited with {rc}"), flush=True)
            if rc == 0:
                open(os.path.join(run_dir, "DONE"), "w").close()
            if server.poll() is not None:
                print("[sweep] WARNING: server died during this run — see server.log; it will be restarted", flush=True)
    finally:
        serverctl.stop_process(server)
    print(f"[sweep] finished. Analyze with: python3 analysis/analyze.py {args.out}", flush=True)


if __name__ == "__main__":
    main()
