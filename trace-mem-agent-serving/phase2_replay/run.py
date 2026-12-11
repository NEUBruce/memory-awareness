#!/usr/bin/env python3
"""Run the Phase 2 replay experiments. Finished runs are skipped, so the same
command can simply be started again after an interruption.

    python3 phase2_replay/run.py dev          tune on the dev tasks
    python3 phase2_replay/run.py main         held-out: mixed, long, short (groups A B C D)
    python3 phase2_replay/run.py arrival      held-out: Poisson arrivals   (groups A D)
    python3 phase2_replay/run.py all          dev, main, arrival in a row
    python3 phase2_replay/run.py list         show what would run

    A  fifo, best fixed K from the dev runs     C  fifo + token budget, K_max 4
    B  fifo, K = 4                              D  token budget + pinned slots, K_max 4
    K2 fifo, K = 2: the K that Phase 1 recommended (only if A ended up with another K)
"""

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import serverctl  # noqa: E402
from phase2_replay import backend  # noqa: E402

PY = sys.executable


def run(scene, group, mix, policy, k, seed=0, rate=None, flags="phase2"):
    return dict(scene=scene, group=group, mix=mix, policy=policy, k=k, seed=seed, rate=rate, flags=flags)


def groups(k):
    return {"A": ("fifo", k), "K2": ("fifo", 2), "B": ("fifo", 4), "C": ("budget", 4), "D": ("slot", 4)}


def plan(stage, k):
    if stage == "dev":
        return [run("dev", "K2", "dev_mixed", "fifo", 2), run("dev", "D", "dev_mixed", "slot", 4),
                run("dev", "K1", "dev_mixed", "fifo", 1), run("dev", "C", "dev_mixed", "budget", 4),
                run("dev", "K2_phase1flags", "dev_mixed", "fifo", 2, flags="phase1")]
    g = groups(k)
    if stage == "main":
        # most important first; the order of the groups rotates between blocks
        blocks = [("mixed", "heldout_mixed", 0, "A D C K2 B"), ("long", "heldout_long", 0, "D A B C K2"),
                  ("mixed", "heldout_mixed", 1, "C B D A"), ("short", "heldout_short", 0, "B C A D K2")]
        return [run(sc, x, mix, *g[x], seed=s) for sc, mix, s, order in blocks for x in order.split()
                if not (x == "K2" and k == 2)]      # A already is K = 2
    return [run(f"rate{r}", x, "heldout_mixed", *g[x], rate=r) for r, order in ((2, "AD"), (4, "DA"), (1, "AD"))
            for x in order]


def run_dir(out, r):
    return os.path.join(out, r["scene"], f"{r['group']}_s{r['seed']}")


def done(out, r):
    return os.path.exists(os.path.join(run_dir(out, r), "DONE"))


def load(out, r):
    with open(os.path.join(run_dir(out, r), "meta.json")) as f:
        return json.load(f)


def tune(out):
    """Best fixed K on dev: no failures first, then the shorter time, then the smaller K."""
    cand = {}
    for k in (1, 2):
        r = run("dev", f"K{k}", "dev_mixed", "fifo", k)
        if not done(out, r):
            sys.exit("The dev stage is not finished yet. Run:  python3 phase2_replay/run.py dev   (or pass --k-fixed)")
        cand[k] = load(out, r)
    key = {k: (m["planned"] - m["counts"]["ok"], round(m["makespan_s"]), k) for k, m in cand.items()}
    best = min(key, key=key.get)
    for k in key:
        print(f"[run] dev K={k}: {key[k][0]} tasks not completed, {key[k][1]}s")
    print(f"[run] group A uses K={best}")
    with open(os.path.join(out, "frozen.json"), "w") as f:
        json.dump({"k_fixed": best, "k_max": 4, "pool": backend.POOL, "margin": 0.05, "reserve": 512,
                   "dev": {str(k): key[k][:2] for k in key}}, f, indent=2)
    return best


def execute(a, r, i, n):
    d = run_dir(a.out, r)
    what = f"({i}/{n}) {r['scene']} group {r['group']} seed {r['seed']} [{r['policy']} k={r['k']}]"
    if done(a.out, r):
        print(f"[run] {what}: already done", flush=True)
        return
    shutil.rmtree(d, ignore_errors=True)        # leftovers of an interrupted run
    os.makedirs(d)
    print(f"[run] {time.strftime('%H:%M:%S')} {what} ...", flush=True)
    srv_url, prx_url = f"http://127.0.0.1:{a.server_port}", f"http://127.0.0.1:{a.proxy_port}"
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(dict(r, pool=backend.POOL, slots=backend.SLOTS, margin=a.margin, reserve=a.reserve,
                       mock=backend.is_mock()), f, indent=2)
    srv = proxy = mon = None
    try:
        srv = backend.start(os.path.join(d, "server.log"), a.server_port, r["flags"])
        proxy = serverctl.start_python("phase2_replay/proxy.py", [
            "--port", a.proxy_port, "--upstream", srv_url, "--policy", r["policy"], "--k", r["k"],
            "--pool", backend.POOL, "--slots", backend.SLOTS, "--margin", a.margin, "--reserve", a.reserve,
            "--log-csv", os.path.join(d, "proxy.csv")], os.path.join(d, "proxy.out"))
        if not serverctl.wait_http(prx_url + "/admin/stats", 20):
            sys.exit("the proxy did not start, see " + os.path.join(d, "proxy.out"))
        mon = serverctl.start_python("monitor/monitor.py", ["--server", srv_url, "--proxy", prx_url,
                                                            "--out", os.path.join(d, "monitor.jsonl")],
                                     os.path.join(d, "monitor.out"))
        cmd = [PY, os.path.join(ROOT, "phase2_replay/replay.py"), "--mix", r["mix"], "--proxy", prx_url,
               "--seed", str(r["seed"]), "--cap", str(a.cap), "--out", d,
               "--tool-delay", str(0.5 * a.delay_scale), "--user-delay", str(3.5 * a.delay_scale),
               "--stagger", str(5 * a.delay_scale)]
        if r["rate"]:
            cmd += ["--arrival", "open", "--rate", str(r["rate"] / a.delay_scale)]
        if a.max_tasks:
            cmd += ["--max-tasks", str(a.max_tasks)]
        with open(os.path.join(d, "replay.log"), "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        died = srv.poll() is not None
    finally:
        for p in (mon, proxy, srv):
            serverctl.stop_process(p)
    if rc == 0 and not died:
        m = load(a.out, r)
        print(f"[run]   {m['makespan_s']:.0f}s  completed {m['counts']['ok']}/{m['planned']}  {m['counts']}", flush=True)
        open(os.path.join(d, "DONE"), "w").close()
    else:
        print(f"[run]   FAILED ({'llama-server died' if died else 'replay error'}), see {d}", flush=True)
    time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["dev", "main", "arrival", "all", "list"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase2_replay"))
    ap.add_argument("--k-fixed", type=int, default=0, help="group A's K; default: chosen from the dev runs")
    ap.add_argument("--only", default="", help="only these groups, e.g. AD")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--reserve", type=int, default=512)
    ap.add_argument("--cap", type=float, default=2700, help="time cap per run (s)")
    ap.add_argument("--server-port", type=int, default=8080)
    ap.add_argument("--proxy-port", type=int, default=9000)
    ap.add_argument("--max-tasks", type=int, default=0, help="testing: only the first N tasks")
    ap.add_argument("--delay-scale", type=float, default=1.0, help="testing: scale the agent delays")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)

    if a.stage == "list":
        for st in ("dev", "main", "arrival"):
            for r in plan(st, a.k_fixed or 2):
                print(f"{st:8} {r['scene']:7} {r['group']:15} {r['policy']:7} k={r['k']} {r['mix']} seed={r['seed']}"
                      f"{' rate=%s/min' % r['rate'] if r['rate'] else ''}{'  done' if done(a.out, r) else ''}")
        return
    os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    backend.preflight(a.server_port)
    for st in (["dev", "main", "arrival"] if a.stage == "all" else [a.stage]):
        k = 2 if st == "dev" else (a.k_fixed or tune(a.out))
        runs = [r for r in plan(st, k) if not a.only or st == "dev" or r["group"] in a.only]
        for i, r in enumerate(runs, 1):
            execute(a, r, i, len(runs))
        if a.stage == "all" and st == "dev":
            d = next(r for r in runs if r["group"] == "D")
            if not done(a.out, d) or load(a.out, d)["counts"]["ok"] < load(a.out, d)["planned"]:
                sys.exit("[run] STOPPED: group D did not complete all dev tasks. Held-out runs not started.")
    subprocess.run([PY, os.path.join(ROOT, "phase2_replay/summarize.py"), a.out])
    print("[run] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
