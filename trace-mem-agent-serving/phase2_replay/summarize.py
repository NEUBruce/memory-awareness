#!/usr/bin/env python3
"""One row per finished Phase 2 run. Writes summary.csv and prints a table.

    python3 phase2_replay/summarize.py [results/phase2_replay]

Standard library only. Definitions:
  completion   completed tasks / planned tasks (failed and unfinished both count against it)
  makespan     time until the last task was over; compare it only at equal completion
  e2e          task arrival to task end, completed tasks only
  fresh/step   prompt tokens the backend recomputed per step, first steps excluded
  history      share of those steps whose cache hit covered the task's previous prompt
  peak         largest sum of prompt + output tokens of requests running at the same time
  wasted       tokens processed for tasks that did not complete, share of all tokens
"""

import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else None


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def summarize(d):
    with open(os.path.join(d, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    tasks, reqs = rows(os.path.join(d, "tasks.csv")), rows(os.path.join(d, "proxy.csv"))
    ok = [t for t in tasks if t["status"] == "ok"]
    e2e = lambda ts: [float(t["e2e_s"]) for t in ts]
    good = [r for r in reqs if r["status"] == "200"]

    last, fresh, hist = {}, [], []
    for r in sorted(good, key=lambda r: float(r["t_dispatch"])):
        p = num(r["prompt_tokens"])
        if r["inst"] in last and num(r["prompt_n"]) is not None:
            fresh.append(num(r["prompt_n"]))
            hist.append(num(r["cache_n"]) is not None and num(r["cache_n"]) >= last[r["inst"]] - 64)
        last[r["inst"]] = p

    # token total of concurrently running requests, from their start/stop times
    ev, peak, cur, busy, conc, prev = [], 0, 0, 0, 0.0, None
    for r in reqs:
        if r["t_dispatch"] and r["t_done"]:
            tok = (num(r["prompt_tokens"]) or num(r["est_prompt"]) or 0) + (num(r["completion_tokens"]) or 0)
            ev += [(float(r["t_dispatch"]), 1, tok), (float(r["t_done"]), -1, tok)]
    for t, s, tok in sorted(ev, key=lambda x: (x[0], x[1])):
        conc += busy * (t - prev) if prev is not None else 0
        prev = t
        busy += s
        cur += s * tok
        peak = max(peak, cur)
    total = sum(int(t["tokens_done"] or 0) for t in tasks)
    lost = sum(int(t["tokens_done"] or 0) for t in tasks if t["status"] != "ok")
    mem = []
    try:
        with open(os.path.join(d, "monitor.jsonl")) as f:
            for line in f:
                try:
                    v = json.loads(line).get("gpu_mem_mib")
                except ValueError:
                    v = None
                if v:
                    mem.append(v)
    except OSError:
        pass
    ms = meta["makespan_s"]
    c = meta["counts"]
    out = dict(
        scene=cfg["scene"], group=cfg["group"], policy=cfg["policy"], k=cfg["k"], seed=cfg["seed"], mix=cfg["mix"],
        rate=cfg["rate"] or "", planned=meta["planned"], ok=c["ok"], failed=c["failed"],
        unfinished=c["unfinished"] + c["not_started"], completion_pct=100 * c["ok"] / meta["planned"], makespan_s=ms,
        ok_per_min=60 * c["ok"] / ms, e2e_mean=mean(e2e(ok)), e2e_p50=pct(e2e(ok), .5), e2e_p95=pct(e2e(ok), .95),
        short_e2e_mean=mean(e2e([t for t in ok if t["length_class"] == "short"])),
        long_e2e_mean=mean(e2e([t for t in ok if t["length_class"] == "long"])),
        queue_p95=pct([float(r["queue_s"]) for r in good], .95), steps=len(good), http_errors=len(reqs) - len(good),
        fresh_per_step=mean(fresh), history_pct=100 * mean(hist) if hist else None,
        mean_inflight=conc / ms, peak_tokens=peak, peak_pct=100 * peak / cfg["pool"],
        wasted_pct=100 * lost / total if total else None,
        evictions=sum(int(r["erased"] or 0) for r in reqs), erase_ms=mean(num(r["erase_ms"]) for r in reqs if r["erase_ms"]),
        over_reserved=sum(1 for r in good if (num(r["over_reserved"]) or 0) > 0),
        decide_us_mean=mean(num(r["decide_us"]) for r in reqs if r["decide_us"]),
        decide_us_p99=pct([num(r["decide_us"]) for r in reqs if r["decide_us"]], .99),
        gpu_mem_peak_mib=max(mem) if mem else "", mock=cfg.get("mock", False))
    return out


SHOW = [("scene", "scene", "{}"), ("group", "group", "{}"), ("seed", "seed", "{}"), ("k", "k", "{}"),
        ("completion_pct", "done%", "{:.0f}"), ("failed", "fail", "{}"), ("unfinished", "unfin", "{}"),
        ("makespan_s", "time_s", "{:.0f}"), ("ok_per_min", "ok/min", "{:.2f}"), ("e2e_mean", "e2e", "{:.0f}"),
        ("e2e_p95", "e2e95", "{:.0f}"), ("long_e2e_mean", "long", "{:.0f}"), ("short_e2e_mean", "short", "{:.0f}"),
        ("fresh_per_step", "fresh", "{:.0f}"), ("history_pct", "hist%", "{:.0f}"), ("mean_inflight", "conc", "{:.1f}"),
        ("peak_pct", "peak%", "{:.0f}"), ("wasted_pct", "waste%", "{:.0f}"), ("evictions", "evict", "{}")]


def main():
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "phase2_replay"))
    res = []
    for p in sorted(glob.glob(os.path.join(out, "*", "*", "DONE"))):
        try:
            res.append(summarize(os.path.dirname(p)))
        except Exception as e:
            print(f"skipped {os.path.dirname(p)}: {e!r}")
    if not res:
        sys.exit(f"no finished runs in {out}")
    res.sort(key=lambda r: (r["scene"], r["seed"], r["group"]))
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(res[0]))
        w.writeheader()
        w.writerows(res)
    table = [[h for _, h, _ in SHOW]] + [["-" if r[k] is None else f.format(r[k]) for k, _, f in SHOW] for r in res]
    wid = [max(len(x[i]) for x in table) for i in range(len(SHOW))]
    for line in table:
        print("  ".join(x.rjust(w) for x, w in zip(line, wid)))
    if any(r["mock"] for r in res):
        print("NOTE: contains mock runs - these are not measurements")
    print(f"\n{len(res)} runs -> {os.path.join(out, 'summary.csv')}")


if __name__ == "__main__":
    main()
