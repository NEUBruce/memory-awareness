#!/usr/bin/env python3
"""Summarize sweep results and draw the report figures.

    python3 analysis/analyze.py results/e3_unified results/e3_static --out results/summary

Finds every run directory (one with config.json + tasks.csv) under the given
paths and computes, per run:

  throughput   tasks/min completed inside the measurement window, tokens/s
  latency      per-request P50/P95, proxy queue wait P95, approx. TTFT P95,
               per-task completion time P50/P95
  reliability  completion rate (ok / finished), wasted tokens (work done by
               tasks that later failed) as a share of all work
  memory       peak GPU memory (monitor), peak / mean "KV demand" = sum of
               (prompt + output) tokens of requests running on the server at
               the same time, divided by the -c budget; KV usage from /metrics
               when the llama.cpp build exports it

Measurement window = [t0 + warmup, end of the replay duration].

Writes summary_runs.csv (one row per run), summary.csv (mean/std over reps),
best_k.csv, summary.md, and fig_*.png.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plots  # noqa: E402


def discover(paths):
    for root in paths:
        for d, _dirs, files in os.walk(root):
            if "config.json" in files and "tasks.csv" in files and "meta.json" in files:
                yield d


def read_monitor(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def q(series, p):
    s = pd.Series(series).dropna()
    return float(np.percentile(s, p)) if len(s) else np.nan


def kv_demand_curve(proxy, t0, ctx, step=0.25):
    """Sum of tokens of requests in service at each instant (from the proxy log)."""
    ok = proxy[(proxy["status"] == 200)].copy()
    if ok.empty:
        return np.array([]), np.array([])
    ok["tok"] = ok["prompt_tokens"].fillna(0) + ok["completion_tokens"].fillna(0)
    start = ok["t_dispatch"].to_numpy() - t0
    end = ok["t_done"].to_numpy() - t0
    tok = ok["tok"].to_numpy()
    grid = np.arange(0, max(end.max(), 1) + step, step)
    demand = np.zeros_like(grid)
    for s, e, w in zip(start, end, tok):
        i0, i1 = np.searchsorted(grid, [s, e])
        demand[i0:i1] += w
    return grid, demand / ctx


def run_metrics(d, warmup):
    cfg = json.load(open(os.path.join(d, "config.json")))
    meta = json.load(open(os.path.join(d, "meta.json")))
    t0, t_stop = meta["t0"], meta["t_stop"]
    w0, w1 = t0 + warmup, t_stop
    win = max(1e-9, w1 - w0)
    tasks = pd.read_csv(os.path.join(d, "tasks.csv"))
    reqs = pd.read_csv(os.path.join(d, "requests_client.csv"))
    proxy_path = os.path.join(d, "proxy.csv")
    proxy = pd.read_csv(proxy_path) if os.path.exists(proxy_path) else pd.DataFrame()
    mon = read_monitor(os.path.join(d, "monitor.jsonl"))

    m = dict(cfg)
    m["run_dir"] = d
    fin = tasks[tasks["status"].isin(["ok", "failed", "timeout"])]
    ok = fin[fin["status"] == "ok"]
    ok_win = ok[(ok["t_end"] >= w0) & (ok["t_end"] <= w1)]
    m["tasks_ok_window"] = len(ok_win)
    m["tasks_per_min"] = len(ok_win) / win * 60
    m["tasks_finished"] = len(fin)
    m["tasks_failed"] = int((fin["status"] == "failed").sum())
    m["tasks_timeout"] = int((fin["status"] == "timeout").sum())
    m["completion_rate"] = len(ok) / len(fin) if len(fin) else np.nan
    m["task_p50_s"] = q(ok["duration_s"], 50)
    m["task_p95_s"] = q(ok["duration_s"], 95)
    work = fin["tokens_done"].sum()
    m["wasted_tokens"] = float(fin["wasted_tokens"].sum())
    m["wasted_frac"] = m["wasted_tokens"] / work if work else np.nan
    reasons = fin.loc[fin["status"] != "ok", "fail_reason"].astype(str)
    m["top_fail_reason"] = reasons.str.replace(r"step \d+: ", "", regex=True).str[:60].mode().iloc[0] if len(reasons) else ""

    r_ok = reqs[(reqs["status"] == 200) & (reqs["t_recv"] >= w0) & (reqs["t_recv"] <= w1)]
    m["req_p50_s"] = q(r_ok["latency_s"], 50)
    m["req_p95_s"] = q(r_ok["latency_s"], 95)
    m["tokens_per_s"] = (r_ok["prompt_tokens"].fillna(0).sum() + r_ok["completion_tokens"].fillna(0).sum()) / win
    m["decode_tokens_per_s"] = r_ok["completion_tokens"].fillna(0).sum() / win

    if not proxy.empty:
        p_win = proxy[(proxy["t_done"] >= w0) & (proxy["t_done"] <= w1)]
        m["queue_p50_s"] = q(p_win["queue_s"], 50)
        m["queue_p95_s"] = q(p_win["queue_s"], 95)
        if "prompt_ms" in p_win and p_win["prompt_ms"].notna().any():
            m["ttft_p95_s"] = q(p_win["queue_s"] + p_win["prompt_ms"].fillna(0) / 1000, 95)
        grid, ratio = kv_demand_curve(proxy, t0, cfg["ctx"])
        if len(grid):
            sel = (grid >= warmup) & (grid <= t_stop - t0)
            m["kv_demand_peak"] = float(ratio[sel].max()) if sel.any() else np.nan
            m["kv_demand_mean"] = float(ratio[sel].mean()) if sel.any() else np.nan

    if mon:
        gm = [r["gpu_mem_mib"] for r in mon if r.get("gpu_mem_mib") is not None]
        m["gpu_mem_peak_gib"] = max(gm) / 1024 if gm else np.nan
        sb = [r["slots_busy"] for r in mon if r.get("slots_busy") is not None]
        m["slots_busy_peak"] = max(sb) if sb else np.nan
        qq = [r["proxy"]["queued"] for r in mon if r.get("proxy")]
        m["queue_len_peak"] = max(qq) if qq else np.nan
        kv = [v for r in mon for k, v in (r.get("metrics") or {}).items() if "kv_cache_usage_ratio" in k]
        m["kv_usage_peak"] = max(kv) if kv else np.nan
        held = [r["slot_tokens"] / cfg["ctx"] for r in mon
                if r.get("slot_tokens") is not None and w0 <= r["t"] <= w1]
        m["kv_held_peak"] = max(held) if held else np.nan
        m["kv_held_mean"] = float(np.mean(held)) if held else np.nan
    return m


def timeline_for(d, warmup):
    cfg = json.load(open(os.path.join(d, "config.json")))
    meta = json.load(open(os.path.join(d, "meta.json")))
    t0 = meta["t0"]
    mon = read_monitor(os.path.join(d, "monitor.jsonl"))
    series = []
    if mon:
        t = np.array([r["t"] - t0 for r in mon])
        busy = [r.get("slots_busy") for r in mon]
        if any(b is not None for b in busy):
            series.append(("Requests running on the server (busy slots)", t,
                           np.array([b if b is not None else np.nan for b in busy], dtype=float), "slots"))
        qd = [r["proxy"]["queued"] if r.get("proxy") else np.nan for r in mon]
        series.append(("Requests waiting in the proxy queue", t, np.array(qd, dtype=float), "requests"))
        held = [r.get("slot_tokens") for r in mon]
        if any(h is not None for h in held):
            series.append((f"KV tokens held by all slots, incl. idle cached ones (share of -c {cfg['ctx'] // 1024}k)", t,
                           np.array([h if h is not None else np.nan for h in held], dtype=float) / cfg["ctx"] * 100,
                           "% of budget"))
    proxy_path = os.path.join(d, "proxy.csv")
    if os.path.exists(proxy_path):
        grid, ratio = kv_demand_curve(pd.read_csv(proxy_path), t0, cfg["ctx"])
        if len(grid):
            series.append((f"KV demand of requests admitted to the server (share of -c {cfg['ctx'] // 1024}k; >100% = server must queue)",
                           grid, ratio * 100, "% of budget"))
    title = f"{plots.mix_kind(cfg['mix'])} mix, {cfg['mode']} KV, K={cfg['k']}"
    return series, title


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="results/summary")
    ap.add_argument("--warmup", type=float, default=60, help="seconds excluded at the start of each run")
    ap.add_argument("--min-completion", type=float, default=0.95,
                    help="best K must keep at least this completion rate")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dirs = sorted(discover(args.paths))
    if not dirs:
        sys.exit("no finished runs found (need config.json + meta.json + tasks.csv)")
    runs = pd.DataFrame([run_metrics(d, args.warmup) for d in dirs])
    runs.to_csv(os.path.join(args.out, "summary_runs.csv"), index=False)

    keys = ["mode", "mix", "k"]
    num_cols = [c for c in runs.columns if c not in keys + ["rep", "run_dir", "top_fail_reason", "arrival"]
                and pd.api.types.is_numeric_dtype(runs[c])]
    agg = runs.groupby(keys)[num_cols].agg(["mean", "std"])
    agg.columns = [c if s == "mean" else f"{c}_std" for c, s in agg.columns]
    summary = agg.reset_index()
    first_reason = runs.groupby(keys)["top_fail_reason"].first().reset_index()
    summary = summary.merge(first_reason, on=keys)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    best = []
    for (mode, mix), g in summary.groupby(["mode", "mix"]):
        g = g.sort_values("k")
        good = g[g["completion_rate"] >= args.min_completion]
        pick = (good if len(good) else g).sort_values(
            "tasks_per_min" if len(good) else "completion_rate", ascending=False).iloc[0]
        peak = g["tasks_per_min"].max()
        knee = g[g["tasks_per_min"] >= 0.95 * peak]["k"].min() if peak > 0 else np.nan
        best.append({"mode": mode, "mix": mix, "best_k": int(pick["k"]),
                     "tasks_per_min_at_best": round(pick["tasks_per_min"], 2),
                     "completion_rate_at_best": round(pick["completion_rate"], 3),
                     "smallest_k_within_5pct_of_peak_throughput": knee})
    best = pd.DataFrame(best)
    best.to_csv(os.path.join(args.out, "best_k.csv"), index=False)

    pct = lambda v: v * 100  # noqa: E731
    figs = [
        plots.plot_vs_k(summary, [
            ("tasks_per_min", "completed tasks / min", "(a) Agent task throughput"),
            ("tokens_per_s", "tokens / s (prompt + output)", "(b) Token throughput"),
        ], os.path.join(args.out, "fig_throughput.png")),
        plots.plot_vs_k(summary, [
            ("req_p95_s", "seconds", "(a) Per-request latency P95"),
            ("queue_p95_s", "seconds", "(b) Proxy queue wait P95"),
            ("task_p95_s", "seconds", "(c) Task completion time P95"),
        ], os.path.join(args.out, "fig_latency.png")),
        plots.plot_vs_k(summary, [
            ("completion_rate", "% of finished tasks", "(a) Task completion rate", pct),
            ("wasted_frac", "% of processed tokens", "(b) Work wasted on failed tasks", pct),
        ], os.path.join(args.out, "fig_failures.png")),
        plots.plot_vs_k(summary, [
            ("kv_demand_peak", "% of -c budget", "(a) Peak KV demand admitted to server", pct),
            ("kv_held_peak", "% of -c budget", "(b) Peak KV held by slots (/slots)", pct),
            ("gpu_mem_peak_gib", "GiB", "(c) Peak GPU memory used"),
        ], os.path.join(args.out, "fig_memory.png")),
    ]
    # timeline of the most stressed configuration (long mix, largest K, unified if present)
    cand = runs.copy()
    cand["_score"] = (cand["mix"].astype(str).str.contains("long").astype(int) * 10
                      + (cand["mode"] == "unified").astype(int) * 5 + cand["k"] / 100)
    d = cand.sort_values("_score", ascending=False).iloc[0]["run_dir"]
    series, title = timeline_for(d, args.warmup)
    if series:
        figs.append(plots.plot_timeline(series, title, os.path.join(args.out, "fig_timeline.png")))

    cols = ["mode", "mix", "k", "tasks_per_min", "completion_rate", "req_p95_s", "queue_p95_s",
            "task_p95_s", "kv_demand_peak", "wasted_frac"]
    show = summary[[c for c in cols if c in summary]].copy()
    for c in ("completion_rate", "kv_demand_peak", "wasted_frac"):
        if c in show:
            show[c] = (show[c] * 100).round(1)
    show = show.round(2)
    md = ["| " + " | ".join(show.columns) + " |", "|" + "---|" * len(show.columns)]
    for _, r in show.iterrows():
        md.append("| " + " | ".join(str(v) for v in r.values) + " |")
    md_txt = "\n".join(md)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("Rates and fractions in %. Latencies in seconds.\n\n" + md_txt + "\n\nBest K per mix:\n\n")
        try:
            f.write(best.to_markdown(index=False))
        except ImportError:  # to_markdown needs the optional 'tabulate' package
            f.write(best.to_string(index=False))
    print(md_txt)
    print("\nBest K per mix (completion rate >= %.0f%%):" % (args.min_completion * 100))
    print(best.to_string(index=False))
    print("\nFigures:\n  " + "\n  ".join(figs))


if __name__ == "__main__":
    main()
