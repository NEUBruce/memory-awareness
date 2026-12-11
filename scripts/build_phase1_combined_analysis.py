#!/usr/bin/env python3
"""Offline replay tables/curves for the combined Phase 1 report (no model/API).

Run from any directory: python scripts/build_phase1_combined_analysis.py
All window metrics use completion timestamps in [t0+60, t0+360].
Whole-run fields explicitly include drain records; cancelled tasks are separate.
"""

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "trace-mem-agent-serving/results"
OUT = ROOT / "reports/phase1"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else 0.0


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p / 100
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def summarize(directory):
    cfg = json.loads((directory / "config.json").read_text())
    meta = json.loads((directory / "meta.json").read_text())
    start, end = meta["t0"] + 60, meta["t0"] + 360
    if meta["t_stop"] < end - 0.01:
        raise ValueError(f"Incomplete measurement window: {directory}")
    tasks = read_csv(directory / "tasks.csv")
    requests = read_csv(directory / "requests_client.csv")
    proxy = read_csv(directory / "proxy.csv")
    finished = [r for r in tasks if r["status"] in ("ok", "failed", "timeout")]
    window = [r for r in finished if start <= number(r, "t_end") <= end]
    ok = [r for r in window if r["status"] == "ok"]
    req_window = [r for r in requests if start <= number(r, "t_recv") <= end]
    req_ok = [r for r in req_window if r["status"] == "200"]
    proxy_ok = [r for r in proxy if r["status"] == "200" and start <= number(r, "t_done") <= end]
    all_proxy = [r for r in proxy if start <= number(r, "t_done") <= end]
    prompt = sum(number(r, "prompt_tokens") for r in proxy_ok)
    work = sum(number(r, "tokens_done") for r in finished)
    return {
        "run_dir": str(directory.relative_to(ROOT)),
        "experiment": directory.relative_to(RESULTS).parts[0],
        "mix": cfg["mix"], "K": cfg["k"], "S": cfg["np"],
        "mode": cfg["mode"], "tool_delay_s": cfg["tool_delay"],
        "cache_prompt": cfg["cache_prompt"], "window_start_s": 60,
        "window_end_s": 360, "ok_window": len(ok),
        "failed_window": sum(r["status"] == "failed" for r in window),
        "timeout_window": sum(r["status"] == "timeout" for r in window),
        "completion_rate_window": len(ok) / len(window) if window else None,
        "tasks_per_min_window": len(ok) / 5,
        "task_p50_s_window_ok": percentile([number(r, "duration_s") for r in ok], 50),
        "task_p95_s_window_ok": percentile([number(r, "duration_s") for r in ok], 95),
        "request_p95_s_window_ok": percentile([number(r, "latency_s") for r in req_ok], 95),
        "queue_p95_s_window_all": percentile([number(r, "queue_s") for r in all_proxy], 95),
        "tokens_per_s_window_ok": sum(number(r, "prompt_tokens") + number(r, "completion_tokens") for r in req_ok) / 300,
        "request_attempts_window": len(req_window),
        "request_errors_window": sum(r["status"] != "200" for r in req_window),
        "cache_fraction_window_ok": sum(number(r, "cache_n") for r in proxy_ok) / prompt if prompt else None,
        "wasted_fraction_whole_run": sum(number(r, "wasted_tokens") for r in finished) / work if work else None,
        "cancelled_whole_run": sum(r["status"] == "cancelled" for r in tasks),
        "task_records_whole_run": len(tasks),
    }


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    panels = [
        ("tasks_per_min_window", "Completed replay tasks / min", 1),
        ("completion_rate_window", "Replay completion (%)", 100),
        ("queue_p95_s_window_all", "Gateway queue P95 (s; all HTTP statuses)", 1),
        ("task_p95_s_window_ok", "Task P95 (s; completed tasks only)", 1),
    ]
    for ax, (key, title, scale) in zip(axes.flat, panels):
        for mix in ("dev_short", "dev_long", "dev_mixed"):
            group = sorted([r for r in rows if r["experiment"] == "e3_main" and r["mix"] == mix], key=lambda r: r["K"])
            ax.plot([r["K"] for r in group], [r[key] * scale if r[key] is not None else float("nan") for r in group], marker="o", label=mix.removeprefix("dev_"))
        ax.set(title=title, xlabel="K", xticks=[1, 2, 4, 8])
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle("Replay E3: common 60-360 s window; N=12, S=16, KV=32768 tokens")
    fig.savefig(OUT / "replay-curves.png", dpi=180)
    fig.savefig(OUT / "replay-curves.pdf")
    plt.close(fig)


def main():
    rows = [summarize(path.parent) for exp in ("e3_main", "e4_tool0", "e4_tool2", "e5_nocache", "e6_static") for path in sorted((RESULTS / exp).glob("*/k*/config.json"))]
    if len(rows) != 22:
        raise ValueError(f"Expected 22 replay conditions, found {len(rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "replay-window-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "replay-window-summary.json").write_text(json.dumps({
        "scope": "Offline derivation from existing raw CSVs; no new experiments",
        "window": "Completion timestamps in [t0+60, t0+360]; 300 seconds",
        "task_latency": "Only ok tasks ending in the window, including any pre-window lifetime",
        "completion": "ok / (ok + failed + timeout) ending in window; cancelled excluded and reported separately",
        "wasted_work": "Whole-run including drain; usage-based tokens, not wall-clock or physical compute",
        "rows": rows,
    }, ensure_ascii=False, indent=2) + "\n")
    plot(rows)
    for r in rows:
        print(r["experiment"], r["mix"], r["K"], r["ok_window"], r["failed_window"], r["timeout_window"],
              round(r["tasks_per_min_window"], 2),
              round(r["queue_p95_s_window_all"], 2) if r["queue_p95_s_window_all"] is not None else None,
              round(r["task_p95_s_window_ok"], 2) if r["task_p95_s_window_ok"] is not None else None)


if __name__ == "__main__":
    main()
