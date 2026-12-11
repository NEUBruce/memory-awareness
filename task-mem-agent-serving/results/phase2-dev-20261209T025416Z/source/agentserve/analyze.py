"""Summarize REAL experiment JSONL; never fabricate missing success or memory data."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .common import read_jsonl


def percentile(values, p):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    x = (len(vals)-1) * p/100
    lo = int(x)
    hi = min(lo+1, len(vals)-1)
    weight = x-lo
    return vals[lo]*(1-weight)+vals[hi]*weight


def summarize(folder: Path):
    tasks = read_jsonl(folder / "tasks.jsonl")
    requests = read_jsonl(folder / "requests.jsonl")
    mem = read_jsonl(folder / "memory.jsonl")
    raw_tools = read_jsonl(folder / "tools.jsonl")
    tools = [t for t in raw_tools if t.get("phase") != "state_replay"]
    by_task = {}
    for r in requests:
        tid = r.get("task_instance_id")
        if tid and isinstance(r.get("prompt_tokens"), (int, float)):
            by_task.setdefault(tid, []).append(r)
    token_growth = []
    for traces in by_task.values():
        traces.sort(key=lambda r: (r.get("step_index") or 0, r.get("received_epoch") or 0))
        if len(traces) >= 2:
            token_growth.append(traces[-1]["prompt_tokens"] - traces[0]["prompt_tokens"])
    meta_path = folder / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    successes = [t for t in tasks if t.get("success") is True]
    scored = [t for t in tasks if t.get("scored") is True]
    completed = [t for t in tasks if t.get("status") == "exited"]
    durations = [t.get("task_wall_s") for t in tasks]
    sim_durations = [t.get("sim_duration_s") for t in tasks]
    starts = [t.get("arrival_epoch") for t in tasks if t.get("arrival_epoch") is not None]
    ends = [t.get("finished_epoch") for t in tasks if t.get("finished_epoch") is not None]
    elapsed_s = max(ends)-min(starts) if ends and starts else 0
    errors = [t for t in tasks if t.get("status") != "exited"]
    rss_values = [m["process_rss_bytes"] for m in mem if m.get("process_rss_bytes") is not None]
    uss_values = [m["process_uss_bytes"] for m in mem if m.get("process_uss_bytes") is not None]
    return {
        "run": folder.name, "K": meta.get("k"), "num_tasks": len(tasks),
        "exited_tasks": len(completed), "scored_tasks": len(scored),
        "successful_tasks": len(successes), "infra_errors_or_timeouts": len(errors),
        "success_rate_scored": len(successes)/len(scored) if scored else None,
        "success_rate_all_submitted": len(successes)/len(tasks) if tasks else None,
        "task_e2e_p50_s": percentile(durations, 50),
        "task_e2e_p95_s": percentile(durations, 95),
        "tau_sim_duration_p50_s": percentile(sim_durations, 50),
        "successful_e2e_p95_s": percentile((t.get("task_wall_s") for t in successes), 95),
        "request_count": len(requests),
        "tool_call_count": len(tools),
        "tool_record_count_raw": len(raw_tools),
        "tool_records_excluded_replay": len(raw_tools)-len(tools),
        "tool_count_scope": "phase_filtered" if raw_tools and all("phase" in t for t in raw_tools) else "raw_unclassified",
        "tool_wall_p95_s": percentile((r.get("tool_wall_s") for r in tools), 95),
        "prompt_length_p95_tokens": percentile((r.get("prompt_tokens") for r in requests), 95),
        "context_growth_median_tokens": percentile(token_growth, 50),
        "request_queue_p95_ms": percentile((r.get("queue_ms") for r in requests), 95),
        "request_latency_p95_ms": percentile((r.get("total_ms") for r in requests), 95),
        "input_tokens_total": sum(r.get("prompt_tokens") or 0 for r in requests),
        "output_tokens_total": sum(r.get("completion_tokens") or 0 for r in requests),
        "peak_process_rss_gib": max(rss_values)/2**30 if rss_values else None,
        "peak_process_uss_gib": max(uss_values)/2**30 if uss_values else None,
        "throughput_tasks_per_min": 60*len(completed)/elapsed_s if elapsed_s else None,
        "successful_goodput_per_min": 60*len(successes)/elapsed_s if elapsed_s else None,
        "observed_span_s": elapsed_s,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default="results/summary.csv")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    rows = [summarize(Path(s)) for s in a.runs]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    if a.plot:
        import matplotlib.pyplot as plt
        metrics = ["successful_goodput_per_min", "task_e2e_p95_s", "peak_process_rss_gib", "request_queue_p95_ms"]
        for metric in metrics:
            names = [str(row.get("K") or row["run"]) for row in rows]
            values = [row.get(metric) for row in rows]
            if all(v is None for v in values):
                continue
            fig, ax = plt.subplots(figsize=(6, 3.7))
            ax.bar(names, [float(v) if v is not None else 0 for v in values])
            ax.set_xlabel("Admission limit K")
            ax.set_ylabel(metric)
            ax.set_title(metric)
            fig.tight_layout()
            fig.savefig(out.parent / f"{metric}.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
