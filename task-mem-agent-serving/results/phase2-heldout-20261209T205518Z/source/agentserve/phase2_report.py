"""Rebuild Phase 2 paired outcome plots from completed online conditions."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import read_jsonl
from .phase2 import finished_rows, read_json, write_json


def label(policy):
    return f"K={policy['k']}" if policy["tokens"] is None else "Token budget"


def plot_outcomes(rows, out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained", sharex=True)
    names = [f"{r['scene']}\n{r['seed']} • {label(r['policy'])}" for r in rows]
    for ax, field, heading in (
        (axes[0], "observed_goodput", "Successful tasks per minute within observation window"),
        (axes[1], "capacity_http_errors", "Requests with shared KV capacity errors"),
    ):
        ax.bar(range(len(rows)), [r[field] for r in rows],
               color=["#175C6C" if r["policy"]["tokens"] else "#9C9D9E" for r in rows])
        ax.set_title(heading, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
    axes[-1].set_xticks(range(len(rows)), names, rotation=55, ha="right", fontsize=8)
    fig.savefig(out / "outcomes.png", dpi=150)
    plt.close(fig)


def plot_latency(rows, out):
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    groups = (("short", -.14, "#226D80"), ("long", .14, "#A45F26"))
    names = [f"{r['scene']}\n{r['seed']} • {label(r['policy'])}" for r in rows]
    for group, shift, color in groups:
        for metric, marker, caption in (("terminal_e2e_p50_s", "o", "P50"), ("terminal_e2e_p95_s", "x", "P95")):
            points = [(i + shift, r[group][metric]) for i, r in enumerate(rows) if r[group][metric] is not None]
            if points:
                ax.scatter(*zip(*points), marker=marker, color=color, label=f"{group.capitalize()} {caption}")
    ax.set_xticks(range(len(rows)), names, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Arrival to task termination (s)")
    ax.set_title("Task latency by preassigned action-count group", loc="left")
    ax.grid(axis="y", alpha=.25)
    if ax.collections:
        ax.legend()
    fig.savefig(out / "task-latency.png", dpi=150)
    plt.close(fig)


def plot_budget_timeline(out, row):
    conditions = out / row["condition"]
    trial = conditions / row["run"]
    samples = [s for s in read_jsonl(trial / "workers.jsonl") if "reserved_tokens" in s.get("gateway", {})]
    if not samples:
        return
    start = read_json(trial / "metadata.json")["start_epoch"]
    requests = read_jsonl(trial / "requests.jsonl")
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.plot([(s["epoch"] - start) / 60 for s in samples],
            [s["gateway"]["reserved_tokens"] for s in samples], label="Reserved (sampled)")
    ax.axhline(row["policy"]["tokens"], color="#777777", linestyle="--", label="Budget")
    errors = [(r["finished_epoch"] - start) / 60 for r in requests if r.get("error_category") == "kv_capacity"]
    if errors:
        ax.vlines(errors, 0, row["policy"]["tokens"], color="#B54933", alpha=.5, label="Capacity HTTP error")
    ax.set(xlabel="Minutes since first planned arrival", ylabel="Tokens", title=row["condition"])
    ax.legend()
    fig.savefig(out / "budget-timeline.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--selection", type=Path, help="Frozen dev selection for paired held-out comparison")
    args = parser.parse_args()
    rows = sorted(finished_rows(args.out), key=lambda r: (r["scene"], r["seed"], r["policy"]["name"]))
    if not rows:
        parser.error("No completed conditions")
    if read_json(args.out / "protocol.json")["stage"] == "heldout" and args.selection is None:
        parser.error("Held-out plots require the frozen dev selection")
    if args.selection:
        fixed_k = read_json(args.selection)["fixed_k"]
        blocks = defaultdict(dict)
        for row in rows:
            policy = row["policy"]
            if policy["tokens"] is not None or policy["k"] == fixed_k:
                blocks[row["scene"], row["seed"]]["budget" if policy["tokens"] else "fixed"] = row
        write_json(args.out / "paired-deltas.json", [
            {"scene": scene, "seed": seed, "fixed_k": fixed_k,
             **{metric: pair["budget"][metric] - pair["fixed"][metric]
                for metric in ("observed_goodput", "capacity_http_errors", "successful_tasks")}}
            for (scene, seed), pair in sorted(blocks.items()) if set(pair) == {"budget", "fixed"}
        ])
    plot_outcomes(rows, args.out)
    plot_latency(rows, args.out)
    budgets = [r for r in rows if r["policy"]["tokens"]]
    if budgets:
        plot_budget_timeline(args.out, max(budgets, key=lambda r: r.get("peak_reserved_sampled") or 0))


if __name__ == "__main__":
    main()
