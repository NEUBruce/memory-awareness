"""Build the final report's three vector figures from frozen summaries."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
TASK = ROOT / "task-mem-agent-serving/results"
PALETTE = {"fifo-k8": "#666666", "fifo-k16": "#a35921", "budget-g2500-m10": "#206879"}
HATCHES = ("//", "..", "")
LABELS = ("FIFO-8", "FIFO-16", "Budget")


def configure():
    font = os.environ.get("REPORT_CJK_FONT")
    if font:
        fontManager.addfont(font)
        cjk = FontProperties(fname=font).get_name()
    else:
        cjk = "Noto Serif CJK SC"
    plt.rcParams.update({
        "font.family": [cjk, "DejaVu Serif"], "font.size": 8.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 9, "legend.fontsize": 8,
        "pdf.fonttype": 3, "axes.unicode_minus": False,
    })
    OUT.mkdir(exist_ok=True)


def save(fig, filename):
    fig.savefig(OUT / filename)
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(3.34, 1.37), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for center, text, fill in (
        ((.17, .68), "Agent\n步骤调用", "#e8e8e8"),
        ((.50, .68), "FIFO 网关\n估算与准入", "#d5e9ed"),
        ((.83, .68), "llama.cpp\n共享 KV 池", "#e8e8e8"),
    ):
        x, y = center
        ax.add_patch(FancyBboxPatch((x - .136, y - .168), .272, .336, boxstyle="round,pad=0.01",
                                    linewidth=.7, edgecolor="#526067", facecolor=fill))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.8)
    for x in (.31, .64):
        ax.annotate("", (x + .045, .68), (x, .68), arrowprops={"arrowstyle": "->", "lw": .9})
    ax.text(.50, .24, "回放组合策略按任务绑定 slot、保留并回收历史", ha="center", color="#334e56")
    ax.text(.50, .08, "在线路径保留原有工具、用户模拟器与评分", ha="center", color="#334e56")
    save(fig, "architecture.pdf")


def replay_figure():
    with (ROOT / "trace-mem-agent-serving/results/phase2_replay/summary.csv").open() as source:
        replay = {(r["scene"], int(r["seed"]), r["group"]): r for r in csv.DictReader(source)}
    cases = (("long", 0), ("mixed", 0), ("mixed", 1))
    x = np.arange(len(cases))
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.34), layout="constrained")
    for idx, (policy, label, color) in enumerate((("B", "FIFO-4", "#a35921"),
                                                ("C", "Budget", "#558090"),
                                                ("D", "Budget+Slot", "#206879"))):
        records = [replay[(scene, seed, policy)] for scene, seed in cases]
        bars = left.bar(x + (idx - 1) * .24, [float(r["completion_pct"]) for r in records], .23,
                        label=label, color=color, hatch=HATCHES[idx], edgecolor="white")
        left.bar_label(bars, [f"{r['ok']}/{r['planned']}" for r in records], padding=1, fontsize=7.0)
    left.set(title="(a) 同一并发上限下的完整任务", ylabel="完成率 (%)", ylim=(0, 126),
             xticks=x, xticklabels=("长任务", "混合 0", "混合 1"))
    left.set_yticks([0, 25, 50, 75, 100])
    left.legend(loc="upper center", ncols=3, handlelength=.8, columnspacing=.55, frameon=False)
    mixed = (("mixed", 0), ("mixed", 1))
    for idx, (policy, label, color) in enumerate((("A", "FIFO-1", "#666666"),
                                                ("D", "Budget+Slot", "#206879"))):
        ys = [float(replay[(scene, seed, policy)]["fresh_per_step"]) for scene, seed in mixed]
        bars = right.bar(np.arange(2) + (idx - .5) * .33, ys, .30, label=label, color=color,
                         hatch="//" if not idx else None, edgecolor="white")
        right.bar_label(bars, [f"{y:,.0f}" for y in ys], padding=2, fontsize=8)
    right.set(title="(b) 混合负载均完成 25/25", ylabel="每步新计算的 token", ylim=(0, 4900),
              xticks=[0, 1], xticklabels=("混合 0", "混合 1"))
    right.legend(loc="upper center", ncols=2, frameon=False, handlelength=1)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.20)
    save(fig, "replay.pdf")


def online_figure():
    stress = json.loads((TASK / "phase2-stress-20261210T100347Z/summary.json").read_text())
    stress = {r["policy"]["name"]: r for r in stress}
    with (TASK / "phase2-heldout-report-summary.csv").open() as source:
        paired = {(r["batch"], r["policy"]): r for r in csv.DictReader(source) if r["scene"] == "near-mixed"}
    keys = list(PALETTE)
    fig, axs = plt.subplots(2, 2, figsize=(7, 3.68), layout="constrained")
    a, b, c, d = axs.ravel()
    x = np.arange(3)
    for i, policy in enumerate(keys):
        row = stress[policy]
        bar = a.bar(i, row["capacity_events"], .63, color=PALETTE[policy], edgecolor="white", hatch=HATCHES[i])
        a.bar_label(bar, [str(row["capacity_events"])], padding=1)
        a.text(i, 9.6, f"HTTP {row['capacity_http_errors']}", ha="center", fontsize=7.3)
    a.set(title="(a) 压力诊断的 KV 分配失败", ylabel="后端事件数", ylim=(0, 10.6),
          xticks=x, xticklabels=LABELS)
    for i, (key, label, color) in enumerate((("scored_tasks", "有效评分", "#aabcc1"),
                                            ("successful_tasks", "任务成功", "#206879"))):
        bars = b.bar(x + (i - .5) * .30, [stress[p][key] for p in keys], .28, label=label, color=color,
                     edgecolor="white", hatch="//" if not i else None)
        b.bar_label(bars, padding=1, fontsize=7.1)
    b.set(title="(b) 压力诊断的任务结果", ylabel="任务数 / 24", ylim=(0, 32),
          xticks=x, xticklabels=LABELS, yticks=(0, 12, 24))
    b.legend(loc="upper center", ncols=2, frameon=False)
    for i, policy in enumerate(keys):
        points = [paired[batch, policy] for batch in ("401-repeat", "402")]
        offset = (i - 1) * .24
        bars = c.bar(np.arange(2) + offset, [int(r["on_time_successes"]) for r in points], .23,
                     label=LABELS[i], color=PALETTE[policy], edgecolor="white", hatch=HATCHES[i])
        c.bar_label(bars, padding=1, fontsize=7.1)
        d.plot(np.arange(2) + offset, [float(r["task_e2e_p95_s"])/60 for r in points], linestyle="none",
               marker=("o", "s", "^")[i], color=PALETTE[policy], markersize=5.3)
    for ax in (c, d):
        ax.set(xticks=[0, 1], xticklabels=("401", "402"))
    c.set(title="(c) Held-out 近饱和混合", ylabel="成功任务 / 12", ylim=(0, 13.6), yticks=(0, 4, 8, 12))
    c.legend(loc="upper center", ncols=3, columnspacing=.55, handlelength=.8, frameon=False)
    d.set(title="(d) 同两组的任务尾延迟", ylabel="E2E P95 (分钟)", ylim=(0, 20))
    for ax in axs.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.20)
    save(fig, "online.pdf")


if __name__ == "__main__":
    configure()
    architecture()
    replay_figure()
    online_figure()
