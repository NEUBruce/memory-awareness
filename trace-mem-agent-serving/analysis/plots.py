"""Figure helpers shared by e1_memory.py, build_dataset.py and analyze.py.

Static PNGs for the report. Categorical colors follow one fixed order (workload
mix: short, long, mixed); the two server layouts are told apart by line style
and marker shape as well as the legend, so nothing depends on color alone.
One y-axis per panel; different measures get separate panels.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
MIX_ORDER = ["short", "long", "mixed"]
MODE_STYLE = {"unified": {"linestyle": "-", "marker": "o"}, "static": {"linestyle": "--", "marker": "s"}}


def style():
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.markersize": 5.5, "legend.frameon": False,
        "legend.fontsize": 7.5, "figure.dpi": 150, "savefig.dpi": 220, "savefig.bbox": "tight",
        "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def mix_kind(mix):
    for p in ("dev_", "heldout_"):
        if mix.startswith(p):
            return mix[len(p):]
    return mix


def mix_color(mix):
    kind = mix_kind(mix)
    i = MIX_ORDER.index(kind) if kind in MIX_ORDER else len(MIX_ORDER)
    return SERIES[i % len(SERIES)]


# ----------------------------------------------------------------------------- E1
def plot_e1(csv_path, out_png):
    import pandas as pd
    style()
    df = pd.read_csv(csv_path)
    ok = df[df["status"].astype(str).str.startswith("ok")]
    if ok.empty:
        ok = df[df["gpu_kv_mib"] > 0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})

    uni = ok[ok["mode"] == "unified"] if (ok["mode"] == "unified").any() else ok
    np_ref = 4 if (uni["np"] == 4).any() else int(uni["np"].min())
    sub = uni[uni["np"] == np_ref].sort_values("ctx")
    x = np.arange(len(sub))
    bottom = np.zeros(len(sub))
    parts = [("gpu_model_mib", "Model weights"), ("gpu_kv_mib", "KV cache"), ("gpu_compute_mib", "Compute buffers")]
    for i, (col, label) in enumerate(parts):
        vals = sub[col].to_numpy(dtype=float) / 1024
        a.bar(x, vals, bottom=bottom, width=0.62, color=SERIES[i], edgecolor="white", linewidth=1.2, label=label)
        bottom += vals
    for xi, tot in zip(x, bottom):
        a.text(xi, tot + 0.25, f"{tot:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    a.set_xticks(x, [f"{int(c) // 1024}k" for c in sub["ctx"]])
    a.set_xlabel("KV budget  -c  (tokens)")
    a.set_ylabel("GPU memory at startup (GiB)")
    a.set_title(f"(a) Memory breakdown (-np {np_ref}, unified)")
    a.legend(loc="upper left")
    a.set_ylim(0, max(bottom) * 1.18 if len(bottom) else 1)

    c_ref = 32768 if (ok["ctx"] == 32768).any() else int(ok["ctx"].max())
    for i, mode in enumerate(["unified", "static"]):
        s = ok[(ok["mode"] == mode) & (ok["ctx"] == c_ref)].sort_values("np")
        if s.empty:
            continue
        y = s["n_ctx_per_request"].astype(float)
        fallback = c_ref if mode == "unified" else c_ref / s["np"].astype(float)
        y = y.where(y.notna() & (y > 0), fallback) / 1024
        b.plot(s["np"], y, color=SERIES[i], label=f"{mode} KV", **MODE_STYLE[mode])
        b.annotate(mode, (s["np"].iloc[-1], y.iloc[-1]), xytext=(5, 0), textcoords="offset points",
                   va="center", fontsize=7.5, color=INK2)
    b.set_xscale("log", base=2)
    b.set_xticks(sorted(ok["np"].unique()), [str(int(v)) for v in sorted(ok["np"].unique())])
    b.set_xlabel("slots  -np")
    b.set_ylabel("max tokens per request (k)")
    b.set_title(f"(b) Per-request context limit (-c {c_ref // 1024}k)")
    b.legend(loc="lower left")
    b.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


# ------------------------------------------------------------------------ dataset
def _ecdf(ax, values, color, label=None):
    v = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(v) + 1) / len(v)
    ax.step(v, y, where="post", color=color, label=label)


def plot_dataset(tasks, out_png):
    style()
    steps = [s for t in tasks for s in t["steps"]]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0))
    a, b, c, d = axes.ravel()

    _ecdf(a, [(s["prompt_tokens"] or 0) / 1000 for s in steps], SERIES[0])
    a.set_xlabel("prompt tokens per agent call (k)")
    a.set_ylabel("fraction of calls")
    a.set_title("(a) Input length per call")

    _ecdf(b, [max(1, s["completion_tokens"] or 1) for s in steps], SERIES[0])
    b.set_xscale("log")
    b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xlabel("output tokens per agent call (log)")
    b.set_ylabel("fraction of calls")
    b.set_title("(b) Output length per call")

    n = [t["n_steps"] for t in tasks]
    bins = np.arange(min(n), max(n) + 2) - 0.5
    c.hist(n, bins=bins, color=SERIES[0], edgecolor="white", linewidth=1.0)
    c.set_xlabel("agent LLM calls per task")
    c.set_ylabel("tasks")
    c.set_title("(c) Steps per task")

    for t in tasks:
        col = SERIES[0] if t.get("length_class") == "short" else SERIES[1]
        xs = [s["step"] for s in t["steps"]]
        ys = [(s["prompt_tokens"] or 0) / 1000 for s in t["steps"]]
        d.plot(xs, ys, color=col, linewidth=1.0, alpha=0.55)
    d.plot([], [], color=SERIES[0], label="short tasks")
    d.plot([], [], color=SERIES[1], label="long tasks")
    d.set_xlabel("step within task")
    d.set_ylabel("prompt tokens (k)")
    d.set_title("(d) Context growth per task")
    d.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


# -------------------------------------------------------------------------- sweep
def plot_vs_k(summary, panels, out_png, ncols=None):
    """summary: DataFrame with columns mode, mix, k and the metric columns (+ <metric>_std).

    panels: list of (column, y label, title[, transform])
    """
    style()
    ncols = ncols or len(panels)
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.7 * nrows), squeeze=False)
    series = summary[["mode", "mix"]].drop_duplicates().values.tolist()
    series.sort(key=lambda mm: (mm[0] != "unified", MIX_ORDER.index(mix_kind(mm[1])) if mix_kind(mm[1]) in MIX_ORDER else 9))
    ks = sorted(summary["k"].unique())
    for pi, panel in enumerate(panels):
        col, ylabel, title = panel[:3]
        f = panel[3] if len(panel) > 3 else (lambda v: v)
        ax = axes[pi // ncols][pi % ncols]
        if col not in summary or summary[col].isna().all():
            ax.text(0.5, 0.5, "not available\nin this run", ha="center", va="center",
                    transform=ax.transAxes, color=MUTED)
        for mode, mix in series:
            s = summary[(summary["mode"] == mode) & (summary["mix"] == mix)].sort_values("k")
            if col not in s or s[col].isna().all():
                continue
            y = f(s[col].astype(float))
            st = MODE_STYLE.get(mode, MODE_STYLE["unified"])
            label = f"{mix_kind(mix)} · {mode}" if len({m for m, _ in series}) > 1 else mix_kind(mix)
            ax.plot(s["k"], y, color=mix_color(mix), label=label, **st)
            std_col = col + "_std"
            if std_col in s and s[std_col].notna().any() and (s[std_col] > 0).any():
                sd = f(s[std_col].astype(float).fillna(0))
                ax.fill_between(s["k"], y - sd, y + sd, color=mix_color(mix), alpha=0.12, linewidth=0)
        if col.startswith("kv_"):
            ax.axhline(100, color=MUTED, linestyle=":", linewidth=1.2)
            ax.annotate("KV budget", (ks[0], 100), xytext=(2, 3), textcoords="offset points",
                        fontsize=7, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(int(k)) for k in ks])
        ax.set_xlabel("concurrency limit K")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    for pi in range(len(panels), nrows * ncols):
        axes[pi // ncols][pi % ncols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 6),
                   bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def plot_timeline(series, title, out_png):
    """series: list of (label, t_array_seconds, values, y label)."""
    style()
    fig, axes = plt.subplots(len(series), 1, figsize=(7.4, 1.55 * len(series) + 0.4), sharex=True, squeeze=False)
    for ax, (label, t, v, ylabel) in zip(axes[:, 0], series):
        ax.plot(t, v, color=SERIES[0], linewidth=1.4)
        ax.fill_between(t, 0, v, color=SERIES[0], alpha=0.12, linewidth=0)
        ax.set_ylabel(ylabel)
        ax.set_title(label, fontsize=8.5)
        vmax = np.nanmax(v) if len(v) and not np.all(np.isnan(v)) else 0
        ax.set_ylim(0, max(1.0, vmax * 1.12))
        if "%" in ylabel:
            ax.axhline(100, color=MUTED, linestyle=":", linewidth=1.2)
    axes[-1, 0].set_xlabel("time since run start (s)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p
