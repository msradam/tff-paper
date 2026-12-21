"""Label budget: how much of the hindsight bound the quick fix, the gate refit and head adaptation recover with 10, 20 and 50 labeled questions
per task, on the six new tasks with at least 80 questions (the same tasks at every budget), at three model sizes. Reads the saved outputs of
smoke/sims/h3_refit.py and smoke/sims/h4_head_adapt.py (200 draws each, the same draws) and smoke/sims/h3_hindsight.py;
writes no results. The hindsight bound covers per-task gate thresholds only, not head adaptation.

Solid markers: mean agreement gain over the shared setting at the same depth, with the 5th to 95th percentile over draws.
Hollow markers: the worst task's mean gain (descriptive). Dashed line: the hindsight bound, each task's best threshold chosen
with every label, in sample, read at the same depth as the methods.

Run from smoke/:
    uv run --project ext/kev --extra mlx python ../paper/figures/label_budget.py
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A100 = Path(__file__).resolve().parents[2] / "smoke" / "results" / "a100"   # the GPU runs, one folder per size
SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
HERE = Path(__file__).parent
BUDGETS = (10, 20, 50)
GRID = os.environ.get("GRID", "_w3-10-30")  # the decided w grid; GRID= for the widened {1, 3, 10, 30}
TAG = "" if os.environ.get("SPLIT", "heldout") == "heldout" else f"_{os.environ['SPLIT']}"   # SPLIT=test_new: the test split
ARMS = {"H2": ("Quick fix", "#d9822b", "s", -1.0), "refit_LOTO": ("Gate refit", "#1f5fbf", "o", 0.0),
        "heads_LOTO": ("Head retraining", "#2a9d5c", "D", 1.0)}


def load(tag):
    """-> {(arm, budget): mean gain, 5th and 95th percentile over draws, worst task, hindsight bound}; prints one line each."""
    H3, H4 = A100 / tag / "h3", A100 / tag / "h4"
    hs = np.load(H3 / f"hindsight{TAG}.npz")
    bound = lambda d: np.interp(d, *hs["oracle_six"].T) - np.interp(d, *hs["global_six"].T)
    stats = {}
    for n in BUDGETS:
        for key in ARMS:
            z = np.load(H4 / f"head_adapt_n{n}_six{TAG}.npz" if key == "heads_LOTO" else H3 / f"refit_n{n}_six{GRID}{TAG}.npz")
            tasks, ns, a, g = list(z["tasks"]), z["n_scored"], z[f"arm_{key}"], z[f"global_{key}"]
            gain = 100 * (a[..., 0].sum(1) - g[..., 0].sum(1)) / ns.sum(1)                  # pp, per draw
            depth = (a[..., 1].sum(1) / ns.sum(1)).mean()
            per_task = (100 * (a[..., 0] - g[..., 0]) / ns).mean(0)                          # pp, mean over draws
            w = int(per_task.argmin())
            s = stats[key, n] = dict(mean=gain.mean(), lo=np.percentile(gain, 5), hi=np.percentile(gain, 95), depth=depth,
                                     worst=per_task[w], worst_task=tasks[w], bound=100 * bound(depth), win=(gain > 1e-9).mean())
            print(f"{tag:8s} {ARMS[key][0]:15s} n={n:2d}: depth {depth:.3f}  gain {s['mean']:+.2f} pp (5th {s['lo']:+.2f}, 95th {s['hi']:+.2f}, "
                  f"wins {s['win']:.0%})  hindsight bound {s['bound']:.2f} pp  worst task {s['worst_task']} {s['worst']:+.2f} pp")
    return stats


# Drawn at print size: the figure is the full 5.5 in text width, one panel per size, each with its own vertical scale
# (the gains differ fivefold between sizes).
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig, axes = plt.subplots(1, len(SIZES), figsize=(5.5, 2.2))
for ax, (tag, title) in zip(axes, SIZES.items()):
    stats = load(tag)
    b = [np.mean([stats[k, n]["bound"] for k in ("H2", "refit_LOTO")]) for n in BUDGETS]
    ax.plot(BUDGETS, b, "--", color="black", lw=1.2, label="Hindsight bound (per-task setting)")
    ax.axhline(0, color="#888888", lw=0.8)
    ax.axhline(0.5, color="#c0392b", lw=0.8, ls=":", label="0.5-point margin")
    for key, (name, color, marker, dx) in ARMS.items():
        x = np.array(BUDGETS) + dx * 0.04 * np.array(BUDGETS)
        m = np.array([stats[key, n]["mean"] for n in BUDGETS])
        ax.errorbar(x, m, yerr=[m - [stats[key, n]["lo"] for n in BUDGETS], [stats[key, n]["hi"] for n in BUDGETS] - m],
                    fmt="-" + marker, ms=3.5, lw=1.1, capsize=2, color=color, label=name)
        ax.plot(x, [stats[key, n]["worst"] for n in BUDGETS], ":" + marker, ms=3.5, lw=0.8, mfc="none", color=color)
    ax.plot([], [], "s:", mfc="none", color="#555555", ms=4, lw=1, label="Worst task (hollow)")
    ax.set_xscale("log"); ax.set_xticks(BUDGETS); ax.set_xticklabels([str(n) for n in BUDGETS]); ax.minorticks_off()
    ax.set_title(title, fontsize=7.5); ax.grid(alpha=0.3, lw=0.5)
axes[1].set_xlabel("Full-model answers per task")
axes[0].set_ylabel("Gain over the matched-depth\nbaseline (points)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=False, columnspacing=1.0, handletextpad=0.4)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"label_budget.{ext}", dpi=200, bbox_inches="tight")
print("wrote", HERE / "label_budget.pdf")
