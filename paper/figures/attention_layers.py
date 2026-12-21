"""Figure: agreement with the full model after each layer, familiar and new tasks, at three sizes, with the full-attention
layers marked. Reads smoke/results/a100/kev-{0.8b,4b,9b}/attention_checks.json (sims/attention_checks.py) and writes
attention_layers.pdf and .png beside this file. Run from smoke/:
    uv run --project ext/kev python ../paper/figures/attention_layers.py
"""
import json, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
TAG = "" if os.environ.get("SPLIT", "heldout") == "heldout" else f"_{os.environ['SPLIT']}"   # SPLIT=test_new: the test split
RESULTS = HERE.parents[1] / "smoke" / "results" / "a100"
SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
COLOR = {"kev-0.8b": "#1f5fbf", "kev-4b": "#2a9d5c", "kev-9b": "#c0392b"}           # agreement_depth.py's colors
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6})

fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.8), sharey=True)
for ax, (tag, name) in zip(axes, SIZES.items()):
    d = json.loads((RESULTS / tag / f"attention_checks{TAG}.json").read_text())
    L, attn = d["layers"], d["attention_layers"]
    for l in attn[:-1]:
        ax.axvline(l, color="0.85", lw=2.2, zorder=0)
    x = range(1, L + 1)
    ax.plot(x, [100 * a for a in d["by_layer"]["familiar"]["agree"]], "--", lw=0.9, color=COLOR[tag], label="familiar")
    ax.plot(x, [100 * a for a in d["by_layer"]["new"]["agree"]], "-o", lw=1.1, ms=2, color=COLOR[tag], label="new tasks")
    ax.set_title(name, fontsize=7)
    ax.set_xlabel("Layer")
    ax.set_xlim(0.5, L + 0.5)
    ax.set_xticks(attn)
    ax.grid(axis="y", lw=0.3, alpha=0.5)
axes[0].set_ylabel("Agreement with full model (%)")
axes[0].legend(loc="lower right", frameon=False)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"attention_layers.{ext}", dpi=300 if ext == "png" else None)
print("wrote", HERE / "attention_layers.pdf")
