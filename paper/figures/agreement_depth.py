"""Agreement against depth on the new tasks (transfer-v4 dev) at three model sizes: the learned gate over its setting,
the fixed exit layers, and the gate at its default setting and at its strict setting (0.995). Writes no results.

Two steps, because fitting the gate belongs on the machine that made the run and drawing does not:
    EXIT_OUT=results/a100/kev-4b hpc/run.sh python ../paper/figures/agreement_depth.py --dump   # from smoke/, once per size
    uv run --project ext/kev python ../paper/figures/agreement_depth.py                          # draws from the three dumps
"""
import json, os, sys
from pathlib import Path

SMOKE = Path(__file__).resolve().parents[2] / "smoke"
HERE = Path(__file__).parent
SPLIT = os.environ.get("SPLIT", "heldout")            # the new-task split; "test_new" after the freeze (both steps)
TAG = "" if SPLIT == "heldout" else f"_{SPLIT}"
SIZES = {"kev-0.8b": ("Kev-0.8B", "#1f5fbf"), "kev-4b": ("Kev-4B", "#2a9d5c"), "kev-9b": ("Kev-9B", "#c0392b")}

if "--dump" in sys.argv:
    import torch
    sys.path.insert(0, str(SMOKE))
    import gate_rules as g
    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    arg, top = g.load(SPLIT)
    pts = {k: g.point(arg, f) for k, f in g.rules(arg, top, gate).items()}
    saved = json.loads((g.OUT / "gate_rules.json").read_text())["tuned_familiar_0.99"]
    rc = json.loads((g.OUT / "entropy_cutoffs.json").read_text())["cutoffs"]["learned"]["crc"]
    out = {"layers": int(arg.shape[1]),
           "fixed": sorted([float(d), float(a)] for (f, _), (d, a) in pts.items() if f == "fixed"),
           "learned": sorted([float(d), float(a)] for (f, _), (d, a) in pts.items() if f == "learned"),
           "gate_default": [float(x) for x in pts["learned", saved["learned"]["setting"]]], "fixed_default": [float(x) for x in pts["fixed", saved["fixed"]["setting"]]],
           "gate_risk_control": [float(x) for x in g.point(arg, gate(arg, top) >= rc["setting"])]}
    # The kept grid's two strictest settings are 0.98 and 0.995, and nothing lies between them. A dense sweep of the
    # same fitted gate fills that stretch, so the gate can be read at any depth: [setting, depth, agreement on new tasks,
    # depth, agreement on the familiar tuning examples]. It picks nothing; the kept settings stay as they are.
    import numpy as np
    fine = np.unique(np.concatenate([np.linspace(0.5, 0.98, 49), 1 - np.geomspace(0.02, 1e-4, 60)]))
    score, (farg, ftop) = gate(arg, top), g.load("familiar")
    fscore = gate(farg, ftop)
    out["learned_dense"] = [[float(t), *g.point(arg, score >= t), *g.point(farg, fscore >= t)] for t in fine]
    (g.OUT / f"agreement_depth{TAG}.json").write_text(json.dumps(out, indent=1))
    print("wrote", g.OUT / f"agreement_depth{TAG}.json", "gate default", out["gate_default"], "risk control", out["gate_risk_control"])
    sys.exit()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

# Drawn at print size: the panel is 0.49 of a 5.5 in text width, beside latency_agreement.py's.
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6})
fig, ax = plt.subplots(figsize=(2.7, 2.0))
for tag, (name, color) in SIZES.items():
    d = json.loads((SMOKE / "results" / "a100" / tag / f"agreement_depth{TAG}.json").read_text())
    ax.plot(*zip(*d["fixed"]), ":", lw=1.0, color=color)
    ax.plot(*zip(*sorted((r[1], r[2]) for r in d["learned_dense"])), "-", lw=1.1, color=color)
    ax.plot(*d["gate_default"], "o", ms=4.5, color=color, mec="black", mew=0.4, zorder=5)
    ax.plot(*d["fixed_default"], "s", ms=4, color=color, mec="black", mew=0.4, zorder=5)
    ax.plot(*d["gate_risk_control"], "D", ms=4, mfc="white", mec=color, mew=1, zorder=5)
ax.plot(1.0, 1.0, "*", ms=8, color="black", zorder=6)                       # the full model
ax.axhline(0.99, color="#555555", lw=0.7, ls=":", zorder=1); ax.text(0.36, 0.986, "99%", ha="left", va="top", fontsize=5.5, color="#555555")
key = [Line2D([], [], color=c, lw=1.4, label=n) for n, c in SIZES.values()] + [
    Line2D([], [], color="#555555", lw=1.1, label="gate over its setting"), Line2D([], [], color="#555555", lw=1.0, ls=":", label="fixed exit layers"),
    Line2D([], [], color="#555555", marker="o", ls="", ms=4, mec="black", mew=0.4, label="gate, default"),
    Line2D([], [], color="#555555", marker="s", ls="", ms=4, mec="black", mew=0.4, label="fixed layer, default"),
    Line2D([], [], color="#555555", marker="D", ls="", ms=4, mfc="white", mew=1, label="gate, strict setting")]
ax.legend(handles=key, loc="lower right", frameon=False, handlelength=1.6, labelspacing=0.25, borderaxespad=0.2)
ax.set_xlabel("Depth (% of the layers run)")
ax.set_ylabel("Agreement with the full model (%)")
for axis in (ax.xaxis, ax.yaxis): axis.set_major_formatter(PercentFormatter(1, decimals=0))   # ticks fall on whole percents
ax.set_xlim(0.35, 1.01); ax.set_ylim(0.70, 1.005)
ax.grid(alpha=0.3, lw=0.5)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"agreement_depth.{ext}", dpi=200)
print("wrote", HERE / "agreement_depth.pdf")
