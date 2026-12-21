"""Difficulty vs novelty (design notes section 9, item 1): agreement of the frozen learned gate by full-model confidence
band, and new-task agreement reweighted to the familiar mix of bands. A band is the full model's top probability:
below 0.6, 0.6 to 0.9, above 0.9. Also counts the new-task disagreements by task. Dev splits only.

Run from smoke/: uv run --project ext/kev --extra mlx python sims/confidence_bands.py
"""
import sys, json; sys.path.insert(0, "."); import numpy as np, torch, gate_rules as g

torch.manual_seed(0); gate = g.fit_gate(*g.load("train"))
tau = json.load(open("results/gate_rules.json"))["tuned_familiar_0.99"]["learned"]["setting"]
EDGES, NAMES = (0.6, 0.9), ("below 0.6", "0.6 to 0.9", "above 0.9")
out = {}
for split in ("familiar", "heldout"):
    arg, top = g.load(split)
    _, ok = g.exits(arg, g.rules(arg, top, gate)[("learned", tau)])
    band = np.digitize(top[:, -1], EDGES)
    out[split] = (band, ok)
    print(f"{split:8s} n {len(ok)}  agreement {ok.mean():.3f}  " + "  ".join(
        f"{NAMES[b]}: {int((band == b).sum())} at {ok[band == b].mean():.3f}" for b in range(3)))
(fb, _), (hb, hok) = out["familiar"], out["heldout"]
share = np.array([(fb == b).mean() for b in range(3)])
rew = sum(share[b] * hok[hb == b].mean() for b in range(3))
print(f"new tasks reweighted to the familiar band mix: {rew:.3f} (unweighted {hok.mean():.3f}, familiar {out['familiar'][1].mean():.3f})")

src = np.load("results/exit_heads_preds.npz")["heldout_src"]
bad = {t: int((~hok[src == t]).sum()) for t in sorted(set(src.tolist()))}
print(f"new-task disagreements by task ({int((~hok).sum())} in all, {sum(v > 0 for v in bad.values())} of {len(bad)} tasks): "
      + ", ".join(f"{t} {v}/{int((src == t).sum())}" for t, v in sorted(bad.items(), key=lambda kv: -kv[1]) if v))
