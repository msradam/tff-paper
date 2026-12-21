# Frozen rules swept over their global settings on transfer-v4 dev: agreement at mean depth matched to deepen-only re-tuning.
# EXIT_OUT picks another model's folder, as for gate_rules.py.
import sys, json; sys.path.insert(0, "."); import numpy as np, torch, gate_rules as g
torch.manual_seed(0); gate = g.fit_gate(*g.load("train"))
arg, top = g.load(g.SPLIT); fires = g.rules(arg, top, gate); L = arg.shape[1]
pts = {k: g.point(arg, f) if hasattr(g, "point") else None for k, f in fires.items()}
if any(v is None for v in pts.values()):
    pts = {k: (lambda e: (((e[0] + 1) / L).mean(), e[1].mean()))(g.exits(arg, f)) for k, f in fires.items()}
targets = json.load(open(g.OUT / f"retune_deepen{g.TAG}.json"))   # deepen-only depths; run sims/retune_deepen.py first
for fam, d in targets.items():
    cand = [(abs(dep - d), dep, a, k[1]) for k, (dep, a) in pts.items() if k[0] == fam and dep <= d + 0.01]
    best = max((c for c in cand), key=lambda c: c[2]) if cand else None
    print(f"{fam:10s} deepen-only depth {d:.3f} | best frozen {fam} at depth <= {d + 0.01:.3f}: depth {best[1]:.3f} agree {best[2]:.3f} setting {best[3]}")
d = targets["learned"]
print(f"best frozen rule of any family at depth <= {d + 0.01:.3f}:", round(max(a for (f, s), (dep, a) in pts.items() if dep <= d + 0.01), 3))
