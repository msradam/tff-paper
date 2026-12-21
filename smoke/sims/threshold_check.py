"""Plain threshold and min-layer threshold rules re-tuned on the trained heads and on the raw readout.
Run from smoke/: uv run --project ext/kev --extra mlx python sims/threshold_check.py results/exit_heads_preds.npz"""
import itertools, numpy as np, sys
z = np.load(sys.argv[1]); L = 24
T_GRID = (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999)
def pt(arg, fire):
    fire = fire.copy(); fire[:, -1] = True; ex = fire.argmax(1)
    return float(((ex + 1) / L).mean()), float((arg[np.arange(len(arg)), ex] == arg[:, -1]).mean())
layer = np.arange(1, L + 1)[None]
for method in ("b2", "trained"):
    res = {}
    for s in ("familiar", "heldout"):
        arg, top = z[f"{s}_{method}_arg"], z[f"{s}_{method}_top"]
        res[s] = {}
        for t, m in itertools.product(T_GRID, range(1, 21)):
            res[s][(t, m)] = pt(arg, (top >= t) & (layer >= m))
        for t in T_GRID:  # pure threshold, no min layer
            res[s][(t, 0)] = pt(arg, top >= t)
    for target in (0.98, 0.99):
        ok = [(d, k) for k, (d, a) in res["familiar"].items() if a >= target and k[1] >= 1]
        d, k = min(ok); print(method, target, "thr+minlayer", k, "fam", res["familiar"][k], "held", res["heldout"][k])
        ok = [(d, k) for k, (d, a) in res["familiar"].items() if a >= target and k[1] == 0]
        if ok: d, k = min(ok); print(method, target, "pure thr", k, "fam", res["familiar"][k], "held", res["heldout"][k])
        else: print(method, target, "pure thr: none reaches target")
    print(method, "familiar n", len(z[f"familiar_{method}_arg"]), "heldout n", len(z[f"heldout_{method}_arg"]))
print(sorted(set(z["familiar_src"].tolist()))[:20])
