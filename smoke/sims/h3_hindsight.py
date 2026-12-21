"""Hindsight bound for the label-budget figure: each task's best gate threshold chosen with every dev label, against one global
threshold, as agreement over mean depth. Same computation as sims/h3_oracle.py, for all 11 new tasks and for the six tasks with at
least 80 questions (the tasks the 50-label budget can use). In sample, so optimistic.

Run from smoke/:
    uv run --project ext/kev --extra mlx python sims/h3_hindsight.py > results/h3/hindsight.out
Writes results/h3/hindsight.npz: for each task set, the oracle frontier (depth, agreement) and the global gate's (depth, agreement)
curve over the fine grid, so the figure can read the bound at any depth.
EXIT_OUT picks another model's folder, as for gate_rules.py. The four depths printed are the Kev-0.8B arms' depths; for
another size read the bound at its arms' depths from the npz.
"""
import sys; sys.argv = ["x", "20", "1"]
exec(open(sys.path[0] + "/h3_pilot.py").read().split("WS = tuple(")[0])   # reuse the pilot's setup only

out = {}
for label, tasks in (("all", TASKS), ("six", [t for t in TASKS if len(TIDX[t]) >= 80])):
    m = np.concatenate([TIDX[t] for t in tasks]); n = len(m)
    A = np.array([OG[TIDX[t], :, 0].sum(0) for t in tasks]); D = np.array([OG[TIDX[t], :, 1].sum(0) for t in tasks])
    pts = []
    for mu in np.r_[0, np.logspace(-3, 3, 4000)]:
        j = (A - mu * D).argmax(1); pts.append((D[np.arange(len(tasks)), j].sum() / n, A[np.arange(len(tasks)), j].sum() / n))
    pts = np.array(sorted(set(pts))); gd, ga = OG[m, :, 1].mean(0), OG[m, :, 0].mean(0)
    out[f"oracle_{label}"] = pts; out[f"global_{label}"] = np.stack([gd, ga], 1)
    print(f"{label}: {n} questions, {len(tasks)} tasks")
    for d in (0.652, 0.665, 0.669, 0.714):
        g_, o_ = np.interp(d, gd, ga), np.interp(d, pts[:, 0], pts[:, 1])
        print(f"  depth {d:.3f}: one global threshold {g_:.4f}, each task's best threshold {o_:.4f}, gain {100 * (o_ - g_):.2f} pp")
np.savez_compressed(f"{OUT}/h3/hindsight{g.TAG}.npz", **out)
