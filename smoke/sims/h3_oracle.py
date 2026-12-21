"""Run from smoke/: uv run --project ext/kev --extra mlx python sims/h3_oracle.py > results/h3/oracle.out

Headroom: per-task tau chosen with every dev label (oracle) vs one global tau, at equal pooled depth on all 764."""
import sys; sys.argv = ["x", "20", "1"]
exec(open(sys.path[0] + "/h3_pilot.py").read().split("WS = tuple(")[0])   # reuse the pilot's setup only
A = np.array([OG[TIDX[t], :, 0].sum(0) for t in TASKS]); D = np.array([OG[TIDX[t], :, 1].sum(0) for t in TASKS])
pts = []
for mu in np.r_[0, np.logspace(-3, 3, 4000)]:
    j = (A - mu * D).argmax(1); pts.append((D[np.arange(len(TASKS)), j].sum() / Q, A[np.arange(len(TASKS)), j].sum() / Q))
pts = np.array(sorted(set(pts))); gd, ga = OG[:, :, 1].mean(0), OG[:, :, 0].mean(0)
for d in (0.652, 0.665, 0.669, 0.714):
    print(f"depth {d:.3f}: agreement with one global threshold {np.interp(d, gd, ga):.4f}, with each task's best threshold (oracle) {np.interp(d, pts[:, 0], pts[:, 1]):.4f}")
