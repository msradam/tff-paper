"""Pooled exit heads on a task they never saw: the check behind the conclusion's advice to retrain the heads from time to time.

sims/h4_baselines.py's "pooled heads LOTO" retrains the 23 exit heads once per draw on all 11 new tasks' labeled questions, so
every scored task's own labels were in the retraining. Here, for each task t0 and draw, the heads are retrained on the other ten
tasks' labeled questions only, with h4's adapt() (same loss, lr, steps and pulls), and applied to t0's scored questions. t0's
setting is chosen by h4's rule on the other ten tasks' scored questions, read out with those same heads. So neither t0's labels
nor its scores reach its own heads or its setting: t0 is a task that arrived after the retraining.

Same draws and scored questions as h4 and h4_baselines (random.Random(0), by group), frozen gate at tau 0.98, and the gain is over
the global gate on the global heads at the same pooled depth (matched()), so it reads directly against h4's heads LOTO (+0.72 at
n = 20) and h4_baselines' pooled heads LOTO (+0.63).

No timing: any machine with the cache runs it, on the CPU or, with H4_DEVICE=cuda, on a GPU (hpc/adapt.sbatch). Needs
results/cache/heldout.npz (not in git; about a minute to build):
    uv run --project ext/kev --extra mlx python exit_heads.py --cache heldout
Run from smoke/ after h4_head_adapt.py and h4_baselines.py have written their npz for the same N (both are in git for N = 20):
    uv run --project ext/kev --extra mlx python sims/h4_pooled_leftout.py 20 200 > results/h4/pooled_leftout_n20.out
Eleven retrainings per draw; the first draw's time is printed to stderr, so a short run (R = 5) gives the total for R = 200.
Writes results/h4/pooled_leftout_n{N}.npz: per-draw, per-task sums on the scored questions (agree, depth, correct) for the arm and
its matched global gate, and the setting chosen per draw and task.
EXIT_OUT picks another model's folder, as for gate_rules.py, as for h4_head_adapt.py.
"""
import sys, time
_h4 = open(sys.path[0] + "/h4_head_adapt.py").read(); assert _h4.count("\nrng = random.Random(0)") == 1
exec(_h4.split("\nrng = random.Random(0)")[0])           # h4's setup and self-check: adapt(), out(), exit_at_tf(), CFGS, matched()
assert not SIX, "the leave-one-task-out check runs on all 11 tasks"
BL = np.load(f"{OUT}/h4/baselines_n{N}{g.TAG}.npz")
assert BL["tasks"].tolist() == TASKS and int(BL["n"]) == N and len(BL["n_scored"]) >= R


def setting_outcomes(c, rq):
    """heads retrained on questions c, frozen gate, read out on rq -> {setting: per-question outcomes [Q, 3], zero off rq}"""
    snaps = adapt(c, rq)[0]; O = {}
    for cf in CFGS:
        a, tp = np.c_[snaps[cf][0], arg[rq, -1]], np.c_[snaps[cf][1], top[rq, -1]]
        O[cf] = np.zeros((Q, 3)); O[cf][rq] = out(a, exit_at_tf(a, tp, th_g), rq)
    return O


sums, gsums = np.zeros((R, nT, 3)), np.zeros((R, nT, 3)); nrest = np.zeros((R, nT)); chosen = np.zeros((R, nT), int)
rng = random.Random(0); t_loop = time.time()
for r in range(R):
    rest = np.zeros(Q, bool); cals = {}
    for t in TASKS:                                                         # same draw as sims/h3_refit.py, h4 and h4_baselines
        gs = sorted(set(grp[src == t])); rng.shuffle(gs); cal = []
        for gid in gs:
            idx = np.where(grp == gid)[0]
            if len(cal) + len(idx) <= N: cal += idx.tolist()
            if len(cal) == N: break
        if N == 20: assert len(cal) == 20, t
        cals[t] = np.array(cal); rest[TIDX[t]] = True; rest[cal] = False
    rq_all = np.where(rest)[0]; O = np.zeros((Q, 3))
    for ti, t0 in enumerate(TASKS):
        others = np.concatenate([cals[t] for t in TASKS if t != t0])       # t0's labels never enter
        Ocf = setting_outcomes(others, rq_all)
        chosen[r, ti] = int(np.argmax([pooled_gain(Ocf[cf], rest & (src != t0)) for cf in CFGS]))   # t0's scores never enter
        sel = rest & (src == t0); O[sel] = Ocf[CFGS[chosen[r, ti]]][sel]
    sums[r] = by_task(O, rest); b = matched(O[rest, 1].mean(), rest)
    gsums[r] = np.nan if b is None else by_task(b, rest)
    nrest[r] = [(rest & (src == t)).sum() for t in TASKS]
    assert (nrest[r] == BL["n_scored"][r]).all(), "draws differ from h4_baselines"
    if r == 0: print(f"first draw took {time.time() - t_loop:.1f}s", file=sys.stderr, flush=True)

outf = f"{OUT}/h4/pooled_leftout_n{N}{g.TAG}.npz"
np.savez_compressed(outf, tasks=np.array(TASKS), n=N, grid=np.array(CFGS), cfg_chosen=chosen, n_scored=nrest,
                    arm_pooled_leftout=sums, global_pooled_leftout=gsums)
print(f"n per task {N}, draws {R}, tasks {nT}; scored per draw {int(nrest[-1].sum())}; saved {outf}")
print(f"compute: {time.time() - t_loop:.0f}s for the draws ({(time.time() - t_loop) / R:.1f}s per draw)")

ntot = nrest.sum(1)
def gain(s, g): return (s[:, :, 0].sum(1) - g[:, :, 0].sum(1)) / ntot * 100     # pp per draw, NaN if unmatched
arms = {"pooled, task left out": (sums, gsums),
        "pooled heads LOTO": (BL["arm_pooled_heads_LOTO"][:R], BL["global_pooled_heads_LOTO"][:R]),
        "heads LOTO (per task)": (BL["arm_heads_LOTO"][:R], BL["global_heads_LOTO"][:R])}
G = {a: gain(*v) for a, v in arms.items()}
print("\nvs the global gate on the global heads at the same pooled depth (pp = percentage points of agreement with the full model)")
print(f"{'arm':24s} {'depth':>6s} {'agree':>7s} {'acc':>7s} | {'gain pp':>8s} {'p5':>7s} {'p95':>7s} {'win%':>5s} {'d_acc pp':>8s}")
for a, (s, g) in arms.items():
    dacc = (s[:, :, 2].sum(1) - g[:, :, 2].sum(1)) / ntot * 100
    print(f"{a:24s} {(s[:, :, 1].sum(1) / ntot).mean():6.3f} {(s[:, :, 0].sum(1) / ntot).mean():7.4f} {(s[:, :, 2].sum(1) / ntot).mean():7.4f} | "
          f"{np.nanmean(G[a]):+8.2f} {np.nanpercentile(G[a], 5):+7.2f} {np.nanpercentile(G[a], 95):+7.2f} {np.nanmean(G[a] > 1e-7):5.0%} "
          f"{np.nanmean(dacc):+8.2f}" + (f"  [no matched point in {int(np.isnan(G[a]).sum())} draws]" if np.isnan(G[a]).any() else ""))
print("\npaired per draw (pp):")
for a in ("pooled heads LOTO", "heads LOTO (per task)"):
    dd = G["pooled, task left out"] - G[a]
    print(f"  task left out - {a:22s} {np.nanmean(dd):+6.2f}  p5 {np.nanpercentile(dd, 5):+6.2f}  p95 {np.nanpercentile(dd, 95):+6.2f}")
print("\nper task, mean gain over the matched global gate (pp; the matched point is pooled, so these are descriptive):")
pt = lambda s, g: np.nanmean(np.where(nrest > 0, (s[:, :, 0] - g[:, :, 0]) / np.maximum(nrest, 1), np.nan), 0) * 100
for ti, t in enumerate(TASKS):
    print(f"  {t:34s} left out {pt(sums, gsums)[ti]:+6.2f}   pooled {pt(*arms['pooled heads LOTO'])[ti]:+6.2f}   "
          f"per task {pt(*arms['heads LOTO (per task)'])[ti]:+6.2f}")
print("\nsetting chosen (share of task-draws): "
      + ", ".join(f"s{cf[0]} p{cf[1]:g} {np.mean(chosen == i):.1%}" for i, cf in enumerate(CFGS) if np.mean(chosen == i) > 0))
