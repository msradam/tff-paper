"""Gate refit (H3) on transfer-v4 dev, as decided in design notes section 1, "Analysis plan".

Per task, the learned gate is refit on that task's n full-model-labeled questions:
    argmin  sum_global BCE + w * sum_task BCE + (lam / 2) |theta - theta_g|^2
anchored at the frozen gate (the gradient of the global loss at theta_g is subtracted, so w = 0 returns theta_g, and there is
no converged global gate), lam = 1, exiting at tau = 0.98. Log losses are summed, so one labeled task row counts w times a
familiar row. The refit weight w is chosen from {1, 3, 10, 30} by leaving one task out: for task t0, w is the one with the best
pooled agreement gain over the global gate at matched depth on the other tasks' questions (each refit on its own labels), and
that w is then used for t0. So t0's data never picks its own w.

Arms, all scored on the same per-draw rest set, with draws identical to sims/h3_pilot.py (random.Random(0), by group):
  frozen        global gate at tau 0.98
  H2            quick fix: per task, smallest tau >= 0.98 whose gate agrees on all n labeled questions
  refit w3/10/30   the refit at one fixed w for every task
  refit LOTO    the refit with w chosen by leaving one task out (the headline arm)
Each arm is compared with the global gate mixed between two adjacent taus to the same pooled mean depth on the same rest.
The refit is also compared head to head with H2 at H2's depth, by sweeping the refit's tau and interpolating.

Reuses the pilot's setup, grid, matched() and refit() by running its code up to "WS = tuple(" (as sims/h3_oracle.py does),
so nothing is copied; the fine grid and matched() move to gate_rules.py in #3 and this follows them.

Draws run in forked processes (JOBS=1 for one at a time, the default is every core); the results do not depend on JOBS.

Run from smoke/:
    uv run --project ext/kev --extra mlx python sims/h3_refit.py 20 200 > results/h3/refit_n20_w3-10-30.out
Add "six" as a third argument to use only the six tasks with at least 80 questions (the label budget of 50 needs them;
the other five have 32 to 40 questions), which writes refit_n{N}_six.npz. Its draws differ from the all-task run's.
The w grid is {3, 10, 30}, decided in the design notes before any results, and the file name carries it as a suffix, such as
refit_n20_w3-10-30.npz. WS=1,3,10,30 reruns the exploratory grid widened after the dev results, written without the suffix.
Writes results/h3/refit_n{N}.npz: per-draw, per-task sums on the scored questions (agree, depth, correct) for every arm and for
its matched global gate, the w chosen per draw and task, and per-question differences from the shared setting for the LOTO arm (dq_*) and the quick fix (dq_*_H2), NaN on labeled rows.
EXIT_OUT picks another model's folder, as for gate_rules.py (tau is then that model's frozen one, not 0.98); make its h3/ folder first.
"""
import multiprocessing, os, sys
JOBS = int(os.environ.get("JOBS", os.cpu_count() or 1))
if JOBS > 1:                                                                # one native thread per process: no oversubscription, and no
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")   # thread-pool locks to fork
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
R = int(sys.argv[2]) if len(sys.argv) > 2 else 200
SIX = len(sys.argv) > 3 and sys.argv[3] == "six"                         # only the six tasks with at least 80 questions
sys.argv = ["x", str(N), str(R)]
_src = open(sys.path[0] + "/h3_pilot.py").read(); assert "WS = tuple(" in _src
exec(_src.split("WS = tuple(")[0])                                        # setup, grid, matched(), refit(), tighten()

if SIX: TASKS = [t for t in TASKS if len(TIDX[t]) >= 80]
WS = tuple(int(x) for x in __import__("os").environ.get("WS", "3,10,30").split(","))   # WS=1,3,10,30 for the exploratory widened grid
SUF = ("_six" if SIX else "") + ("" if WS == (1, 3, 10, 30) else "_w" + "-".join(map(str, WS)))
nT = len(TASKS)


def pooled_gain(O, rest):
    """pooled agreement gain of per-question outcomes O over the global gate matched to O's depth on rest (-inf if unmatched)."""
    b = matched(O[rest, 1].mean(), rest)
    return -np.inf if b is None else O[rest, 0].mean() - b[rest, 0].mean()


def by_task(O, rest):
    """per-task sums on rest of agree, depth, correct -> [nTasks, 3]."""
    return np.array([O[rest & (src == t)][:, [0, 1, 2]].sum(0) for t in TASKS])


rng = random.Random(0)
arm_names = ["frozen", "H2"] + [f"refit w{w}" for w in WS] + ["refit LOTO"]
draws = []
for r in range(R):                                                          # the calibration draws, in one sequential pass so the stream is unchanged
    rest = np.zeros(Q, bool); cals = {}
    for t in TASKS:                                                         # same draw as sims/h3_pilot.py
        gs = sorted(set(grp[src == t])); rng.shuffle(gs); cal = []
        for gid in gs:
            idx = np.where(grp == gid)[0]
            if len(cal) + len(idx) <= N: cal += idx.tolist()
            if len(cal) == N: break
        if N == 20: assert len(cal) == 20, t
        cals[t] = np.array(cal); rest[TIDX[t]] = True; rest[cal] = False
    draws.append((rest, cals))


def one_draw(rest, cals):
    """everything one draw produces, from its calibration sets alone. It touches no shared state, so draws can run in parallel."""
    rows = []; add = lambda k, v: rows.append((k, v)); sums_r, gsums_r, local = {}, {}, {}
    Ow = {w: np.zeros((Q, 3)) for w in WS}; ER = {}; Oh2 = np.zeros((Q, 3))
    for t in TASKS:
        m, c = TIDX[t], cals[t]
        Oh2[m] = OG[m, tighten(c, jF)]
        for w in WS:
            ER[t, w] = grid(sig(X[m] @ refit(c, w)))                        # exit index for every tau, all of the task's rows
            Ow[w][m] = outcomes(ER[t, w][:, jF], m)
    Oloto = np.zeros((Q, 3)); wch = np.zeros(nT, int)
    for ti, t0 in enumerate(TASKS):                                         # leave t0 out: pick w on the other tasks, apply to t0
        others = rest & (src != t0)
        gain = [pooled_gain(Ow[w], others) for w in WS]
        wch[ti] = WS[int(np.argmax(gain))]                                  # ties go to the smaller w
        Oloto[TIDX[t0]] = Ow[wch[ti]][TIDX[t0]]
    arms = {"frozen": OG[:, jF], "H2": Oh2, **{f"refit w{w}": Ow[w] for w in WS}, "refit LOTO": Oloto}
    dq = {}
    for name, Oa in arms.items():
        s = metrics(Oa, rest); b = matched(s["depth"], rest)
        for k, v in s.items(): add((name, k), v)
        add((name, "nomatch"), b is None)
        sums_r[name] = by_task(Oa, rest); gsums_r[name] = np.zeros((nT, 3))
        if name == "H2": local["h2"] = (s["depth"], s["agree"])
        if b is not None:
            bs = metrics(b, rest); gsums_r[name] = by_task(b, rest)
            for k in ("agree", "eqtask", "worst40", "worst", "acc"): add((name, "d_" + k), s[k] - bs[k])
            if name in ("H2", "refit LOTO"):                                # per-question gains over the shared setting, for the intervals
                dq[name] = ((Oa[:, 0] - b[:, 0])[rest], (Oa[:, 2] - b[:, 2])[rest])
        else:
            for k in ("agree", "eqtask", "worst40", "worst", "acc"): add((name, "d_" + k), np.nan)
    sweep = {k: np.zeros((len(T), 2)) for k in [f"w{w}" for w in WS] + ["LOTO"]}   # refit at a shared tau: summed depth, agree on rest
    for ti, t in enumerate(TASKS):
        m = TIDX[t]; q = m[rest[m]]
        for k in sweep:
            E = ER[t, wch[ti] if k == "LOTO" else int(k[1:])][rest[m]]
            sweep[k] += np.stack([((E + 1) / L).sum(0), (arg[q[:, None], E] == arg[q, -1][:, None]).sum(0)], 1)
    h2d, h2a = local["h2"]
    for k, v in sweep.items():
        dep, agr = v[:, 0] / rest.sum(), v[:, 1] / rest.sum()
        add(("refit@H2depth", k), np.interp(h2d, dep, agr) - h2a if dep[0] <= h2d <= dep[-1] else np.nan)
    return dict(rows=rows, sums=sums_r, gsums=gsums_r, wch=wch, dq=dq,
                nrest=[(rest & (src == t)).sum() for t in TASKS])


def _run(i):
    return one_draw(*draws[i])


if JOBS > 1:                                                                # forked workers inherit the arrays, so nothing big is pickled
    with multiprocessing.get_context("fork").Pool(min(JOBS, R)) as pool: outs = pool.map(_run, range(R), chunksize=1)   # in draw order
else:
    outs = [_run(i) for i in range(R)]

res = {}; sums = {a: np.zeros((R, nT, 3)) for a in arm_names}; gsums = {a: np.zeros((R, nT, 3)) for a in arm_names}
nrest = np.zeros((R, nT)); wchosen = np.zeros((R, nT), int)
DQ = {n: (np.full((R, Q), np.nan, np.float32), np.full((R, Q), np.nan, np.float32)) for n in ("refit LOTO", "H2")}
for r, o in enumerate(outs):
    for k, v in o["rows"]: res.setdefault(k, []).append(v)
    for a in arm_names: sums[a][r] = o["sums"][a]; gsums[a][r] = o["gsums"][a]
    nrest[r] = o["nrest"]; wchosen[r] = o["wch"]
    for n, (da, dc) in o["dq"].items(): DQ[n][0][r, draws[r][0]] = da; DQ[n][1][r, draws[r][0]] = dc

out = f"{OUT}/h3/refit_n{N}{SUF}{g.TAG}.npz"
np.savez_compressed(out, tasks=np.array(TASKS), n=N, w_grid=np.array(WS), w_chosen=wchosen, n_scored=nrest,
                    dq_agree=DQ["refit LOTO"][0], dq_correct=DQ["refit LOTO"][1], dq_agree_H2=DQ["H2"][0], dq_correct_H2=DQ["H2"][1],
                    **{f"arm_{a.replace(' ', '_')}": sums[a] for a in arm_names},
                    **{f"global_{a.replace(' ', '_')}": gsums[a] for a in arm_names})

print(f"n per task {N}, draws {R}; w grid {WS}, lam 1, tau {TF}; scored per draw {int(nrest[-1].sum())}; saved {out}")
f = lambda k: np.array(res[k], float)
print(f"\n{'arm':14s} {'depth':>6s} {'agree (sd, p5)':>21s} {'eqtask':>7s} {'worst40 (p5)':>13s} {'worst':>6s} {'<97%':>5s} "
      f"{'acc':>6s} | vs global gate at same depth: {'d_agree (sd, p5)':>23s} {'win%':>5s} {'d_worst40':>9s} {'d_acc':>7s}")
for name in arm_names:
    a, d = f((name, "agree")), f((name, "d_agree"))
    print(f"{name:14s} {f((name,'depth')).mean():6.3f} {a.mean():7.4f} ({a.std():.4f}, {np.percentile(a,5):.4f}) "
          f"{f((name,'eqtask')).mean():7.4f} {f((name,'worst40')).mean():6.3f} ({np.percentile(f((name,'worst40')),5):.3f}) "
          f"{f((name,'worst')).mean():6.3f} {f((name,'below97')).mean():5.2f} {f((name,'acc')).mean():6.4f} | "
          f"{np.nanmean(d):+8.4f} ({np.nanstd(d):.4f}, {np.nanpercentile(d,5):+.4f}) {np.nanmean(d > 1e-9):5.0%} "
          f"{np.nanmean(f((name,'d_worst40'))):+9.4f} {np.nanmean(f((name,'d_acc'))):+7.4f}"
          + (f"  [no matched point in {int(f((name,'nomatch')).sum())} draws]" if f((name, 'nomatch')).sum() else ""))
print(f"\nfull-model accuracy on rest: {f(('frozen','fullacc')).mean():.4f}")
print("w chosen by leaving one task out (share of task-draws): " + ", ".join(f"w{w} {np.mean(wchosen == w):.1%}" for w in WS))
for ti, t in enumerate(TASKS): print(f"  {t:14s} " + " ".join(f"w{w} {np.mean(wchosen[:, ti] == w):4.0%}" for w in WS))
for k in [f"w{w}" for w in WS] + ["LOTO"]:
    d = f(("refit@H2depth", k))
    print(f"refit {k} vs H2 at H2's depth (paired per draw): {np.nanmean(d):+.4f} (sd {np.nanstd(d):.4f}, p5 {np.nanpercentile(d,5):+.4f}, "
          f"win {np.nanmean(d > 1e-9):.0%}, tie {np.nanmean(np.abs(d) <= 1e-9):.0%}, unmatched {np.isnan(d).sum()})")
