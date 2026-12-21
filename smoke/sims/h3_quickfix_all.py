"""Quick fix on all four rules (#22), on transfer-v4 dev, offline on the saved per-layer outputs.

The quick fix (the proposal's H2): when a new task arrives, label n of its questions with the full model and make the rule
stricter for that task until it agrees on all n. Here every rule gets one nested tightening path, fixed on the familiar split
before any new-task label is used and starting at the rule's frozen setting (tuned to 99% on familiar, gate_rules.json):
  fixed       layer 16, 17, ..., 23, then the full model
  threshold   (t, m) from (0.7, 13): each step raises t one notch on the fine grid or the minimum layer m by one, whichever buys the
              most familiar agreement per unit of familiar depth (ties go to the smaller depth step); then the full model
  patience    (k, m) from (5, 13): the same, raising k by one or m by one, k up to 10
  learned     the gate's threshold tau on the fine grid from 0.98 (the path of sims/h3_pilot.py)
Every step exits no earlier than the one before, so mean depth never falls along a path. The starting settings above are
Kev-0.8B's; each model's come from its own gate_rules.json.

Per task and draw, the quick fix takes the first setting on the path that agrees on all n labeled questions (the frozen setting
if it already does; the full model at the end of the path always does). It is compared, on the same questions, with ONE global
setting on the same path, for all tasks, mixed between two adjacent steps so its pooled mean depth equals the quick fix's.
Draws are identical to sims/h3_pilot.py (random.Random(0), by group). The gate row therefore reproduces the pilot's H2 row.
A second, harder baseline, d_env: the best global setting on the path at no more depth than the quick fix, chosen in hindsight on
the scored questions (optimistic for the baseline). It matters where agreement is not monotone along the path, as for the fixed
layer, where layers 20 to 23 agree less than layer 19 and a path that walks through them is a weak baseline.

Reuses the pilot's setup by running its code up to "WS = tuple(" (as sims/h3_refit.py does).

Run from smoke/ (about a minute):
    uv run --project ext/kev --extra mlx python sims/h3_quickfix_all.py 20 200 > results/h3/quickfix_all_n20.out
Writes results/h3/quickfix_all_n{N}.npz (per-draw, per-task sums on the scored questions, agree / depth / correct, for each rule's
frozen setting, its quick fix and the matched global setting) and results/h3/quickfix_paths.json (each path's settings with their
familiar and new-task depth and agreement). EXIT_OUT picks another model's folder, as for gate_rules.py, with h3/ inside it.
"""
import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
R = int(sys.argv[2]) if len(sys.argv) > 2 else 200
sys.argv = ["x", str(N), str(R)]
_src = open(sys.path[0] + "/h3_pilot.py").read(); assert "WS = tuple(" in _src
exec(_src.split("WS = tuple(")[0])                                        # setup: arg, top, gold, src, grp, TASKS, TIDX, T, jF, OG, outcomes, metrics

nT = len(TASKS)
tuned = json.load(open(f"{OUT}/gate_rules.json"))["tuned_familiar_0.99"]
FROZEN = {"fixed": int(tuned["fixed"]["setting"]), "threshold": tuple(tuned["threshold"]["setting"]),
          "patience": tuple(tuned["patience"]["setting"])}
fam_arg, fam_top = g.load("familiar")
LAYER = np.arange(1, L + 1)[None]
TGRID = np.unique(np.r_[T, FROZEN["threshold"][0]]); TGRID = TGRID[TGRID >= FROZEN["threshold"][0]]   # fine grid for the threshold rule
KMAX = 10


def exit_index(rule, s, a, tp, run):
    """exit layer index [Q] of rule `rule` at setting `s` ('full' = never exit early)."""
    if s == "full": return np.full(len(a), L - 1)
    if rule == "fixed": return np.full(len(a), s - 1)
    fire = ((tp >= s[0]) if rule == "threshold" else (run >= s[0] + 1)) & (LAYER >= s[1])
    fire[:, -1] = True
    return fire.argmax(1)


def neighbours(rule, s):
    """the one-step stricter settings of s."""
    if rule == "fixed": return [s + 1] if s < L - 1 else []
    a, m = s
    nxt = []
    if rule == "threshold":
        j = int(np.searchsorted(TGRID, a)); nxt += [(float(TGRID[j + 1]), m)] if j + 1 < len(TGRID) else []
    elif a < KMAX: nxt.append((a + 1, m))
    if m < L - 1: nxt.append((a, m + 1))
    return nxt


def build_path(rule):
    """greedy path from the frozen setting, chosen on the familiar split only."""
    run = g.run_length(fam_arg); s = FROZEN[rule]; path = [s]
    fam = lambda x: (lambda e: ((e + 1).mean() / L, (fam_arg[np.arange(len(fam_arg)), e] == fam_arg[:, -1]).mean()))(
        exit_index(rule, x, fam_arg, fam_top, run))
    d0, a0 = fam(s)
    while neighbours(rule, s):
        best = None
        for n in neighbours(rule, s):
            d, a = fam(n); dd, da = d - d0, a - a0
            key = (da / dd if dd > 1e-12 else 0.0, -dd)               # most agreement per unit depth, then the smaller step
            if best is None or key > best[0]: best = (key, n, d, a)
        _, s, d0, a0 = best; path.append(s)
        if d0 >= 1 - 1e-9: break
    return path + ["full"]


def path_outcomes(rule, path):
    run = g.run_length(arg)
    EXm = np.stack([exit_index(rule, s, arg, top, run) for s in path], 1)                   # [Q, n]
    a = arg[I[:, None], EXm]
    return np.stack([a == arg[:, -1:], (EXm + 1) / L, a == gold[:, None]], -1).astype(float)   # [Q, n, 3]


def tighten_p(P, cal):
    """first step on the path whose rule agrees on every labeled question (the last step, the full model, always does)."""
    ok = np.where(P[cal, :, 0].min(0) == 1)[0]
    return int(ok[0]) if len(ok) else P.shape[1] - 1


def matched_p(P, d, rest):
    """the global setting on the path mixed between two adjacent steps so its pooled depth on rest equals d."""
    dep = P[rest, :, 1].mean(0)
    if not dep[0] - 1e-9 <= d <= dep[-1] + 1e-9: return None
    j1 = int(np.clip(np.searchsorted(dep, d), 1, P.shape[1] - 1)); j0 = j1 - 1
    a = 0.0 if dep[j1] == dep[j0] else (d - dep[j0]) / (dep[j1] - dep[j0])
    return (1 - a) * P[:, j0] + a * P[:, j1]


PATHS, PS, info = {}, {}, {}
for rule in ("fixed", "threshold", "patience"):
    PATHS[rule] = build_path(rule); PS[rule] = path_outcomes(rule, PATHS[rule])
PATHS["learned"] = [round(float(x), 6) for x in T[jF:]]; PS["learned"] = OG[:, jF:, :]
for rule, P in PS.items():
    dep = P[:, :, 1].mean(0); assert (np.diff(dep) >= -1e-9).all(), f"{rule}: depth must not fall along the path"
    fa = (lambda e: [(float(((e[j] + 1).mean()) / L), float((fam_arg[np.arange(len(fam_arg)), e[j]] == fam_arg[:, -1]).mean())) for j in range(len(e))])
    info[rule] = dict(settings=[list(s) if isinstance(s, tuple) else s for s in PATHS[rule]],
                      newtask_depth=[round(float(x), 4) for x in dep], newtask_agree=[round(float(x), 4) for x in P[:, :, 0].mean(0)])
    print(f"{rule:10s} path of {P.shape[1]} steps from {PATHS[rule][0]}: new-task depth {dep[0]:.3f} -> {dep[-1]:.3f}, "
          f"agreement {P[:, 0, 0].mean():.3f} -> {P[:, -1, 0].mean():.3f}")
json.dump(info, open(f"{OUT}/h3/quickfix_paths{g.TAG}.json", "w"))

rng = random.Random(0); res = {}; add = lambda k, v: res.setdefault(k, []).append(v)
arm_names = [f"{r} {k}" for r in PS for k in ("frozen", "quick fix")]
sums = {a: np.zeros((R, nT, 3)) for a in arm_names}; gsums = {r: np.zeros((R, nT, 3)) for r in PS}
nrest = np.zeros((R, nT)); stepc = {r: np.zeros(len(PS[r][0])) for r in PS}
by_task = lambda O, rest: np.array([O[rest & (src == t)][:, [0, 1, 2]].sum(0) for t in TASKS])
for r in range(R):
    rest = np.zeros(Q, bool); cals = {}
    for t in TASKS:                                                         # same draw as sims/h3_pilot.py
        gs = sorted(set(grp[src == t])); rng.shuffle(gs); cal = []
        for gid in gs:
            idx = np.where(grp == gid)[0]
            if len(cal) + len(idx) <= N: cal += idx.tolist()
            if len(cal) == N: break
        if N == 20: assert len(cal) == 20, t
        cals[t] = np.array(cal); rest[TIDX[t]] = True; rest[cal] = False
    nrest[r] = [(rest & (src == t)).sum() for t in TASKS]
    for rule, P in PS.items():
        O = np.zeros((Q, 3))
        for t in TASKS:
            j = tighten_p(P, cals[t]); O[TIDX[t]] = P[TIDX[t], j]; stepc[rule][j] += 1
        for name, Oa in ((f"{rule} frozen", P[:, 0]), (f"{rule} quick fix", O)):
            s = metrics(Oa, rest); sums[name][r] = by_task(Oa, rest)
            for k, v in s.items(): add((name, k), v)
            b = matched_p(P, s["depth"], rest)
            add((name, "nomatch"), b is None)
            if b is not None:
                bs = metrics(b, rest)
                if name.endswith("quick fix"): gsums[rule][r] = by_task(b, rest)
                for k in ("agree", "eqtask", "worst40", "worst", "acc"): add((name, "d_" + k), s[k] - bs[k])
                agr, dep = P[rest, :, 0].mean(0), P[rest, :, 1].mean(0)      # hindsight-best global setting on the path at depth <= d
                add((name, "d_env"), s["agree"] - max(bs["agree"], agr[dep <= s["depth"] + 1e-9].max()))
            else:
                for k in ("agree", "eqtask", "worst40", "worst", "acc", "env"): add((name, "d_" + k), np.nan)

np.savez_compressed(f"{OUT}/h3/quickfix_all_n{N}{g.TAG}.npz", tasks=np.array(TASKS), n=N, n_scored=nrest,
                    **{f"arm_{a.replace(' ', '_')}": sums[a] for a in arm_names},
                    **{f"global_{r}": gsums[r] for r in PS})

print(f"\nn per task {N}, draws {R}; scored per draw {int(nrest[-1].sum())}; each arm is compared with one global setting on its own path at the same depth")
f = lambda k: np.array(res[k], float)
print(f"{'arm':20s} {'depth':>6s} {'agree (sd, p5)':>21s} {'eqtask':>7s} {'worst40 (p5)':>13s} {'worst':>6s} {'<97%':>5s} "
      f"{'acc':>6s} | vs global setting at same depth: {'d_agree (sd, p5)':>23s} {'win%':>5s} {'d_worst40':>9s} {'d_acc':>7s} | {'d_env':>7s}")
for name in arm_names:
    a, d = f((name, "agree")), f((name, "d_agree"))
    print(f"{name:20s} {f((name,'depth')).mean():6.3f} {a.mean():7.4f} ({a.std():.4f}, {np.percentile(a,5):.4f}) "
          f"{f((name,'eqtask')).mean():7.4f} {f((name,'worst40')).mean():6.3f} ({np.percentile(f((name,'worst40')),5):.3f}) "
          f"{f((name,'worst')).mean():6.3f} {f((name,'below97')).mean():5.2f} {f((name,'acc')).mean():6.4f} | "
          f"{np.nanmean(d):+8.4f} ({np.nanstd(d):.4f}, {np.nanpercentile(d,5):+.4f}) {np.nanmean(d > 1e-9):5.0%} "
          f"{np.nanmean(f((name,'d_worst40'))):+9.4f} {np.nanmean(f((name,'d_acc'))):+7.4f} | {np.nanmean(f((name,'d_env'))):+7.4f}"
          + (f"  [no matched point in {int(f((name,'nomatch')).sum())} draws]" if f((name, 'nomatch')).sum() else ""))
print(f"\nfull-model accuracy on rest: {f(('fixed frozen','fullacc')).mean():.4f}")
for rule in PS:
    n_ = stepc[rule]; first = int(n_.argmax())
    print(f"{rule:10s} quick fix left the frozen setting in {1 - n_[0] / n_.sum():.0%} of task-draws; "
          f"went all the way to the full model in {n_[-1] / n_.sum():.1%}")
