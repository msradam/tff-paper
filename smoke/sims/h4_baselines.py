"""Two baselines for head adaptation (H4): is the gain from adapting per task, or from new-task data, or from calibration alone?

Arms, on sims/h4_head_adapt.py's draws and scored questions (each task's questions minus its n labeled ones), frozen gate at tau
0.98, each compared with the global gate on the global heads at the same pooled depth (matched(), as in h4):
  frozen               global gate on the global heads; must reproduce h4's saved sums (pairing check)
  heads LOTO           h4's headline arm, read from results/h4/head_adapt_n{N}[_six].npz. On the first CHECK draws it is also
                       recomputed here, and its sums and chosen settings must match the saved ones.
  pooled s{S} p{P}     the 23 heads fine-tuned ONCE per draw on all tasks' labeled questions pooled (nT x n), with h4's adapt():
                       same loss (KL at temperature 2 to the final layer, averaged over the labeled questions), lr 3e-4, steps
                       {10, 30, 100} x pull {0.1, 0.01, 0}; the same heads are applied to every task's scored questions
  pooled heads LOTO    pooled heads, setting chosen per task t0 by h4's rule: the setting with the best pooled agreement gain at
                       matched depth on the other tasks' scored questions (ties to the grid order, the least adaptation). The
                       pooled heads did see t0's labels; only the setting choice leaves t0 out.
  temperature          per task and layer, one temperature fit on the task's n labeled questions; heads otherwise unchanged
  pooled temperature   one temperature per layer fit on all tasks' labeled questions pooled
A temperature keeps every answer and changes every top probability, so it changes where the gate exits.

Temperature fit, decided before any agreement number was looked at: per layer, the temperature T minimizing the cross-entropy
(equal to the KL up to a constant) from the final layer's option distribution at temperature 1 to softmax(z / T) of the exit
head's logits z, mean over the labeled questions. The target is at temperature 1, not exit_heads.py's training temperature 2,
because the gate reads temperature-1 probabilities and a one-parameter fit needs no softening. T is the argmin over 401
inverse temperatures log-spaced on [1/20, 20], with 1 exactly at the center; the loss is convex in 1/T, so the grid argmin is
the bounded optimum to within one grid step (1.9%), which the self-check confirms against scipy's bounded scalar minimizer. The
share of fits on a grid bound is printed. No other setting is new: the pooled heads use h4's grid and rule unchanged.

Reuses h4's setup, self-check, adapt(), out() and exit_at_tf() by running its code up to its draw loop (h4 itself runs
h3_refit's up to its draw loop), and copies only the 8-line draw, as h3_refit and h4 do. h4's outputs are only read.

Run from smoke/ after sims/h4_head_adapt.py has written its npz for the same N and task set:
    uv run --project ext/kev --extra mlx python sims/h4_baselines.py 20 200 > results/h4/baselines_n20.out
    uv run --project ext/kev --extra mlx python sims/h4_baselines.py 10 200 six > results/h4/baselines_n10_six.out   # also 20, 50
Writes results/h4/baselines_n{N}[_six].npz: per-draw, per-task sums on the scored questions (agree, depth, correct) for every
arm and its matched global gate (NaN where unmatched), the pooled setting chosen per draw and task, and the fitted temperatures.
EXIT_OUT picks another model's folder, as for gate_rules.py, as for h4_head_adapt.py.
"""
import sys, time
_h4 = open(sys.path[0] + "/h4_head_adapt.py").read(); assert _h4.count("\nrng = random.Random(0)") == 1
exec(_h4.split("\nrng = random.Random(0)")[0])           # h4's setup and self-check, adapt(), out(), exit_at_tf(), CFGS, hn()
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

SUF6 = "_six" if SIX else ""
H4 = np.load(f"{OUT}/h4/head_adapt_n{N}{SUF6}{g.TAG}.npz")
assert H4["tasks"].tolist() == TASKS and int(H4["n"]) == N and np.allclose(H4["grid"], CFGS) and len(H4["cfg_chosen"]) >= R
CHECK = 2                                                  # draws on which heads LOTO is recomputed and must match h4's npz

# every exit head's logits on every option, padded per question: [Q, Kmax, 24], pads -1e30 (probability 0 at any T in the grid)
with torch.no_grad():
    Z = np.stack([heads[l].many(*eh.batch(HC[:, l], ST, KK, np.arange(Q))).double().numpy() for l in range(L)], -1)
ZP = np.full((Q, KK.max(), L), -1e30)
ZP[np.repeat(np.arange(Q), KK), np.arange(KK.sum()) - np.repeat(np.cumsum(KK) - KK, KK)] = Z
BETA = np.exp(np.linspace(-np.log(20), np.log(20), 401))   # inverse temperatures; BETA[200] == 1


def ce_at(c, beta):
    """cross-entropy from the final layer's distribution to softmax(beta z) of every exit head, mean over questions c -> [len beta, 23]"""
    pf = softmax(ZP[c, :, -1], 1)[None, :, :, None]
    return -(pf * log_softmax(np.asarray(beta)[:, None, None, None] * ZP[c, :, :-1][None], 2)).sum(2).mean(1)


def fit_temp(c):
    """per-layer temperature fit on questions c -> [23]"""
    return 1 / BETA[ce_at(c, BETA).argmin(0)]


def temp_top(rq, temps):
    """top probabilities [len rq, 24] of the exit heads at per-layer temperatures, the final layer unchanged"""
    return np.c_[softmax(ZP[rq, :, :-1] / temps, 1).max(1), top[rq, -1]]


def head_outcomes(snaps, rq, Ocfg):
    """outcomes of adapt()'s answers and top probabilities on rq under the frozen gate, written into Ocfg[setting][rq]"""
    for cf in CFGS:
        a, tp = np.c_[snaps[cf][0], arg[rq, -1]], np.c_[snaps[cf][1], top[rq, -1]]
        Ocfg[cf][rq] = out(a, exit_at_tf(a, tp, th_g), rq)


def loto(Ocfg, rest):
    """h4's rule: for task t0, the setting with the best pooled gain on the other tasks' scored questions -> outcomes, choices [nT]"""
    O, ch = np.zeros((Q, 3)), np.zeros(nT, int)
    for ti, t0 in enumerate(TASKS):
        ch[ti] = int(np.argmax([pooled_gain(Ocfg[cf], rest & (src != t0)) for cf in CFGS]))
        sel = rest & (src == t0); O[sel] = Ocfg[CFGS[ch[ti]]][sel]
    return O, ch


def self_check_temp():
    assert (ZP.argmax(1) == arg).all() and np.allclose(softmax(ZP, 1).max(1), top, atol=1e-5), "logits do not reproduce the cache"
    I_ = np.arange(Q)
    assert (exit_at_tf(arg, temp_top(I_, np.ones(L - 1)), th_g) == EXG[:, jF]).all(), "temperature 1 must be the frozen gate"
    c = TIDX[TASKS[0]][:N]; temps = fit_temp(c)
    for l in range(L - 1):                                 # the grid argmin is the bounded continuous optimum, to one grid step
        f = lambda lb: ce_at(c, [np.exp(lb)])[0, l]
        lb = minimize_scalar(f, bounds=(-np.log(20), np.log(20)), method="bounded", options={"xatol": 1e-6}).x
        assert abs(np.log(1 / temps[l]) - lb) <= np.log(BETA[1] / BETA[0]) + 1e-6, (l, temps[l], np.exp(-lb))


self_check_temp()
print("self-check passed: the cached logits reproduce every answer and top probability; temperature 1 is the frozen gate; "
      "the grid temperature matches a continuous minimizer to one grid step at every layer")

pn = lambda cf: f"pooled s{cf[0]} p{cf[1]:g}"
new = [pn(cf) for cf in CFGS] + ["pooled heads LOTO", "temperature", "pooled temperature"]
arm_names = ["frozen", "heads LOTO"] + new
sums = {a: np.zeros((R, nT, 3)) for a in arm_names}; gsums = {a: np.zeros((R, nT, 3)) for a in arm_names}
nrest = np.zeros((R, nT)); pchosen = np.zeros((R, nT), int); temps = np.zeros((R, nT, L - 1)); ptemps = np.zeros((R, L - 1))
rng = random.Random(0); t_loop = time.time()
for r in range(R):
    rest = np.zeros(Q, bool); cals = {}
    for t in TASKS:                                                         # same draw as sims/h3_refit.py and h4
        gs = sorted(set(grp[src == t])); rng.shuffle(gs); cal = []
        for gid in gs:
            idx = np.where(grp == gid)[0]
            if len(cal) + len(idx) <= N: cal += idx.tolist()
            if len(cal) == N: break
        if N == 20: assert len(cal) == 20, t
        cals[t] = np.array(cal); rest[TIDX[t]] = True; rest[cal] = False
    allc, rq_all = np.concatenate([cals[t] for t in TASKS]), np.where(rest)[0]
    Op = {cf: np.zeros((Q, 3)) for cf in CFGS}
    head_outcomes(adapt(allc, rq_all)[0], rq_all, Op)
    Opl, pchosen[r] = loto(Op, rest)
    Ot, Otp = np.zeros((Q, 3)), np.zeros((Q, 3))
    for ti, t in enumerate(TASKS):
        rq = TIDX[t][rest[TIDX[t]]]; temps[r, ti] = fit_temp(cals[t])
        Ot[rq] = out(arg[rq], exit_at_tf(arg[rq], temp_top(rq, temps[r, ti]), th_g), rq)
    ptemps[r] = fit_temp(allc)
    Otp[rq_all] = out(arg[rq_all], exit_at_tf(arg[rq_all], temp_top(rq_all, ptemps[r]), th_g), rq_all)
    if r < CHECK:                                                           # recompute h4's heads LOTO on this draw
        Oc = {cf: np.zeros((Q, 3)) for cf in CFGS}
        for t in TASKS:
            rq = TIDX[t][rest[TIDX[t]]]; head_outcomes(adapt(cals[t], rq)[0], rq, Oc)
        Ohl, ch = loto(Oc, rest)
        assert (ch == H4["cfg_chosen"][r]).all() and np.allclose(by_task(Ohl, rest), H4["arm_heads_LOTO"][r]), "heads LOTO != h4"
    arms = {"frozen": OG[:, jF], **{pn(cf): Op[cf] for cf in CFGS}, "pooled heads LOTO": Opl, "temperature": Ot, "pooled temperature": Otp}
    for name, Oa in arms.items():
        sums[name][r] = by_task(Oa, rest); b = matched(Oa[rest, 1].mean(), rest)
        gsums[name][r] = np.nan if b is None else by_task(b, rest)
    nrest[r] = [(rest & (src == t)).sum() for t in TASKS]
    assert (nrest[r] == H4["n_scored"][r]).all() and np.allclose(sums["frozen"][r], H4["arm_frozen"][r]), "draws differ from h4"
    if r == 0: print(f"first draw took {time.time() - t_loop:.1f}s", file=sys.stderr, flush=True)
sums["heads LOTO"], gsums["heads LOTO"] = H4["arm_heads_LOTO"][:R], H4["global_heads_LOTO"][:R]

outf = f"{OUT}/h4/baselines_n{N}{SUF6}{g.TAG}.npz"
np.savez_compressed(outf, tasks=np.array(TASKS), n=N, grid=np.array(CFGS), pooled_cfg_chosen=pchosen, n_scored=nrest,
                    temperature=temps, pooled_temperature=ptemps,
                    **{f"arm_{a.replace(' ', '_')}": sums[a] for a in arm_names},
                    **{f"global_{a.replace(' ', '_')}": gsums[a] for a in arm_names})
print(f"n per task {N}, draws {R}, tasks {nT}; scored per draw {int(nrest[-1].sum())}; heads LOTO recomputed on {CHECK} draws "
      f"and matched h4; saved {outf}")
print(f"compute: {time.time() - t_loop:.0f}s for the draws ({(time.time() - t_loop) / R:.1f}s per draw), {time.time() - t_start:.0f}s in all")

ntot = nrest.sum(1)
gain = {a: (sums[a][:, :, 0].sum(1) - gsums[a][:, :, 0].sum(1)) / ntot * 100 for a in arm_names}   # pp per draw, NaN if unmatched
print("\nvs the global gate on the global heads at the same pooled depth (pp = percentage points of agreement with the final layer)")
print(f"{'arm':20s} {'depth':>6s} {'agree':>7s} {'acc':>7s} | {'gain pp':>8s} {'p5':>7s} {'p95':>7s} {'win%':>5s} "
      f"{'worst task (mean gain pp)':>40s} {'d_acc pp':>8s}")
for a in arm_names:
    s, d = sums[a], gain[a]
    pt = np.nanmean(np.where(nrest > 0, (s[:, :, 0] - gsums[a][:, :, 0]) / np.maximum(nrest, 1), np.nan), 0) * 100; wt = int(np.argmin(pt))
    dacc = (s[:, :, 2].sum(1) - gsums[a][:, :, 2].sum(1)) / ntot * 100
    print(f"{a:20s} {(s[:, :, 1].sum(1) / ntot).mean():6.3f} {(s[:, :, 0].sum(1) / ntot).mean():7.4f} {(s[:, :, 2].sum(1) / ntot).mean():7.4f} | "
          f"{np.nanmean(d):+8.2f} {np.nanpercentile(d, 5):+7.2f} {np.nanpercentile(d, 95):+7.2f} {np.nanmean(d > 1e-7):5.0%} "
          f"{TASKS[wt] + f' ({pt[wt]:+.2f})':>40s} {np.nanmean(dacc):+8.2f}"
          + (f"  [no matched point in {int(np.isnan(d).sum())} draws]" if np.isnan(d).any() else ""))
print("\npaired per draw, gain of heads LOTO minus gain of the baseline (pp):")
for a in ("pooled heads LOTO", "temperature", "pooled temperature"):
    dd = gain["heads LOTO"] - gain[a]
    print(f"  heads LOTO - {a:20s} {np.nanmean(dd):+6.2f}  p5 {np.nanpercentile(dd, 5):+6.2f}  p95 {np.nanpercentile(dd, 95):+6.2f}  "
          f"heads LOTO ahead in {np.nanmean(dd > 1e-7):.0%} of draws, tied in {np.nanmean(np.abs(dd) <= 1e-7):.0%}")
print("\npooled setting chosen by leaving one task out (share of task-draws): "
      + ", ".join(f"{pn(cf)[7:]} {np.mean(pchosen == i):.1%}" for i, cf in enumerate(CFGS) if np.mean(pchosen == i) > 0))
lo, hi = 1 / BETA[-1], 1 / BETA[0]
for k, v in (("temperature", temps), ("pooled temperature", ptemps)):
    print(f"{k}: share of fits on a grid bound {np.mean(np.isclose(v, lo) | np.isclose(v, hi)):.1%}; median per layer 1..{L - 1}: "
          + " ".join(f"{x:.2f}" for x in np.median(v.reshape(-1, L - 1), 0)))
