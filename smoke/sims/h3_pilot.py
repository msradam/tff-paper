"""H3 pilot on transfer-v4 dev (prints only, writes nothing).

Arms, all scored on the same per-draw rest set, draws identical to sims/retune_deepen.py (random.Random(0), by group):
  frozen   global gate at tau 0.98
  H2       per task, smallest tau >= 0.98 (dense grid) whose gate agrees on all n calibration questions
  H2-repo  per-task tightening on the coarse 34-step grid with an older mean-depth check, kept to show that the coarse
           grid alone makes H2 look like a loss (for the gate it picks the same settings as sims/retune_deepen.py)
  refit    per-task gate refit: global rows + w-upweighted task rows + L2 (lam 1) toward the global weights, tau 0.98
  refit-cl refit, clamped never shallower per question: max(frozen exit, refit exit)
  LTT      pooled Learn-then-Test on the global gate's tau path (fixed sequence, exact binomial p), one tau for all tasks
  LTT+H2   per-task tightening above the LTT tau
Each arm is compared with the global gate at the same pooled mean depth on the same rest (mix of two adjacent taus).

Run from smoke/ (about 90 s per run):
    uv run --project ext/kev --extra mlx python sims/h3_pilot.py 20 200 > results/h3/pilot_n20.out
    WS=10,30,100 is the default refit weight list; set WS to change it. Dev only: w was chosen on these draws.

The code above the line that sets WS is the setup that sims/h3_refit.py, h3_quickfix_all.py, h3_hindsight.py and the h4 sims run. It reads
the folder EXIT_OUT names and takes the layer count and the frozen tau from that model's files, so those scripts work at any
size. This script and sims/h3_oracle.py are Kev-0.8B only: gate_rules.py stops them if EXIT_OUT is set.
SPLIT picks the new-task split for all of them (gate_rules.py): the default is the dev split; test_new at the freeze; devcheck to
try it on the dev questions under a new name. Their result files then carry the suffix _{SPLIT}.
"""
import sys, json, random, math, os
sys.path.insert(0, ".")
import numpy as np, torch, gate_rules as g
from scipy.stats import binom

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
R = int(sys.argv[2]) if len(sys.argv) > 2 else 200
OUT = os.path.relpath(g.OUT)                                                  # results, or the folder EXIT_OUT names
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500)))

torch.manual_seed(0); gate = g.fit_gate(*g.load("train"))
th_g = np.r_[gate.lin.weight.detach().numpy()[0], gate.lin.bias.detach().numpy()].astype(float)
arg, top = g.load(g.SPLIT); src, gold = g.new_labels()                       # SPLIT: see gate_rules.py; the default is the dev split
rows = g.new_rows()
assert [list(r["questions"].values())[0]["src"] for r in rows] == src.tolist(), f"{OUT} does not hold the whole new-task split {g.SPLIT}"
# The frozen gate: 24 layers and tau 0.98 for Kev-0.8B. A size whose gate never reached 99% on familiar has no "learned" here.
L, TF = arg.shape[1], json.load(open(f"{OUT}/gate_rules.json"))["tuned_familiar_0.99"]["learned"]["setting"]
grp = np.array([r["_meta"]["group_id"] for r in rows]); var = np.array([r["_meta"]["variant"] for r in rows])
Q, I = len(arg), np.arange(len(arg))
aug = lambda F: np.concatenate([F, np.ones(F.shape[:-1] + (1,))], -1)
X = aug(g.features(arg, top).astype(float)); NF = X.shape[-1]                 # [Q, L, NF]: 8 inputs, the layer, the bias (33 at 24 layers)
assert np.allclose(sig(X @ th_g), gate(arg, top), atol=1e-4)
ta, tt = g.load("train")
Xtr = aug(g.features(ta, tt)[:, :-1].astype(float)).reshape(-1, NF); ytr = (ta[:, :-1] == ta[:, -1:]).reshape(-1).astype(float)
ptr = sig(Xtr @ th_g); g0 = Xtr.T @ (ptr - ytr); Hg = (Xtr * (ptr * (1 - ptr))[:, None]).T @ Xtr
print(f"global gate: train rows {len(ytr)}, |grad| at Adam weights {np.linalg.norm(g0):.2f} (anchored out), "
      f"Hessian eig min/max {np.linalg.eigvalsh(Hg)[[0, -1]].round(3)}")

T = np.unique(np.r_[np.round(np.linspace(0.5, 0.995, 34), 3), np.round(np.arange(0.98, 0.9995, 0.001), 3),
                    1 - np.logspace(-0.3, -6, 500)])
jF = int(np.searchsorted(T, TF)); assert T[jF] == TF
COARSE = [int(np.searchsorted(T, t)) for t in np.round(np.linspace(0.5, 0.995, 34), 3)]


def grid(S):
    """gate scores [n, L] -> exit index [n, len(T)] for every tau (exit is non-decreasing in tau)."""
    return (np.maximum.accumulate(S[:, :-1], 1)[:, :, None] < T[None, None, :]).sum(1)


def outcomes(ex, idx):
    """exit layers of questions idx -> per-question agree, depth, exit-correct (float arrays)."""
    a = arg[idx, ex]
    return np.stack([a == arg[idx, -1], (ex + 1) / L, a == gold[idx]], -1).astype(float)


EXG = grid(sig(X @ th_g))                                                      # [Q, nT] global gate
OG = np.stack([outcomes(EXG[:, j], I) for j in range(len(T))], 1)              # [Q, nT, 3]
FULLOK = (arg[:, -1] == gold).astype(float)
TASKS = sorted(set(src)); TIDX = {t: np.where(src == t)[0] for t in TASKS}


def metrics(O, rest):
    """O [Q, 3] (agree, depth, correct) -> summary on rest."""
    ag, dp, co = O[rest, 0], O[rest, 1], O[rest, 2]
    pt = {t: O[rest & (src == t), 0].mean() for t in TASKS}
    big = [t for t in TASKS if (rest & (src == t)).sum() >= 40]
    f = FULLOK[rest]
    return dict(depth=dp.mean(), agree=ag.mean(), eqtask=np.mean(list(pt.values())), worst40=min(pt[t] for t in big),
                worst=min(pt.values()), below97=sum(v < 0.97 for v in pt.values()), acc=co.mean(), fullacc=f.mean(),
                erfw=(co * (1 - f)).sum(), ewfr=((1 - co) * f).sum(), bothwrong=((1 - ag) * (1 - co) * (1 - f)).sum())


def matched(d, rest):
    """global gate mixed between two adjacent taus so its pooled depth on rest equals d -> per-question outcomes."""
    dep = OG[rest, :, 1].mean(0)
    if not dep[0] - 1e-9 <= d <= dep[-1] + 1e-9: return None
    j1 = int(np.clip(np.searchsorted(dep, d), 1, len(T) - 1)); j0 = j1 - 1
    a = 0.0 if dep[j1] == dep[j0] else (d - dep[j0]) / (dep[j1] - dep[j0])
    return (1 - a) * OG[:, j0] + a * OG[:, j1]


def refit(c, w, lam=1.0):
    """Newton on sum_global BCE - g0.th + w sum_task BCE + lam/2 |th - th_g|^2; the g0 anchor makes w = 0 return th_g."""
    Xc = X[c, :-1].reshape(-1, NF); yc = (arg[c, :-1] == arg[c, -1:]).reshape(-1).astype(float); th = th_g.copy()
    for _ in range(25):
        p, pc = sig(Xtr @ th), sig(Xc @ th)
        G = Xtr.T @ (p - ytr) - g0 + w * Xc.T @ (pc - yc) + lam * (th - th_g)
        H = (Xtr * (p * (1 - p))[:, None]).T @ Xtr + w * (Xc * (pc * (1 - pc))[:, None]).T @ Xc + lam * np.eye(NF)
        step = np.linalg.solve(H, G); th -= step
        if np.abs(step).max() < 1e-8: break
    return th


def ltt(cal, eps, delta=0.1):
    """Fixed-sequence LTT from the strictest tau down: loosest index whose path so far all has binomial p <= delta."""
    k = (OG[cal, :, 0] < 0.5).sum(0); p = binom.cdf(k, len(cal), eps); j = len(T) - 1
    while j >= 0 and p[j] <= delta: j -= 1
    return min(j + 1, len(T) - 1)


def tighten(cal, floor):
    ok = np.where(OG[cal, floor:, 0].min(0) == 1)[0]
    return floor + int(ok[0]) if len(ok) else len(T) - 1


WS = tuple(int(x) for x in __import__("os").environ.get("WS", "10,30,100").split(","))
rng = random.Random(0); res = {}; incl = np.zeros(Q); loose = 0; loose_fine = 0; ltt_tau = {0.02: [], 0.03: []}
add = lambda k, v: res.setdefault(k, []).append(v)
for r in range(R):
    rest = np.zeros(Q, bool); cals = {}
    for t in TASKS:                                                             # same draw as sims/retune_deepen.py
        gs = sorted(set(grp[src == t])); rng.shuffle(gs); cal = []
        for gid in gs:
            idx = np.where(grp == gid)[0]
            if len(cal) + len(idx) <= N: cal += idx.tolist()
            if len(cal) == N: break
        if N == 20: assert len(cal) == 20, t
        cals[t] = np.array(cal); incl[cal] += 1
        rest[TIDX[t]] = True; rest[cal] = False
    allcal = np.concatenate(list(cals.values()))
    arms = {"frozen": OG[:, jF].copy()}
    O = {k: np.zeros((Q, 3)) for k in ("H2", "H2-repo", "LTT+H2.03") + tuple(f"refit w{w}" for w in WS) + tuple(f"refit-cl w{w}" for w in WS)}
    sweep = {w: np.zeros((len(T), 2)) for w in WS}                               # refit at a shared tau: summed depth, agree on rest
    jl = {e: ltt(allcal, e) for e in (0.02, 0.03)}
    for e in jl: ltt_tau[e].append(T[jl[e]]); arms[f"LTT eps{e}"] = OG[:, jl[e]].copy()
    for t in TASKS:
        m, c = TIDX[t], cals[t]
        O["H2"][m] = OG[m, tighten(c, jF)]
        O["LTT+H2.03"][m] = OG[m, tighten(c, jl[0.03])]
        fd = OG[c, jF, 1].mean()                                                # repo logic, coarse grid
        ok = [(OG[c, j, 1].mean(), j) for j in COARSE if OG[c, j, 0].min() == 1 and OG[c, j, 1].mean() >= fd]
        jr = min(ok, key=lambda x: x[0])[1] if ok else None
        O["H2-repo"][m] = OG[m, jr] if jr is not None else outcomes(np.full(len(m), L - 1), m)
        loose += jr is not None and jr < jF
        okf = [(OG[c, j, 1].mean(), j) for j in range(len(T)) if OG[c, j, 0].min() == 1 and OG[c, j, 1].mean() >= fd]
        loose_fine += bool(okf) and min(okf, key=lambda x: x[0])[1] < jF
        for w in WS:
            th = refit(c, w)
            ER = grid(sig(X[m] @ th))
            O[f"refit w{w}"][m] = outcomes(ER[:, jF], m)
            O[f"refit-cl w{w}"][m] = outcomes(np.maximum(ER[:, jF], EXG[m, jF]), m)
            q = m[rest[m]]; E = ER[rest[m]]
            sweep[w] += np.stack([((E + 1) / L).sum(0), (arg[q[:, None], E] == arg[q, -1][:, None]).sum(0)], 1)
    arms |= O
    for name, Oa in arms.items():
        s = metrics(Oa, rest); b = matched(s["depth"], rest)
        for k, v in s.items(): add((name, k), v)
        bs = metrics(b, rest) if b is not None else None
        add((name, "nomatch"), b is None)
        for k in ("agree", "eqtask", "worst40", "worst", "acc"): add((name, "d_" + k), s[k] - bs[k] if bs else np.nan)
    h2d = res[("H2", "depth")][-1]; h2a = res[("H2", "agree")][-1]
    for w in WS:                                                                # refit vs H2 head to head at H2's depth
        dep, agr = sweep[w][:, 0] / rest.sum(), sweep[w][:, 1] / rest.sum()
        add(("refit@H2depth", f"w{w}"), np.interp(h2d, dep, agr) - h2a if dep[0] <= h2d <= dep[-1] else np.nan)

print(f"n per task {N}, draws {R}; calibration sizes {[len(cals[t]) for t in TASKS]}; scored per draw {int(rest.sum())}")
print(f"H2-repo picked a tau below the frozen 0.98 in {loose} of {R * len(TASKS)} task-draws (coarse grid), {loose_fine} with the dense grid")
for e, v in ltt_tau.items(): print(f"LTT eps {e}: tau chosen min/median/max {np.min(v):.4f} / {np.median(v):.4f} / {np.max(v):.4f}")
f = lambda k: np.array(res[k], float)
print(f"\n{'arm':16s} {'depth':>6s} {'agree (sd, p5)':>21s} {'eqtask':>7s} {'worst40 (p5)':>13s} {'worst':>6s} {'<97%':>5s} "
      f"{'acc':>6s} | vs global gate at same depth: {'d_agree (sd, p5)':>23s} {'win%':>5s} {'d_worst40':>9s} {'d_acc':>7s}")
for name in arms:
    a, d = f((name, "agree")), f((name, "d_agree"))
    print(f"{name:16s} {f((name,'depth')).mean():6.3f} {a.mean():7.4f} ({a.std():.4f}, {np.percentile(a,5):.4f}) "
          f"{f((name,'eqtask')).mean():7.4f} {f((name,'worst40')).mean():6.3f} ({np.percentile(f((name,'worst40')),5):.3f}) "
          f"{f((name,'worst')).mean():6.3f} {f((name,'below97')).mean():5.2f} {f((name,'acc')).mean():6.4f} | "
          f"{np.nanmean(d):+8.4f} ({np.nanstd(d):.4f}, {np.nanpercentile(d,5):+.4f}) {np.nanmean(d > 1e-9):5.0%} "
          f"{np.nanmean(f((name,'d_worst40'))):+9.4f} {np.nanmean(f((name,'d_acc'))):+7.4f}"
          + (f"  [no matched point in {int(f((name,'nomatch')).sum())} draws]" if f((name, 'nomatch')).sum() else ""))
print(f"\nfull-model accuracy on rest: {f(('frozen','fullacc')).mean():.4f}")
print("disagreement split per draw (exit right/full wrong, exit wrong/full right, both wrong):")
for name in arms: print(f"  {name:16s} {f((name,'erfw')).mean():5.1f} {f((name,'ewfr')).mean():5.1f} {f((name,'bothwrong')).mean():5.1f}")
for e in (0.02, 0.03):
    n = f"LTT eps{e}"
    print(f"LTT eps {e}, delta 0.1: pooled disagreement > eps in {np.mean(1 - f((n,'agree')) > e):.1%} of draws, "
          f"equal-task > eps in {np.mean(1 - f((n,'eqtask')) > e):.1%}; tasks below 97% per draw {f((n,'below97')).mean():.2f}")
for w in WS:
    d = f(("refit@H2depth", f"w{w}"))
    print(f"refit w{w} vs H2 at H2's depth (paired per draw): {np.nanmean(d):+.4f} (sd {np.nanstd(d):.4f}, p5 {np.nanpercentile(d,5):+.4f}, "
          f"win {np.nanmean(d > 1e-9):.0%}, tie {np.nanmean(np.abs(d) <= 1e-9):.0%}, unmatched {np.isnan(d).sum()})")
for t in ("mmlu", "emotion", "sciq"):
    m = TIDX[t]; cl = var[m] == "clean"
    print(f"inclusion rate in calibration, {t}: clean {incl[m][cl].mean() / R:.3f}, variants {incl[m][~cl].mean() / R:.3f}; "
          f"frozen agreement clean {OG[m[cl], jF, 0].mean():.3f}, variants {OG[m[~cl], jF, 0].mean():.3f}")
