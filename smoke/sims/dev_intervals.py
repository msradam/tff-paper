"""Intervals for the five declared comparisons, on the new tasks' development or test split (04-setup "Statistics", 6.2, appendix "Targets and statistics").

  1. the learned gate against fixed layer 16, in agreement, on the 764 new-task questions (the tuned settings from gate_rules.json;
     per-question exits come from gate_rules.py, not a sim);
  2. the quick fix against the shared setting at equal depth (sims/h3_refit.py, dq_agree_H2);
  3. the gate refit against the quick fix, each as its gain over the shared setting at its own equal depth, so the difference is
     dq_agree - dq_agree_H2 (the two depths differ by a few thousandths);
  4. head adaptation against the shared setting at equal depth (sims/h4_head_adapt.py, dq_agree);
  5. the sparse gate against the threshold rule at the threshold rule's predicted time: the frozen sparse gate
     (sparse_gate.json: heads, weights, costs) with its setting swept on the fine grid and mixed between the two neighbouring
     settings whose mean predicted time is the default threshold rule's, as sims/equal_latency.py does on development data.
     Where no setting of the sparse gate is that fast (Kev-9B on development data) there is no row. Declared before the
     test split was scored, after the development result was seen.

For 2 to 4, each question's difference is averaged over the draws that scored it (NaN where it was labeled), so the draws'
spread is averaged out and the bootstrap carries the uncertainty over questions. The bootstrap resamples question groups within
each task (a clean question with its variants, a minimal pair, a composition group of four; every other question is its own
group, built the way sims/h3_pilot.py builds `grp`), keeps every task's group count, and takes the pooled mean of the
resampled questions, 10,000 times. The interval is the two-sided 98% percentile interval, so each one-sided decision is made at
1% and the five together keep a 5% error rate. Verdict, as in the paper: a gain if the interval lies above zero and the
estimate reaches 0.5 points; no help if the whole interval lies below 0.5 points; otherwise inconclusive. Also prints the gain
detectable with 80% power at two-sided alpha 0.02, (z_0.99 + z_0.8) times the bootstrap's standard deviation. Points.

Run from smoke/ (about 20 seconds; torch fits the gate for comparison 1):
    uv run --project ext/kev --extra mlx python sims/dev_intervals.py > results/dev_intervals.out
Writes results/dev_intervals.json.

SPLIT picks the new-task split, as in gate_rules.load(): "heldout" (the default, development), "test_new" after the freeze, or
"devcheck" (the development questions scored under a new name, to try the plumbing before any test file). For a SPLIT other than
the default, the answers come from results/exit_heads_{SPLIT}.npz, the two sims' outputs carry the suffix _{SPLIT}
(results/h3/refit_n20_w3-10-30_test_new.npz, results/h4/head_adapt_n20_test_new.npz), and this writes
results/intervals_{SPLIT}.json:
    SPLIT=test_new uv run --project ext/kev --extra mlx python sims/dev_intervals.py > results/intervals_test_new.out
The gate's and the fixed layer's settings are the frozen ones in results/gate_rules.json on every split.
EXIT_OUT picks another model's folder, as for gate_rules.py; every results/ path above is then inside it.
"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np, torch
from scipy.stats import norm
import gate_rules as g
import entropy_cutoffs as ec

B, ALPHA, MARGIN = 10_000, 0.02, 0.5
FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                                         # the sparse gate's grid, strict to loose
SPLIT = os.environ.get("SPLIT", "heldout")
DATA = {"heldout": "development", "devcheck": "development", "test_new": "test"}          # new-task splits only
assert SPLIT in DATA, f"SPLIT must be one of {list(DATA)}, not {SPLIT!r}"
DEV_SPLIT = SPLIT == "heldout"
TAG = "" if DEV_SPLIT else f"_{SPLIT}"
FILES = dict(refit=g.OUT / f"h3/refit_n20_w3-10-30{TAG}.npz", heads=g.OUT / f"h4/head_adapt_n20{TAG}.npz")
OUTFILE = g.OUT / ("dev_intervals.json" if DEV_SPLIT else f"intervals_{SPLIT}.json")

# one (group, task) per question, in the order exit_heads.py scores them: records in file order, then each record's questions
rows = [(r["_meta"]["group_id"], q["src"]) for r in map(json.loads, open(f"ext/kev/evals/v4/transfer-v4/{DATA[SPLIT]}.jsonl"))
        for q in r["questions"].values()]
src = np.load(g.OUT / "exit_heads_preds.npz")["heldout_src"] if DEV_SPLIT else np.load(g.OUT / f"exit_heads_{SPLIT}.npz")["src"]
assert [s for _, s in rows] == src.tolist()                                                # the saved arrays follow this row order
grp = np.array([gid for gid, _ in rows])
tasks = sorted(set(src))
# per task: the group of each question as 0..G-1
gidx = {t: np.unique(grp[src == t], return_inverse=True)[1] for t in tasks}
single = {t: np.arange((src == t).sum()) for t in tasks}                                       # every question its own group


def interval(d, groups=gidx, seed=0):
    """d: per-question differences in points [Q] -> (estimate, lo, hi, sd of the bootstrap), resampling groups within tasks."""
    rng = np.random.default_rng(seed); S = np.zeros(B); N = np.zeros(B)
    for t in tasks:
        m = np.where(src == t)[0]; gi = groups[t]; G = gi.max() + 1
        s = np.bincount(gi, weights=d[m], minlength=G); n = np.bincount(gi, minlength=G).astype(float)
        pick = rng.integers(0, G, (B, G))
        S += s[pick].sum(1); N += n[pick].sum(1)
    boot = S / N
    lo, hi = np.percentile(boot, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return d.mean(), lo, hi, boot.std()


def by_task(d, seed=0):
    """The same interval with whole tasks resampled (a cluster bootstrap over the tasks) -> (lo, hi). It asks whether the
    difference would hold on another draw of tasks, where the group bootstrap asks about other questions of these tasks."""
    rng = np.random.default_rng(seed)
    s, n = (np.array([f(d[src == t]) for t in tasks], float) for f in (np.sum, len))
    pick = rng.integers(0, len(tasks), (B, len(tasks)))
    return np.percentile(s[pick].sum(1) / n[pick].sum(1), [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])


def verdict(est, lo, hi):
    if lo > 0 and est >= MARGIN: return "gain"
    if hi < MARGIN: return "no help"
    return "inconclusive"


def sparse_at_time(sa, st, cols, sp, c_layer, c_check, t_ref):
    """The frozen sparse gate on its heads' answers sa, st [Q, heads + last layer], its setting swept strict to loose and mixed
    between the two neighbouring settings whose mean predicted time is t_ref -> per-question agreement [Q], or None if no
    setting is that fast. Time is layers x c_layer + reads x c_check, as in sims/equal_latency.py."""
    lin = torch.nn.Linear(len(sp["weights"]), 1)
    with torch.no_grad():
        lin.weight[0] = torch.tensor(sp["weights"]); lin.bias[0] = sp["bias"]
    score = torch.sigmoid(lin(torch.from_numpy(g.features(sa, st)))).squeeze(-1).detach().numpy()
    ok, time = [], []
    for t in FINE:
        ex, k = g.exits(sa, score >= t)
        ok.append(k); time.append((cols[ex] + 1) * c_layer + (ex + 1) * c_check)
    return ec.at_depth(np.array(time, float), np.array(ok, float), t_ref)


# 1. gate against fixed layer 16 (agreement on all the split's new-task questions)
torch.manual_seed(0); gate = g.fit_gate(*g.load("train"))
arg, top = g.load(SPLIT); tuned = json.load(open(g.OUT / "gate_rules.json"))["tuned_familiar_0.99"]
tau, layer = float(tuned["learned"]["setting"]), int(tuned["fixed"]["setting"])
ok_gate = g.exits(arg, gate(arg, top) >= tau)[1]
ok_fixed = arg[:, layer - 1] == arg[:, -1]
rf, hd = np.load(FILES["refit"]), np.load(FILES["heads"])
d = {f"gate (tau {tau}) against fixed layer {layer}": 100 * (ok_gate.astype(float) - ok_fixed)}
nm = lambda x: 100 * np.nanmean(x, axis=0)                                                   # per question, over the draws that scored it
d["quick fix against the shared setting"] = nm(rf["dq_agree_H2"])
d["gate refit against the quick fix"] = nm(rf["dq_agree"].astype(float) - rf["dq_agree_H2"])
d["head adaptation against the shared setting"] = nm(hd["dq_agree"])
# 5. the sparse gate against the threshold rule at the threshold rule's predicted time
sp = json.load(open(g.OUT / "sparse_gate.json")); c_layer, c_check = sp["costs"]["layer_ms"], sp["costs"]["head_and_read_ms"]
L = arg.shape[1]; cols = np.array([l - 1 for l in sp["heads"]] + [L - 1])
t_thr, m_thr = tuned["threshold"]["setting"]
ex, ok_thr = g.exits(arg, (top >= t_thr) & (np.arange(1, L + 1)[None] >= m_thr))
time_thr = ((ex + 1) * c_layer + np.maximum(ex + 2 - m_thr, 1) * c_check).mean()             # a head at each layer from m to the exit
mix = sparse_at_time(arg[:, cols], top[:, cols], cols, sp, c_layer, c_check, time_thr)
if DEV_SPLIT and (g.OUT / "equal_latency.json").exists():                                    # the same comparison as equal_latency.py's
    ref = json.load(open(g.OUT / "equal_latency.json"))["equal_time"]["threshold"]["sparse gate"]
    assert (ref is None) == (mix is None), "equal_latency.py disagrees on whether the sparse gate can run that fast"
    assert mix is None or abs(100 * (mix - ok_thr).mean() - ref["minus_rule_groups_resampled"][0]) < 1e-6, "not equal_latency.py's difference"
if mix is None: print(f"no setting of the sparse gate is as fast as the threshold rule ({time_thr:.2f} ms): comparison 5 has no row\n")
else: d[f"sparse gate against the threshold rule at its time ({time_thr:.2f} ms)"] = 100 * (mix - ok_thr)
assert all(len(v) == len(src) and not np.isnan(v).any() for v in d.values())

out = {}
if not DEV_SPLIT: print(f"split {SPLIT}, {len(src)} questions")
print(f"{B} bootstrap resamples of question groups within each task; two-sided {100 * (1 - ALPHA):.1f}% interval; margin {MARGIN} points\n")
print(f"{'comparison':48s} {'estimate':>9s} {f'{100 * (1 - ALPHA):g}% interval':>20s} {'verdict':>13s} {'detectable':>11s} {'single-question width':>22s}")
for name, v in d.items():
    est, lo, hi, sd = interval(v); mde = (norm.ppf(1 - ALPHA / 2) + norm.ppf(0.8)) * sd
    _, slo, shi, _ = interval(v, single)                                                     # the earlier dev method, for comparison
    tlo, thi = by_task(v)
    out[name] = dict(estimate=float(est), lo=float(lo), hi=float(hi), verdict=verdict(est, lo, hi), detectable=float(mde),
                     single_lo=float(slo), single_hi=float(shi), task_lo=float(tlo), task_hi=float(thi), task_verdict=verdict(est, tlo, thi))
    print(f"{name:48s} {est:+8.2f}  [{lo:+7.2f}, {hi:+7.2f}] {verdict(est, lo, hi):>13s} {mde:10.2f} {shi - slo:14.2f} (groups {hi - lo:.2f})   tasks resampled [{tlo:+7.2f}, {thi:+7.2f}] {verdict(est, tlo, thi)}")
json.dump(out, open(OUTFILE, "w"), indent=1)
