"""How far one fit of the sparse gate can be trusted, and whether the left-out check predicts failure on new tasks (#62).

Refits. Each tuning's gate, at its own frozen layers in freeze/<size>.json, is fit again as sims/recheck.py refits the every-head gate: five
seeds, ten times the epochs, and to convergence. Each fit's setting is picked again by its tuning's own criterion, on the grid of
step 0.0005 and on the list of 34. Standard tuning: fit on the training examples, the loosest setting before the first familiar
example that disagrees (sims/sparse_gate.py). Tasks left out: fit on the left-out answers, risk control at 1% of question groups
with each fold scored by a gate fit on the others (sims/unseen_gate.py). Every refit is scored on the new-task test examples, and
the script stops unless the refit of seed 0 on the fine grid gives each tuning's frozen setting and test count again.

The check. For every refit, and every setting on the grid of the sparse gate (frozen weights), the threshold rule and the entropy
rule at the gate's layers, it records agreement on the answers of heads that had not seen the task, of heads that had not seen the
example, and on the new-task development and test examples; then it counts how often "under 99% on the left-out answers" and
"under 99% on new tasks" agree. A false pass is a setting that is at 99% or more on the left-out answers and under it on new tasks.
Agreement rises with a stricter setting on every set of examples, so a rank correlation along a grid is high for that reason alone.

After the fact: nothing here changes a setting. CPU only, saved answers. Run from smoke/, once per size:
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev --extra mlx python sims/sparse_refits.py
writes sparse_refits_test_new.json in that folder.
"""
import json, sys
from pathlib import Path

import numpy as np, torch
from scipy.stats import spearmanr

sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
from recheck import converged

FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                                  # strict to loose
LIST = [round(float(x), 3) for x in np.linspace(.995, .5, 34)]                       # sims/recheck.py's list, strict to loose
ENTROPY = np.geomspace(1e-4, 1, 600)                                                 # sims/unseen_gate.py's, strict to loose
FITS = {f"seed {k}": ("adam", k, 300) for k in range(5)} | {"seed 0, 3000 epochs": ("adam", 0, 3000),
        "converged, L2 1e-05": ("lbfgs", 1e-5), "converged, L2 0.001": ("lbfgs", 1e-3)}
NEW = ("new development", "new test")
LEFT = ("left-out tasks", "left-out examples")

freeze = json.loads((Path("freeze") / f"{g.OUT.name}.json").read_text())
RULES = {"standard tuning": freeze["sparse_gate"], "tasks left out": freeze["unseen_rules"]["learned, unseen tasks"]}
preds = np.load(g.OUT / "exit_heads_preds.npz")


def answers(z, prefix=("", "")):
    """one set of saved answers -> arg, top, entropy [Q, L], and the question groups and folds where the file has them."""
    arg, top = z[prefix[0] + "arg"], z[prefix[0] + "top"]
    d = {"arg": arg, "top": top, "ent": g.entropy(z[prefix[0] + "probs"], z[prefix[1] + "K"], top)}
    return d | {k: z[k] for k in ("group", "fold") if not prefix[0] and k in z.files}


D = {"left-out tasks": answers(np.load(g.OUT / "unseen_preds.npz")), "left-out examples": answers(np.load(g.OUT / "same_task_preds.npz")),
     "new development": answers(preds, ("heldout_trained_", "heldout_")), "new test": answers(np.load(g.OUT / "exit_heads_test_new.npz"))}
L = D["new test"]["arg"].shape[1]
COLS = {name: [l - 1 for l in sorted(r["heads"])] + [L - 1] for name, r in RULES.items()}      # the two gates read different layers
cols = COLS["standard tuning"]                                                                  # the sparse gate's: the three rules of the check read these
train, familiar = g.load("train"), g.load("familiar")


def features(columns):
    return {n: g.features(d["arg"][:, columns], d["top"][:, columns]) for n, d in D.items()}


X = {name: features(c) for name, c in COLS.items()}


def fit(how, arg, top):
    """-> a gate: features [Q, heads + 1, F] -> scores, fit on the answers arg, top at the gate's layers."""
    if how[0] == "adam":
        torch.manual_seed(how[1])
        lin = g.fit_gate(arg, top, epochs=how[2]).lin
        return weights(lin.weight.detach()[0].numpy(), lin.bias.item())
    a = g.features(arg, top)[:, :-1]
    return converged(a.reshape(-1, a.shape[-1]).astype(float), (arg[:, :-1] == arg[:, -1:]).reshape(-1).astype(float), how[1])


def weights(w, b):
    w = np.array(w, np.float32)
    return lambda Z: 1 / (1 + np.exp(-(Z @ w + b)))


def measure(name, score, setting, entropy=False, at=cols):
    """one rule at one setting on one set of answers, reading the columns `at`; setting None never exits early."""
    a = D[name]["arg"][:, at]
    fire = np.zeros(a.shape, bool) if setting is None else score <= setting if entropy else score >= setting
    ex, ok = g.exits(a, fire)
    return {"disagree": int((~ok).sum()), "agree": float(ok.mean()), "depth": float(((np.array(at)[ex] + 1) / L).mean())}


def standard(how, grid):
    """-> the setting and each set's scores, tuned on the familiar examples of the tasks."""
    c = COLS["standard tuning"]
    gate = fit(how, train[0][:, c], train[1][:, c])
    a, t = familiar[0][:, c], familiar[1][:, c]
    sc = gate(g.features(a, t))
    s = g.walk(grid, lambda v: g.exits(a, sc >= v)[1].all())
    return s, {n: gate(X["standard tuning"][n]) for n in D}


def left_out(how, grid):
    """-> the setting and each set's scores, tuned on the left-out answers. On those answers each fold's scores are from a gate
    that did not see the fold."""
    c, x = COLS["tasks left out"], X["tasks left out"]
    d, a, t = D["left-out tasks"], D["left-out tasks"]["arg"][:, c], D["left-out tasks"]["top"][:, c]
    cross = np.zeros(a.shape)
    for f in np.unique(d["fold"]):
        m = d["fold"] == f
        cross[m] = fit(how, a[~m], t[~m])(x["left-out tasks"][m])
    n = len(np.unique(d["group"]))
    s = g.walk(grid, lambda v: g.crc_passes(len(np.unique(d["group"][~g.exits(a, cross >= v)[1]])), n))
    gate = fit(how, a, t)
    return s, {k: (cross if k == "left-out tasks" else gate(x[k])) for k in D}


def under(x):
    return x["agree"] < 0.99 - 1e-12


def two_by_two(points):
    """points: [{set: scores}] -> for each left-out set against each new-task set, the counts of "under 99%" and the rank correlation."""
    out = {}
    for a in LEFT:
        for b in NEW:
            u = np.array([[under(p[a]), under(p[b])] for p in points])
            x, y = [p[a]["agree"] for p in points], [p[b]["agree"] for p in points]
            out[f"{a} against {b}"] = {"points": len(points), "under on both": int((u[:, 0] & u[:, 1]).sum()), "under on left-out only": int((u[:, 0] & ~u[:, 1]).sum()),
                                       "false passes": int((~u[:, 0] & u[:, 1]).sum()), "99% or more on both": int((~u[:, 0] & ~u[:, 1]).sum()),
                                       "rank_correlation": float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None}
    return out


refits = {}
for name, tune in (("standard tuning", standard), ("tasks left out", left_out)):
    refits[name] = []
    for label, how in FITS.items():
        for grid_name, grid in (("fine grid", FINE), ("list of 34", LIST)):
            s, sc = tune(how, grid)
            refits[name].append({"fit": label, "grid": grid_name, "setting": None if s is None else float(s)} | {n: measure(n, sc[n], s, at=COLS[name]) for n in D})

# the refit of seed 0 must give each frozen gate again
official = json.loads((g.OUT / "test_scores.json").read_text())["new"]
SCORED = {"standard tuning": "sparse_gate/learned", "tasks left out": "learned, unseen tasks"}
for name, rule in RULES.items():
    r = refits[name][0]
    assert r["fit"] == "seed 0" and r["grid"] == "fine grid"
    assert r["setting"] == rule["setting"] and r["new test"]["disagree"] == official[SCORED[name]]["disagree"], (name, "does not reproduce", r["setting"], rule["setting"], r["new test"]["disagree"])

# the frozen gate and rules as they are, and every setting of their grids
sp = freeze["sparse_gate"]
frozen_gate = weights(sp["weights"], sp["bias"])
assert measure("new test", frozen_gate(X["standard tuning"]["new test"]), sp["setting"])["disagree"] == official["sparse_gate/learned"]["disagree"], "not the frozen gate"
saved = json.loads((g.OUT / "unseen_gate.json").read_text())["sparse_gate_on_unseen_task_answers"]
assert abs(measure("left-out tasks", frozen_gate(X["standard tuning"]["left-out tasks"]), sp["setting"])["agree"] - saved) < 2e-3, "not the saved left-out score"
rules = {"sparse gate": (FINE, {n: frozen_gate(X["standard tuning"][n]) for n in D}, sp["setting"], False)}
for rule, grid, key, entropy in (("threshold, gate's layers", FINE, "top", False), ("entropy, gate's layers", ENTROPY, "ent", True)):
    f = freeze["simple_rules"]["threshold, gate's heads" if key == "top" else "entropy, gate's heads"]
    assert sorted(f["heads"]) == sorted(sp["heads"])
    rules[rule] = (grid, {n: D[n][key][:, cols] for n in D}, f["setting"], entropy)
grids, checks = {}, {}
for rule, (grid, sc, frozen_setting, entropy) in rules.items():
    points = [{n: measure(n, sc[n], s, entropy) for n in D} for s in grid]
    grids[rule] = {"settings_strict_to_loose": [float(s) for s in grid], "frozen_setting": frozen_setting,
                   "disagree": {n: [p[n]["disagree"] for p in points] for n in D}, "examples": {n: len(D[n]["arg"]) for n in D}}
    loosest = {}
    for a in LEFT:                                                  # the loosest setting reached from the strict end while the check passes
        k = -1
        while k + 1 < len(points) and not under(points[k + 1][a]): k += 1
        loosest[a] = None if k < 0 else {"setting": float(grid[k])} | {n: points[k][n] for n in D}
    checks[rule] = {"every setting on the grid": two_by_two(points), "loosest setting the check passes": loosest}
for name, rows in refits.items():
    checks[f"refits, {name}"] = two_by_two(rows)
checks["all grid settings"] = two_by_two([{n: {"agree": 1 - grids[r]["disagree"][n][i] / len(D[n]["arg"])} for n in D} for r in grids for i in range(len(grids[r]["settings_strict_to_loose"]))])

summary = {}
for name, rows in refits.items():
    x = np.array([r["new test"]["disagree"] for r in rows])
    summary[name] = {"refits": len(rows), "min": int(x.min()), "median": float(np.median(x)), "max": int(x.max()), "at_7_or_fewer": int((x <= 7).sum()),
                     "never_exit": sum(r["setting"] is None for r in rows), "depth_range": [min(r["new test"]["depth"] for r in rows), max(r["new test"]["depth"] for r in rows)],
                     "fine_grid_only": {"min": int(x[::2].min()), "median": float(np.median(x[::2])), "max": int(x[::2].max()), "at_7_or_fewer": int((x[::2] <= 7).sum()), "refits": len(x[::2])}}
out = {"model": freeze["model"], "heads": {name: sorted(r["heads"]) for name, r in RULES.items()}, "questions": {n: len(D[n]["arg"]) for n in D},
       "frozen": {name: {"setting": r["setting"], "disagree": official[SCORED[name]]["disagree"]} for name, r in RULES.items()},
       "summary": summary, "refits": refits, "checks": checks, "grids": grids}
(g.OUT / "sparse_refits_test_new.json").write_text(json.dumps(out, separators=(",", ":")))

for name, m in summary.items():
    f = out["frozen"][name]
    first = refits[name][0]
    print(f"{name}: frozen {f['disagree']} at {f['setting']}; refit of seed 0 on the fine grid {first['new test']['disagree']} at {first['setting']}\n"
          f"    {m['refits']} refits: {m['min']} to {m['max']} disagreements of {len(D['new test']['arg'])}, median {m['median']:g}, {m['at_7_or_fewer']} at 7 or fewer; {m['never_exit']} never exit; "
          f"fine grid only {m['fine_grid_only']['min']} to {m['fine_grid_only']['max']}, median {m['fine_grid_only']['median']:g}, {m['fine_grid_only']['at_7_or_fewer']} of {m['fine_grid_only']['refits']}")
for name, c in checks.items():
    t = c.get("every setting on the grid", c)["left-out tasks against new test"]; e = c.get("every setting on the grid", c)["left-out examples against new test"]
    rc = lambda v: "-" if v is None else f"{v:.2f}"
    print(f"  {name:28s} tasks left out: {t['false passes']:4d} false passes of {t['points']}, {t['under on both']} caught, {t['under on left-out only']} false alarms, rank r {rc(t['rank_correlation'])} | "
          f"examples left out: {e['false passes']:4d} false passes, {e['under on both']} caught")
for rule in rules:
    for a, v in checks[rule]["loosest setting the check passes"].items():
        print(f"  {rule:26s} loosest passing on {a:17s}: " + ("none" if v is None else f"{v['setting']:.4g} -> new test {v['new test']['disagree']} disagree"))
