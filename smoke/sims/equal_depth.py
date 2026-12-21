"""Two readings of the fitted gate on a fine grid of settings (step 0.0005), where the kept grid jumps from 0.98 to 0.995.

1. The gate against the tuned fixed layer at equal depth on the new tasks: the gate's strictest setting that runs no deeper
   than the fixed layer, the paired difference in agreement, and its 98% bootstrap interval over question groups
   resampled within each task. The setting is matched on new-task depth, as the matched-depth baseline is; this comparison
   was not declared before the runs.
2. What the selection methods return on the fine grid: risk control by group (walk from strict, stop at the first failure),
   and the loosest setting before the first familiar disagreement, each scored on the new tasks, beside the kept 0.995
   and the shallowest setting that reaches 99% on the new tasks (hindsight_99: chosen on the scored data, so a bound).
3. Each default rule's new-task disagreements with the full model, split by who gives the correct answer.

Run from smoke/, once per size; it fits the gate (seed 0) and reads the development splits, and writes
equal_depth.json and prints the same numbers:
    EXIT_OUT=results/a100/kev-4b hpc/run.sh python sims/equal_depth.py > results/a100/kev-4b/equal_depth.out
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
from exit_heads import splits

B, FINE = 10000, np.round(np.arange(0.9995, 0.5, -0.0005), 4)                # strict to loose


def interval(d, src, grp, level, seed=0):
    """Mean of d in points with its bootstrap interval, resampling question groups within each task -> [mean, lo, hi]."""
    rng = np.random.default_rng(seed); S, N = np.zeros(B), np.zeros(B)
    for t in np.unique(src):
        m = src == t; _, gi = np.unique(grp[m], return_inverse=True)
        s, n = np.bincount(gi, weights=d[m]), np.bincount(gi).astype(float)
        pick = rng.integers(0, len(s), (B, len(s))); S += s[pick].sum(1); N += n[pick].sum(1)
    lo, hi = np.percentile(100 * S / N, [50 * (1 - level), 100 - 50 * (1 - level)])
    return [float(100 * d.mean()), float(lo), float(hi)]


def by_task(d, src, level, seed=0):
    """The same interval with whole tasks resampled (a cluster bootstrap over the tasks) -> [lo, hi]."""
    rng = np.random.default_rng(seed); T = np.unique(src)
    s, n = (np.array([f(d[src == t]) for t in T], float) for f in (np.sum, len))
    pick = rng.integers(0, len(T), (B, len(T)))
    return np.percentile(100 * s[pick].sum(1) / n[pick].sum(1), [50 * (1 - level), 100 - 50 * (1 - level)]).tolist()


torch.manual_seed(0)
gate = g.fit_gate(*g.load("train"))
(arg, top), (farg, ftop) = g.load("heldout"), g.load("familiar")
score, fscore, L = gate(arg, top), gate(farg, ftop), arg.shape[1]
rows = splits()
src, grp = (np.array([f(r) for r in rows["heldout"]]) for f in (lambda r: next(iter(r["questions"].values())).get("src", "?"),
                                                                 lambda r: str(r["_meta"]["group_id"])))
fgrp = np.array([str(r["_meta"]["group_id"]) for r in rows["familiar"]])
gold = np.load(g.OUT / "exit_heads_preds.npz")["heldout_gold"]
acc = lambda ex: float((arg[np.arange(len(arg)), ex] == gold).mean())
saved = json.loads((g.OUT / "gate_rules.json").read_text())["tuned_familiar_0.99"]
assert np.allclose(g.point(arg, score >= 0.98), saved["learned"]["heldout"], atol=1e-9), "this gate is not the saved gate"


def split(ex):
    """New-task disagreements with the full model by who is correct -> [the exit, the full model, neither]."""
    a, full = arg[np.arange(len(arg)), ex], arg[:, -1]; d = a != full
    return [int((d & (a == gold)).sum()), int((d & (full == gold)).sum()), int((d & (a != gold) & (full != gold)).sum())]


def at(tau):
    """-> (new-task exits, agrees, familiar wrong groups, familiar depth) at one setting."""
    ex, ok = g.exits(arg, score >= tau); fex, fok = g.exits(farg, fscore >= tau)
    return ex, ok, len(set(fgrp[~fok])), float((fex + 1).mean() / L)


def row(tau):
    ex, ok, wrong, fdepth = at(tau)
    return {"setting": float(tau), "new_disagree": int((~ok).sum()), "new_agree": interval(ok.astype(float), src, grp, 0.95),
            "new_accuracy": acc(ex), "new_split": split(ex),
            "new_depth": float((ex + 1).mean() / L), "familiar_wrong_groups": wrong, "familiar_depth": fdepth}


fl = round(saved["fixed"]["heldout"][0] * L)                                  # the tuned fixed layer
fx_ok = arg[:, fl - 1] == arg[:, -1]
assert abs(fx_ok.mean() - saved["fixed"]["heldout"][1]) < 1e-9
tau = next(t for t in FINE if (at(t)[0] + 1).mean() / L <= fl / L)            # the strictest setting no deeper than the fixed layer
ex, ok = at(tau)[:2]; d = ok.astype(float) - fx_ok
G = len(set(fgrp))
rc = g.walk(FINE, lambda t: g.crc_passes(at(t)[2], G))
zero = g.walk(FINE, lambda t: at(t)[2] == 0)
hind = min((t for t in FINE if at(t)[1].mean() >= 0.99), key=lambda t: (at(t)[0] + 1).mean())   # chosen on the new tasks: a bound
out = {"questions": len(arg), "fixed_layer": fl, "fixed": [fl / L, float(fx_ok.mean())],
       "gate_at_fixed_depth": {"setting": float(tau), "depth": float((ex + 1).mean() / L), "agree": float(ok.mean()), "accuracy": acc(ex),
                               "minus_fixed": interval(d, src, grp, 0.98), "minus_fixed_tasks_resampled": by_task(d, src, 0.98), "gate_only_right": int((d > 0).sum()),
                               "fixed_only_right": int((d < 0).sum())},
       "risk_control_fine": row(rc), "no_familiar_disagreement": row(zero), "kept_0.995": row(0.995), "default_0.98": row(0.98),
       "hindsight_99": row(hind)}
layer, (t, m), (k, pm) = np.arange(1, L + 1)[None], saved["threshold"]["setting"], saved["patience"]["setting"]
fires = {"fixed": layer == fl, "threshold": (top >= t) & (layer >= m), "patience": (g.run_length(arg) >= k + 1) & (layer >= pm),
         "learned": score >= 0.98}
for f, fire in fires.items():
    assert np.allclose(g.point(arg, np.broadcast_to(fire, arg.shape)), saved[f]["heldout"], atol=1e-9), f
out["default_split"] = {f: split(g.exits(arg, np.broadcast_to(fire, arg.shape))[0]) for f, fire in fires.items()}
(g.OUT / "equal_depth.json").write_text(json.dumps(out, indent=1))
e = out["gate_at_fixed_depth"]; m = e["minus_fixed"]
print(f"{len(arg)} new-task questions, {G} familiar groups; fine grid of {len(FINE)} settings, step 0.0005; {B} resamples\n")
print(f"fixed layer {fl}: {100 * fx_ok.mean():.1f}% at depth {100 * fl / L:.1f}")
print(f"gate at setting {tau:.4f}: {100 * e['agree']:.1f}% at depth {100 * e['depth']:.1f}, accuracy {100 * e['accuracy']:.1f}")
print(f"gate minus fixed layer: {m[0]:+.2f} [{m[1]:+.2f}, {m[2]:+.2f}] (98%); gate alone right on {e['gate_only_right']}, "
      f"fixed layer alone on {e['fixed_only_right']}; with tasks resampled [{e['minus_fixed_tasks_resampled'][0]:+.2f}, {e['minus_fixed_tasks_resampled'][1]:+.2f}]\n")
for name in ("default_0.98", "risk_control_fine", "no_familiar_disagreement", "kept_0.995", "hindsight_99"):
    r = out[name]; a = r["new_agree"]
    print(f"{name:26s} setting {r['setting']:.4f} | familiar: {r['familiar_wrong_groups']} wrong groups, depth "
          f"{100 * r['familiar_depth']:.1f} | new tasks: {r['new_disagree']} disagree, {a[0]:.2f}% [{a[1]:.2f}, {a[2]:.2f}] "
          f"at depth {100 * r['new_depth']:.1f}, accuracy {100 * r['new_accuracy']:.1f}")
print("\ndefault settings, new-task disagreements where the exit is correct / the full model is correct / neither:")
for f, v in out["default_split"].items(): print(f"  {f:10s} {v[0]:3d} / {v[1]:3d} / {v[2]:3d}")
