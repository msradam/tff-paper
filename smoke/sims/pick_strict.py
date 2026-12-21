"""Pick the gate's setting from tasks the gate has not seen (#39).

Every procedure the paper tried picks the setting on the 433 familiar examples, and on Kev-4B and Kev-9B the familiar examples
run out of disagreements before the new tasks do. Here the setting comes from leaving whole tasks out:

  1. For each of the 22 familiar tasks in turn, fit the gate (seed 0, the same fit as gate_rules.py) on the training examples of
     every other task, so the gate has never seen the left-out task.
  2. Score that gate on the familiar examples of the left-out task. These examples are held out of the exit heads' training too,
     which the left-out task's training examples are not, so they are the only data allowed for tuning where the heads have not
     seen the example.
  3. The task's needed setting is the loosest setting on the fine grid (step 0.0005, as sims/equal_depth.py) reached walking from
     the strictest and stopping at the first setting where the task's agreement with the full model falls below 99%. With
     at most 49 examples a task, that means no disagreement. A task that fails even at 0.9995 needs the full model.
  4. The procedure's setting covers a share of the tasks: the loosest setting at least as strict as the needs of that share
     of the 22 tasks. Primary: 95% of them (21 of 22, so the strictest-needing task is set aside). Also reported, fixed here
     before any run: all 22 (the worst task). If more tasks than allowed need the full model, the setting is "never exits early".
  5. That setting is applied to the gate fit on all training examples, as in the paper, and scored once on the 11 new-task
     development tasks: agreement, depth, and a 98% interval with whole tasks resampled.

Fixed before the new tasks were scored: the group size (one task), the share (95%, and 100% as a second reading), the grid, the
99% criterion, the seed, and what counts as holding up: agreement of at least 99% on the new tasks at the size, so at most 7
disagreements of 764, while still exiting early ("never exits early" does not count). The author had seen the earlier procedures fail on the new tasks (the table in #39) when designing this one.
Nothing below was changed after the first run on the new tasks.

Run from smoke/, once per size; it reads the development splits and writes pick_strict.json and prints the same numbers:
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev --extra mlx python sims/pick_strict.py > results/a100/kev-4b/pick_strict.out
"""
import json, math, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g

B, HOLDS = 10_000, 0.99
FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                           # strict to loose
SHARES = {"primary": 0.95, "worst_task": 1.0}


def by_task(d, src, level, seed=0):
    """Interval of the mean of d in points with whole tasks resampled (as sims/equal_depth.py's by_task) -> [lo, hi]."""
    rng = np.random.default_rng(seed); T = np.unique(src)
    s, n = (np.array([f(d[src == t]) for t in T], float) for f in (np.sum, len))
    pick = rng.integers(0, len(T), (B, len(T)))
    return np.percentile(100 * s[pick].sum(1) / n[pick].sum(1), [50 * (1 - level), 100 - 50 * (1 - level)]).tolist()


def choose(needs, share):
    """The loosest setting at least as strict as the needs of `share` of the tasks; None = never exit early.
    `needs` maps a task to its needed setting (None: needs the full model)."""
    ascending = sorted(1.0 if v is None else v for v in needs.values())            # a setting at or above a task's need suits it
    v = ascending[math.ceil(share * len(ascending) - 1e-9) - 1]
    return None if v == 1.0 else v


def self_check():
    needs = {"a": 0.99, "b": 0.9, "c": 0.8, "d": 0.7, "e": None}
    assert choose(needs, 1.0) is None and choose(needs, 0.8) == 0.99 and choose(needs, 0.6) == 0.9 and choose(needs, 0.2) == 0.7
    twenty_two = {str(i): 0.5 + i / 100 for i in range(22)}                         # needs 0.50 ... 0.71
    assert choose(twenty_two, 0.95) == 0.7 and choose(twenty_two, 1.0) == 0.71


self_check()
torch.manual_seed(0)
tr_arg, tr_top = g.load("train"); farg, ftop = g.load("familiar"); arg, top = g.load("heldout")
z = np.load(g.OUT / "exit_heads_preds.npz")
tr_src, f_src, src = z["train_src"], z["familiar_src"], z["heldout_src"]
L = arg.shape[1]
gate = g.fit_gate(tr_arg, tr_top)
score = gate(arg, top)
saved = json.loads((g.OUT / "gate_rules.json").read_text())["tuned_familiar_0.99"]["learned"]
assert np.allclose(g.point(arg, score >= saved["setting"]), saved["heldout"], atol=1e-9), "this gate is not the saved gate"

needs = {}
for t in sorted(set(f_src)):
    keep = tr_src != t
    torch.manual_seed(0)
    left_out = g.fit_gate(tr_arg[keep], tr_top[keep])                          # never saw task t
    m = f_src == t
    s = left_out(farg[m], ftop[m])
    needs[t] = g.walk(FINE, lambda tau: g.exits(farg[m], s >= tau)[1].mean() >= HOLDS)


def scored(tau):
    """One setting on the new tasks. None = never exit early."""
    if tau is None:
        return {"setting": None, "disagree": 0, "agree": 1.0, "agree_ci": [100.0, 100.0], "depth": 1.0, "holds_up": False}
    ex, ok = g.exits(arg, score >= tau)
    return {"setting": float(tau), "disagree": int((~ok).sum()), "agree": float(ok.mean()), "agree_ci": by_task(ok.astype(float), src, 0.98),
            "depth": float(((ex + 1) / L).mean()), "holds_up": bool(ok.mean() >= HOLDS)}


rows = {name: {**scored(choose(needs, share)), "share": share} for name, share in SHARES.items()}
rows["default_0.98"], rows["kept_0.995"] = scored(0.98), scored(0.995)
ok_at = {t: g.exits(arg, score >= t) for t in FINE}
reach = [t for t in FINE if ok_at[t][1].mean() >= HOLDS]
hind = min(reach, key=lambda t: (ok_at[t][0] + 1).mean()) if reach else None     # chosen on the new tasks: a bound
rows["hindsight_99"] = scored(hind)
out = {"familiar_tasks": len(needs), "new_questions": len(arg), "new_tasks": len(set(src)), "holds_up_means": f"agreement >= {HOLDS}",
       "needs": {t: v for t, v in sorted(needs.items(), key=lambda kv: -(1.0 if kv[1] is None else kv[1]))}, "rows": rows}
(g.OUT / "pick_strict.json").write_text(json.dumps(out, indent=1))

fmt = lambda v: "full model" if v is None else f"{v:.4f}"
print(f"{len(needs)} familiar tasks left out one at a time; {len(arg)} new-task questions in {len(set(src))} tasks; fine grid of {len(FINE)} settings\n")
print("needed setting per left-out task, strictest first:")
print("  " + ", ".join(f"{fmt(v)}" for v in out["needs"].values()) + "\n")
for name, r in rows.items():
    lo, hi = r["agree_ci"]
    print(f"{name:13s} setting {fmt(r['setting']):>10s} | new tasks: {r['disagree']:3d} disagree, {100 * r['agree']:.2f}% [{lo:.2f}, {hi:.2f}] "
          f"at depth {100 * r['depth']:.1f} | {'holds up' if r['holds_up'] else 'does not hold up'}")
