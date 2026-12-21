"""The quick fix on the sparse gate (#66): Table tab:adapt-main's protocol, applied to the few-check gate at its frozen settings.

For each new task, label 20 of its questions with the full model and raise the gate's setting for that task until it agrees on all
20 (the full model ends the path). 200 draws, the same ones as sims/h3_quickfix_all.py, scored on the rest of the split. The matched
baseline is one setting for all tasks on the same path, mixed between two adjacent steps so its depth equals the quick fix's. The
gain is quick fix minus baseline: the mean over draws (the table's Gain column), and the per-question estimate with the 98%
interval and verdict of sims/dev_intervals.py. The gate's layers, weights and setting
come from freeze/<size>.json; nothing is fit or tuned here. Run after the fact, on saved answers.

The path is the frozen setting, then every setting of sims/h3_pilot.py's grid above it, then the full model. The same code also
redoes the every-head gate and stops unless it reproduces the saved results/h3/quickfix_all_n20 draws, if that file is there.

Run from smoke/, once per size:
    SPLIT=test_new EXIT_OUT=results/a100/kev-4b uv run --project ext/kev --extra mlx python sims/quickfix_sparse.py
writes quickfix_sparse_{SPLIT}.json in that folder (quickfix_sparse.json on the development split).
"""
import sys
sys.argv = ["x", "20", "200"]
_src = open(sys.path[0] + "/h3_pilot.py").read(); assert "WS = tuple(" in _src
exec(_src.split("WS = tuple(")[0])                                        # setup: arg, top, gold, src, grp, TASKS, TIDX, T, jF, OG

from pathlib import Path

B, ALPHA, MARGIN = 10_000, 0.02, 0.5                                        # as sims/dev_intervals.py
freeze = json.load(open(f"freeze/{Path(g.OUT).name}.json"))
nT, gidx = len(TASKS), {t: np.unique(grp[src == t], return_inverse=True)[1] for t in sorted(set(src))}


def interval(d):
    """d: per-question differences in points -> (estimate, lo, hi), resampling question groups within tasks."""
    rng = np.random.default_rng(0); S = np.zeros(B); C = np.zeros(B)
    for t in TASKS:
        gi = gidx[t]; G = gi.max() + 1
        s = np.bincount(gi, weights=d[TIDX[t]], minlength=G); n = np.bincount(gi, minlength=G).astype(float)
        pick = rng.integers(0, G, (B, G)); S += s[pick].sum(1); C += n[pick].sum(1)
    lo, hi = np.percentile(S / C, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(d.mean()), float(lo), float(hi)


def verdict(est, lo, hi):
    return "gain" if lo > 0 and est >= MARGIN else "no help" if hi < MARGIN else "inconclusive"


def sparse_path(rule):
    """-> (settings, [Q, settings, (agrees, depth, right)]) for a few-check gate, scored as freeze.few scores it."""
    cols = np.array([l - 1 for l in sorted(rule["heads"])] + [L - 1])
    score = 1 / (1 + np.exp(-(g.features(arg[:, cols], top[:, cols]) @ np.array(rule["weights"], np.float32) + rule["bias"])))
    settings = [rule["setting"]] + [float(t) for t in T if t > rule["setting"]] + [np.inf]      # inf: never exits early
    out = []
    for s in settings:
        ex, ok = g.exits(arg[:, cols], score >= s)
        out.append(np.stack([ok, (cols[ex] + 1) / L, arg[I, cols[ex]] == gold], -1))
    return settings, np.stack(out, 1).astype(float)


def matched_p(P, d, rest):
    """the one setting for all tasks, mixed between two adjacent steps of the path, whose depth on rest is d."""
    dep = P[rest, :, 1].mean(0)
    if not dep[0] - 1e-9 <= d <= dep[-1] + 1e-9: return None
    j1 = int(np.clip(np.searchsorted(dep, d), 1, P.shape[1] - 1)); j0 = j1 - 1
    a = 0.0 if dep[j1] == dep[j0] else (d - dep[j0]) / (dep[j1] - dep[j0])
    return (1 - a) * P[:, j0] + a * P[:, j1]


def quick_fix(P):
    """-> per-draw summaries of the frozen setting and the quick fix, per-question gains [draws, Q], and the quick fix's sums by task."""
    assert (np.diff(P[:, :, 1].mean(0)) >= -1e-9).all(), "depth must not fall along the path"
    rng = random.Random(0)
    res = {k: [] for k in ("frozen depth", "frozen agree", "frozen acc", "depth", "agree", "acc", "moved", "full")}
    gain, sums = np.full((R, Q), np.nan), np.zeros((R, nT, 3))
    for r in range(R):
        rest = np.zeros(Q, bool); O = np.zeros((Q, 3)); steps = []
        for t in TASKS:                                                         # same draws as sims/h3_pilot.py
            gs = sorted(set(grp[src == t])); rng.shuffle(gs); cal = []
            for gid in gs:
                idx = np.where(grp == gid)[0]
                if len(cal) + len(idx) <= N: cal += idx.tolist()
                if len(cal) == N: break
            assert len(cal) == N, t
            rest[TIDX[t]] = True; rest[cal] = False
            j = int(np.where(P[cal, :, 0].min(0) == 1)[0][0]); steps.append(j)    # first step that agrees on all N
            O[TIDX[t]] = P[TIDX[t], j]
        sums[r] = [O[rest & (src == t)].sum(0) for t in TASKS]
        for name, Oa in (("frozen ", P[:, 0]), ("", O)):
            for k, i in (("agree", 0), ("depth", 1), ("acc", 2)): res[name + k].append(Oa[rest, i].mean())
        res["moved"].append(np.mean([j > 0 for j in steps])); res["full"].append(np.mean([j == P.shape[1] - 1 for j in steps]))
        b = matched_p(P, O[rest, 1].mean(), rest)
        if b is not None: gain[r, rest] = O[rest, 0] - b[rest, 0]
    return {k: np.array(v) for k, v in res.items()}, gain, sums


def row(P):
    res, gain, sums = quick_fix(P)
    d = 100 * np.nanmean(gain, axis=0); assert not np.isnan(d).any()
    est, lo, hi = interval(d)
    pct = lambda k: float(100 * res[k].mean())
    return {"no_adaptation": {"depth": pct("frozen depth"), "agree": pct("frozen agree"), "accuracy": pct("frozen acc"),
                              "disagree_on_whole_split": int((P[:, 0, 0] == 0).sum()), "questions": Q},
            "quick_fix": {"depth": pct("depth"), "agree": pct("agree"), "accuracy": pct("acc"),
                          "gain_mean_over_draws": float(100 * np.nanmean([np.nanmean(x) for x in gain if not np.isnan(x).all()])),
                          "gain_per_question": est, "interval_98": [lo, hi], "verdict": verdict(est, lo, hi),
                          "agree_5th_percentile_of_draws": float(100 * np.percentile(res["agree"], 5)),
                          "draws_at_99_or_more": int((res["agree"] >= 0.99 - 1e-12).sum()), "draws": R,
                          "draws_without_a_matched_baseline": int(np.isnan(gain).all(1).sum()),
                          "draws_where_gain_is_not_zero": int((np.abs(np.nan_to_num(gain)).max(1) > 1e-9).sum()),
                          "task_draws_that_raised_the_setting": float(res["moved"].mean()),
                          "task_draws_that_reached_the_full_model": float(res["full"].mean())}}, sums


every, sums = row(OG[:, jF:, :])
saved = Path(OUT) / f"h3/quickfix_all_n{N}{g.TAG}.npz"
if saved.exists():
    assert R == 200 and np.allclose(sums, np.load(saved)["arm_learned_quick_fix"]), f"the every-head gate does not reproduce {saved}"
    print(f"every-head gate: the {R} draws reproduce {saved}")
rules = {"standard tuning": freeze["sparse_gate"]}
if Path(g.OUT).name == "kev-9b": rules["tasks left out"] = freeze["unseen_rules"]["learned, unseen tasks"]
out = {"model": freeze["model"], "split": g.SPLIT, "labeled_per_task": N, "draws": R, "every_head_gate_for_reference": every, "sparse_gate": {}}
for name, rule in rules.items():
    settings, P = sparse_path(rule)
    out["sparse_gate"][name] = {"heads": sorted(rule["heads"]), "setting": rule["setting"], "path_steps": len(settings)} | row(P)[0]
(Path(OUT) / f"quickfix_sparse{g.TAG}.json").write_text(json.dumps(out, indent=1))
for name, r in (("every head", every), *((f"sparse, {k}", v) for k, v in out["sparse_gate"].items())):
    a, q = r["no_adaptation"], r["quick_fix"]
    print(f"{name:24s} no adaptation {a['depth']:.1f} / {a['agree']:.1f} / {a['accuracy']:.1f} ({a['disagree_on_whole_split']} of {Q}) | quick fix {q['depth']:.1f} / {q['agree']:.1f} / {q['accuracy']:.1f}, "
          f"gain {q['gain_mean_over_draws']:+.2f} (per question {q['gain_per_question']:+.2f}, [{q['interval_98'][0]:+.2f}, {q['interval_98'][1]:+.2f}]) {q['verdict']}, nonzero in {q['draws_where_gain_is_not_zero']} draws; {q['draws_at_99_or_more']} of {R} draws at 99% or more")
