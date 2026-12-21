"""An entropy rule, and two other ways to pick each rule's cutoff (#34). Exploratory: designed after seeing development
results, so it reports intervals and no verdict.

Entropy rule: exit at the first layer, from a minimum layer, whose entropy / log K is at most a cutoff. Its cutoffs are the
threshold rule's, written as two-option entropies, so on a two-option question the two rules make the same exits at matching
cutoffs and any difference in the signal has to come from questions with three or more options. Tuned like the other rules
(the lowest familiar depth with at least 99% agreement) and compared with the threshold rule, split by the number of options.
The two tuned settings stop at different depths, so their agreement is also compared at equal depth: both rules at one minimum
layer (the train split's), each mixed between two neighbouring cutoffs until its new-task depth equals the target, as the
paper's equal-depth comparisons mix two gate cutoffs. Depth needs no labels.

Cutoff methods, each on the familiar questions, none on new tasks:
    paper        the lowest-depth setting of the whole grid with at least 99% agreement (4 disagreements in 433)
    crc          conformal risk control at 1%, counting question groups: a group is wrong if any of its questions disagrees,
                 and (wrong groups + 1) / (groups + 1) <= 0.01 (1 group of 264)
    crc_question the same, counting questions as if they were independent (3 of 433)
    worst_task   at most one disagreeing question group inside every familiar task
The last three walk one list of settings from strict to loose and stop at the first setting that fails (the output also
names the loosest setting anywhere on the list that passes, to show when the stop is what decided). The threshold,
entropy and patience rules need their minimum exit layer fixed for that, so it comes from the train split (the layer the
paper's method would pick there), which the familiar questions play no part in.

What the crc promise assumes: new questions are drawn like the familiar ones, group by group; the list of settings was fixed
without those questions; and disagreement does not rise as the cutoff tightens, on average (the output counts the steps along
each list where it does on the familiar questions). It says nothing about new tasks. worst_task has no such promise: it is a
heuristic for how strict the cutoff would have to be to suit every familiar task.

Intervals: 95% bootstrap over question groups resampled within each task (10,000 resamples), on the new tasks, with the
settings held fixed, so they leave out the uncertainty from choosing the settings.

Run from smoke/ (EXIT_OUT picks another model's results, as for gate_rules.py; EXIT_LIMIT must match that run's):
    uv run --project ext/kev --extra mlx python entropy_cutoffs.py > results/entropy_cutoffs.out
Writes entropy_cutoffs.json in that folder.
"""
import json

import numpy as np
import torch

import gate_rules as g

TARGET, ALPHA, B, LEVEL = 0.99, 0.01, 10_000, 0.95
FAMILIES = ("fixed", "threshold", "entropy", "patience", "learned")          # patience+threshold has no single list
METHODS = ("paper", "crc", "crc_question", "worst_task")


def interval(v, src, grp, seed=0):
    """Mean of v over questions with its bootstrap interval, resampling question groups within each task -> [mean, lo, hi]."""
    rng = np.random.default_rng(seed); S, N = np.zeros(B), np.zeros(B)
    for t in np.unique(src):
        m = src == t
        _, gi = np.unique(grp[m], return_inverse=True)
        s, n = np.bincount(gi, weights=v[m]), np.bincount(gi).astype(float)
        pick = rng.integers(0, len(s), (B, len(s)))
        S += s[pick].sum(1); N += n[pick].sum(1)
    lo, hi = np.percentile(S / N, [50 * (1 - LEVEL), 100 - 50 * (1 - LEVEL)])
    return [float(v.mean()), float(lo), float(hi)]


def load(split):
    arg, top = g.load(split)
    scored = g.OUT / f"exit_heads_{split}.npz"                                # a split scored at the freeze
    z, pre, probs = (np.load(scored), "", "probs") if scored.exists() else (np.load(g.OUT / "exit_heads_preds.npz"), f"{split}_", f"{split}_trained_probs")
    K = z[f"{pre}K"]
    return {"arg": arg, "top": top, "ent": g.entropy(z[probs], K, top), "K": K, "src": z[f"{pre}src"], "gold": z[f"{pre}gold"]}


def per_question(d, fire):
    """-> exit index, depth, agrees, correct, each per question."""
    ex, ok = g.exits(d["arg"], fire)
    right = d["arg"][np.arange(len(ex)), ex] == d["gold"]
    return ex, (ex + 1) / d["arg"].shape[1], ok, right


def never(d):
    return np.zeros(d["arg"].shape, bool)                                 # only the last layer fires


def fire_of(fires, d, family, setting):
    """The setting's fire matrix; a setting of None never exits early."""
    return never(d) if setting is None else fires[(family, setting)]


def chosen(tuned, family):
    """The family's setting from gate_rules.tuned, or None if no setting reached the target (tuned leaves it out)."""
    return tuned[family]["setting"] if family in tuned else None


def at_depth(depth, ok, d):
    """depth, ok [settings, Q], strictest setting first -> per-question agreement of the mix of two neighbouring settings
    whose mean depth is d, or None if d is outside the list's range."""
    mean = depth.mean(1)
    for j in range(len(mean) - 1):
        hi, lo = mean[j], mean[j + 1]
        if lo - 1e-12 <= d <= hi + 1e-12:
            a = 0.0 if hi == lo else (hi - d) / (hi - lo)
            return (1 - a) * ok[j] + a * ok[j + 1]
    return None


def self_check():
    assert chosen({}, "threshold") is None and chosen({"fixed": {"setting": 3}}, "fixed") == 3
    assert fire_of({}, {"arg": np.zeros((2, 4))}, "fixed", None).sum() == 0
    assert np.allclose(at_depth(np.array([[0.8, 0.8], [0.4, 0.4]]), np.array([[1.0, 1.0], [0.0, 1.0]]), 0.6), [0.5, 1.0])
    v, src, grp = np.array([1.0, 1.0, 0.0, 0.0]), np.array(["a", "a", "b", "b"]), np.array(["x", "y", "z", "w"])
    assert interval(v, src, grp) == [0.5, 0.5, 0.5]                       # no spread within either task
    probs = np.array([[0.9], [0.1], [0.7], [0.1], [0.1], [0.1]], np.float32)
    e = g.entropy(probs, np.array([2, 4]), np.array([[0.9], [0.7]], np.float32))
    assert np.allclose(e[:, 0], [0.469, 1.3568 / 2], atol=1e-3)


def main():
    self_check(); g.self_check()
    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    D = {s: load(s) for s in ("train", "familiar", "heldout")}
    from exit_heads import splits                                         # the questions, in the order exit_heads.py ran them
    for s, rows in splits().items():
        src = [next(iter(r["questions"].values())).get("src", "?") for r in rows]
        assert src == D[s]["src"].tolist(), "questions do not match the saved run; set the same EXIT_LIMIT"
        D[s]["grp"] = np.array([str(r["_meta"]["group_id"]) for r in rows])

    L = D["familiar"]["arg"].shape[1]
    fires = {s: g.rules(d["arg"], d["top"], gate, d["ent"]) for s, d in D.items()}
    pts = {s: {k: g.point(D[s]["arg"], f) for k, f in fires[s].items()} for s in fires}
    paper = g.tuned(pts["familiar"], pts["heldout"], TARGET)
    saved = g.OUT / "gate_rules.json"
    if saved.exists():                                                    # same settings as gate_rules.py chose
        for f, r in json.loads(saved.read_text())[f"tuned_familiar_{TARGET}"].items():
            assert json.loads(json.dumps(chosen(paper, f))) == r["setting"], f"{f} differs from gate_rules.json"

    held, fam = D["heldout"], D["familiar"]
    ci = lambda v, m=slice(None): interval(v[m].astype(float), held["src"][m], held["grp"][m])
    report = {"target": TARGET, "alpha": ALPHA, "level": LEVEL, "layers": L, "familiar_questions": len(fam["K"]),
              "familiar_groups": len(set(fam["grp"])), "new_questions": len(held["K"]), "new_groups": len(set(held["grp"]))}

    # ------------------------------------------------------------ the entropy rule against the threshold rule
    run = {f: per_question(held, fire_of(fires["heldout"], held, f, chosen(paper, f))) for f in ("threshold", "entropy")}
    run_fam = {f: per_question(fam, fire_of(fires["familiar"], fam, f, chosen(paper, f))) for f in ("threshold", "entropy")}
    mismatches = 0                                                        # matching cutoffs on two-option questions
    for s in D:
        two = D[s]["K"] == 2
        for t, c in zip(g.T_GRID, g.E_GRID):
            for m in sorted({k[1][1] for k in fires[s] if k[0] == "threshold"}):
                a = g.exits(D[s]["arg"][two], fires[s][("threshold", (t, m))][two])[0]
                b = g.exits(D[s]["arg"][two], fires[s][("entropy", (c, m))][two])[0]
                mismatches += int((a != b).sum())
    named = {"threshold": "top_probability", "entropy": "entropy_over_log_k"}
    ent = {"settings": {f: None if chosen(paper, f) is None else dict(zip((cutoff, "min_layer"), chosen(paper, f)))
                        for f, cutoff in named.items()},
           "two_option_exit_mismatches_at_matching_cutoffs": mismatches, "by_options": {}}
    masks = {"all": lambda K: K > 0, "2 options": lambda K: K == 2, "3 or more": lambda K: K > 2}
    for name, mask in masks.items():
        mh, mf = mask(held["K"]), mask(fam["K"])
        row = {"familiar_questions": int(mf.sum()), "new_questions": int(mh.sum())}
        for f in ("threshold", "entropy"):
            _, depth, ok, right = run[f]
            row[f] = {"familiar_depth": float(run_fam[f][1][mf].mean()), "familiar_agree": float(run_fam[f][2][mf].mean()),
                      "depth": ci(depth, mh), "agree": ci(ok, mh), "accuracy": ci(right, mh)}
        t, e = run["threshold"], run["entropy"]
        row["entropy_minus_threshold"] = {"depth": ci(e[1] - t[1], mh), "agree": ci(e[2].astype(float) - t[2], mh),
                                          "accuracy": ci(e[3].astype(float) - t[3], mh)}
        row["new_exit_layer_changed"] = {"earlier": int((e[0] < t[0])[mh].sum()), "later": int((e[0] > t[0])[mh].sum())}
        row["familiar_exit_layer_changed"] = int((run_fam["entropy"][0] != run_fam["threshold"][0])[mf].sum())
        ent["by_options"][name] = row
    report["entropy"] = ent

    # ------------------------------------------------------------ the two signals at equal depth, one minimum layer
    train_paper = g.tuned(pts["train"], pts["train"], TARGET)
    deepest = L - 4                                                      # the largest minimum layer in the grid
    min_layer = {f: deepest if chosen(train_paper, f) is None else chosen(train_paper, f)[1]
                 for f in ("threshold", "entropy", "patience")}
    report["min_layer_from_train"] = min_layer
    m = min_layer["threshold"]
    curve = {}
    for f in ("threshold", "entropy"):
        out = [per_question(held, fires["heldout"][(f, s)]) for s in g.path(f, L, m)]
        curve[f] = (np.stack([o[1] for o in out]), np.stack([o[2] for o in out]).astype(float))
    equal = {"min_layer": m, "rows": []}
    for name, mask in masks.items():
        mh = mask(held["K"])
        for source in ("threshold", "entropy"):                           # the depth each tuned rule stops at
            d = float(run[source][1][mh].mean())
            ok = {f: at_depth(c[0][:, mh], c[1][:, mh], d) for f, c in curve.items()}
            row = {"options": name, "depth": d, "depth_of_tuned": source}
            if all(v is not None for v in ok.values()):
                sub_ci = lambda v: interval(v, held["src"][mh], held["grp"][mh])
                row.update({f: sub_ci(v) for f, v in ok.items()}, entropy_minus_threshold=sub_ci(ok["entropy"] - ok["threshold"]))
            equal["rows"].append(row)
    report["equal_depth"] = equal

    # ------------------------------------------------------------ the cutoff methods
    G = len(set(fam["grp"]))

    def familiar_ok(f, s):
        return g.exits(fam["arg"], fire_of(fires["familiar"], fam, f, s))[1]

    passes = {"crc": lambda ok: g.crc_passes(len(set(fam["grp"][~ok])), G, ALPHA),
              "crc_question": lambda ok: g.crc_passes(int((~ok).sum()), len(ok), ALPHA),
              "worst_task": lambda ok: g.worst_task_disagreements(ok, fam["grp"], fam["src"]) <= 1}
    cut = {}
    for f in FAMILIES:
        settings = g.path(f, L, min_layer.get(f))
        wrong = [int((~familiar_ok(f, s)).sum()) for s in settings]       # from strict to loose
        cut[f] = {"steps": len(settings), "steps_where_disagreement_falls_as_cutoff_loosens": int((np.diff(wrong) < 0).sum())}
        base = None
        for method in METHODS:
            s = chosen(paper, f) if method == "paper" else g.walk(settings, lambda x: passes[method](familiar_ok(f, x)))
            _, depth, ok, right = per_question(held, fire_of(fires["heldout"], held, f, s))
            _, fdepth, fok, _ = per_question(fam, fire_of(fires["familiar"], fam, f, s))
            r = {"setting": s, "familiar_depth": float(fdepth.mean()), "familiar_disagreements": int((~fok).sum()),
                 "familiar_disagreeing_groups": len(set(fam["grp"][~fok])),
                 "depth": ci(depth), "agree": ci(ok), "accuracy": ci(right),
                 "new_tasks_at_99": int(sum(ok[held["src"] == t].mean() >= TARGET for t in np.unique(held["src"]))),
                 "new_task_worst_agree": float(min(ok[held["src"] == t].mean() for t in np.unique(held["src"])))}
            if method == "paper": base = (depth, ok.astype(float))
            else:
                r["minus_paper"] = {"depth": ci(depth - base[0]), "agree": ci(ok - base[1])}
                r["loosest_passing_anywhere"] = next((x for x in reversed(settings) if passes[method](familiar_ok(f, x))), None)
            cut[f][method] = r
    report["cutoffs"] = cut
    (g.OUT / "entropy_cutoffs.json").write_text(json.dumps(report, indent=1))
    show(report)


def fmt(x, signed=False):
    sign = "+" if signed else ""
    return f"{x[0]:{sign}.3f} [{x[1]:{sign}.3f}, {x[2]:{sign}.3f}]"


def show(r):
    e = r["entropy"]
    print(f"{r['familiar_questions']} familiar questions ({r['familiar_groups']} groups) for choosing settings; "
          f"{r['new_questions']} new-task questions ({r['new_groups']} groups) for scoring; {100 * r['level']:.0f}% intervals\n")
    print("Entropy rule against the threshold rule, both tuned to 99% on familiar")
    for f, s in e["settings"].items():
        print(f"  {f:10s} " + ("never exits" if s is None else ", ".join(f"{k} {v:.4g}" for k, v in s.items())))
    print(f"  two-option exits that differ at matching cutoffs, over every setting: {e['two_option_exit_mismatches_at_matching_cutoffs']}")
    for name, row in e["by_options"].items():
        ch = row["new_exit_layer_changed"]
        print(f"\n  {name}: {row['new_questions']} new-task questions; exit layer changed on {ch['earlier'] + ch['later']} "
              f"({ch['earlier']} earlier, {ch['later']} later); {row['familiar_exit_layer_changed']} of {row['familiar_questions']} familiar")
        for f in ("threshold", "entropy"):
            x = row[f]
            print(f"    {f:20s} familiar {x['familiar_depth']:.3f}/{x['familiar_agree']:.3f} | new depth {fmt(x['depth'])} "
                  f"agree {fmt(x['agree'])} accuracy {fmt(x['accuracy'])}")
        d = row["entropy_minus_threshold"]
        print(f"    {'entropy - threshold':20s} {'':22s}| new depth {fmt(d['depth'], True)} agree {fmt(d['agree'], True)} "
              f"accuracy {fmt(d['accuracy'], True)}")
    q = r["equal_depth"]
    print(f"\nAt equal depth (new tasks, both rules from layer {q['min_layer']}): agreement, and entropy - threshold")
    for x in q["rows"]:
        head = f"  {x['options']:10s} depth {x['depth']:.3f} (tuned {x['depth_of_tuned']}'s)"
        if "threshold" not in x:
            print(f"{head}: outside one rule's range"); continue
        print(f"{head}: threshold {fmt(x['threshold'])} entropy {fmt(x['entropy'])} difference {fmt(x['entropy_minus_threshold'], True)}")
    print("\nCutoff methods (settings chosen on familiar, scored on new tasks); minimum layers from train:",
          r["min_layer_from_train"])
    for f, c in r["cutoffs"].items():
        print(f"\n  {f}: {c['steps']} settings on the list, disagreement falls at "
              f"{c['steps_where_disagreement_falls_as_cutoff_loosens']} steps as the cutoff loosens")
        def name(v):
            if v is None: return "never exits"
            return str(tuple(round(y, 4) for y in v) if isinstance(v, (tuple, list)) else v)
        for m in METHODS:
            x = c[m]
            s = name(x["setting"])
            tail = "" if m == "paper" else f" | agree - paper {fmt(x['minus_paper']['agree'], True)}"
            if m != "paper" and name(x["loosest_passing_anywhere"]) != s:
                tail += f" | passes again at {name(x['loosest_passing_anywhere'])}"
            print(f"    {m:13s} {s:14s} familiar depth {x['familiar_depth']:.3f}, {x['familiar_disagreements']} wrong "
                  f"({x['familiar_disagreeing_groups']} groups) | new depth {fmt(x['depth'])} agree {fmt(x['agree'])} "
                  f"worst task {x['new_task_worst_agree']:.3f}{tail}")


if __name__ == "__main__":
    main()
