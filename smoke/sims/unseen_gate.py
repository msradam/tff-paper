"""Tune the exit rules with few checks on tasks the exit heads have not seen.

The sparse gate is fit on the examples its exit heads were trained on, and its setting is picked on new examples of the same
tasks. There a head almost always agrees with the full model (at layer 14 of Kev-0.8B it disagrees on 1.8% and 2.8%), but on a
new task it disagrees far more often (10.7%), so the gate never sees the case it exists for. Here every answer the rule is
tuned on comes from heads that did not train on that example's task:

  1. Split the familiar tasks into 5 folds. Each fold holds out one kind of public task whole (news, reviews, topics, intents,
     inference). Kev's own rule tasks are spread over the folds whole, largest first into the smallest fold, because the new
     tasks include unseen rule tasks while the heads have seen other rule tasks. No question group is in two folds.
  2. For each fold, train one head per layer on the training examples of the other folds, with exit_heads.py's recipe, and
     read out every familiar example of the fold (the 2,183 that trained the shipped heads and the 433 that tune them).
     Together these are the "unseen-task answers" of all 2,616 familiar examples.
  3. Choose head layers as sims/sparse_gate.py does (add the layer that lowers the mean predicted time most, stop when none
     does), but on the unseen-task answers, and take each candidate's setting by risk control: the loosest setting, walking a
     fine grid from strict, at which (wrong question groups + 1) / (groups + 1) is at most 1%. The gate is fit on the
     unseen-task answers too, and while a setting is picked each fold is scored by a gate fit on the other folds.
  4. The final gate is fit on all unseen-task answers and reads the shipped heads, which do not change. It is scored once on
     the new tasks. The threshold and entropy rules get the same search and the same criterion.

Fixed on Dec 12, before any of these rules was scored on a new task: the folds, the recipe, the criterion, the grids, the seeds,
the three rules and this decision. The learned gate tuned this way replaces the paper's sparse gate only if
  (a) it agrees with the full model on at least 99% of the 764 new-task development examples (at most 7 disagreements) at all
      three sizes, with a predicted speedup above 1.00x at each, or
  (b) it meets 99% wherever the sparse gate does (Kev-0.8B and, at 7 disagreements, Kev-4B) and is predicted faster at every size.
Otherwise the paper keeps the sparse gate and reports this as the test its conclusion names. The author had seen the sparse
gate miss on Kev-9B, and why, when designing it. The test split has the same 11 new tasks, so it does not test that choice.

The control (--same-tasks), fixed on Dec 12 before it was run. The rules above differ from the familiar-tuned ones in four ways:
the heads had not seen the task, there are 2,616 tuning examples in place of 433, 1% of groups may be wrong, and the search
picks other layers. The control keeps the last three and changes the first. Its 5 folds are question groups drawn inside each
task, so every answer comes from heads that trained on the task but not on the example or its rewordings. Examples, recipe,
criterion, grids and seeds are the same. How Kev-9B will be read, on the 764 new-task development examples:
  (a) the control's gate is under 99% and the unseen-task gate's lead over it has a 98% interval above zero: leaving the
      tasks out is what helps;
  (b) the control's gate reaches 99%: the larger tuning set and the 1% criterion are enough, and the paper says so;
  (c) anything else: the two are not separated.
The control is never a candidate for the main setting. Kev-0.8B and Kev-4B are reported beside it.

Run from smoke/, once per size, on a GPU machine (the heads train on its CPU). Add --same-tasks to the last three for the
control, which writes same_task_preds.npz and same_task_gate.json:
    EXIT_OUT=... hpc/run.sh python exit_heads.py --cache train            # and --cache familiar: the hidden states, not in git
    EXIT_OUT=... hpc/run.sh python sims/unseen_gate.py --heads            # -> unseen_preds.npz
    EXIT_OUT=... hpc/run.sh python sims/unseen_gate.py                    # tunes on it -> unseen_gate.json, no new task read
    EXIT_OUT=... hpc/run.sh python sims/unseen_gate.py --new              # scores the saved rules on the new tasks
"""
import argparse, collections, json, sys, time
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec

KINDS = {"news": ("agnews", "agnews_yn"), "reviews": ("amazon", "imdb", "sst5", "yelp", "yelp_yn"), "topics": ("dbpedia14", "trec"),
         "intents": ("banking77",), "inference": ("boolq", "mnli")}
FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                                  # strict to loose
GRID = {"learned": FINE, "threshold": FINE, "entropy": np.geomspace(1e-4, 1, 600)}
PREDS, RULES, PARTS = g.OUT / "unseen_preds.npz", g.OUT / "unseen_gate.json", list(KINDS)      # main() changes these for the control
SAME = False


def folds(src, grp):
    """Fold of each example. Tasks that share a question group move together."""
    kind = {t: i for i, ts in enumerate(KINDS.values()) for t in ts}
    root = {t: t for t in set(src)}
    def find(t):
        while root[t] != t: t = root[t]
        return t
    first = {}
    for t, q in zip(src, grp): root[find(t)] = find(first.setdefault(q, t))
    units = collections.defaultdict(list)
    for t in sorted(root): units[find(t)].append(t)
    n, of, size = collections.Counter(src), {}, np.zeros(len(KINDS), int)
    public = [u for u in units.values() if any(t in kind for t in u)]
    for u in public:
        f = {kind.get(t) for t in u}
        assert len(f) == 1 and None not in f, f"a question group spans two kinds of task: {u}"
        for t in u: of[t] = min(f)
        size[of[u[0]]] += sum(n[t] for t in u)
    for u in sorted((u for u in units.values() if u not in public), key=lambda u: (-sum(n[t] for t in u), u[0])):
        f = int(size.argmin()); size[f] += sum(n[t] for t in u)
        for t in u: of[t] = f
    return np.array([of[t] for t in src])


def same_task_folds(src, grp):
    """The control's fold of each example: each question group goes, in a random order, to the fold with the fewest examples of
    its task so far, then the fewest of all tasks, so a task is spread over as many folds as it can be. Groups stay whole. Kev's
    random rules (composition_rand:...) have one group each, so they count as one task."""
    task = np.array([t.split(":")[0] for t in src])
    rng, fold = np.random.default_rng(0), np.full(len(src), -1)
    for t in sorted(set(task)):
        for q in rng.permutation(np.unique(grp[(task == t) & (fold < 0)])):
            own, all_ = (np.bincount(fold[m & (fold >= 0)], minlength=len(KINDS)) for m in (task == t, fold >= 0))
            fold[grp == q] = np.lexsort((all_, own))[0]
    return fold


def train_folds():
    """Train each fold's heads and save every familiar example's answers from the heads that did not see its task."""
    import copy
    import exit_heads as eh
    from kev.model import PointerHead
    sets, C = eh.splits(), {s: np.load(g.OUT / "cache" / f"{s}.npz") for s in ("train", "familiar")}
    H = np.concatenate([C[s]["H"] for s in C]); K = np.concatenate([C[s]["K"] for s in C]); src = np.concatenate([C[s]["src"] for s in C]).astype(str)
    start = np.concatenate([C["train"]["start"], C["familiar"]["start"] + len(C["train"]["H"])])
    train = np.arange(len(K)) < len(C["train"]["K"])
    rows = sets["train"] + sets["familiar"]
    assert [next(iter(r["questions"].values())).get("src", "?") for r in rows] == src.tolist()
    grp = np.array([str(r["_meta"]["group_id"]) for r in rows]); fold = (same_task_folds if SAME else folds)(src, grp); L = H.shape[1]
    task = np.array([t.split(":")[0] for t in src])
    if SAME: print(f"{np.mean([not (train & (fold != f) & (task == t)).any() for t, f in zip(task, fold)]):.1%} of examples come from heads that did not see their task")
    for f, k in enumerate(PARTS): print(f"fold {f} ({k}): {(fold == f).sum()} examples, {len(set(src[fold == f]))} tasks, heads train on {(train & (fold != f)).sum()}")
    w = {k[7:]: torch.from_numpy(C["train"][k]).float() for k in C["train"].files if k.startswith("head24_")}
    base = PointerHead(H.shape[2], w["q.weight"].shape[0]).float(); base.load_state_dict(w); base.temperature = float(C["train"]["head_temperature"]); base.eval()
    last = torch.from_numpy(H[:, -1].astype(np.float32)); saved = np.load(g.OUT / "exit_heads_preds.npz")
    per_layer, t0 = [], time.time()
    for l in range(L):
        Hl = torch.from_numpy(H[:, l].astype(np.float32)); out = [None] * len(K)
        if l == L - 1: per_layer.append(eh.readout(base, last, start, K)); continue
        if l == L // 2:                                                              # the recipe on all training examples must give back the shipped head
            p = eh.readout(eh.train_head(base, Hl, last, start[train], K[train], seed=l), Hl, start[~train], K[~train])
            ref = saved["familiar_trained_arg"][:, l]; off = int((np.array([x.argmax() for x in p]) != ref).sum())
            d = np.abs(np.array([x.max() for x in p]) - saved["familiar_trained_top"][:, l]).mean()
            # the states are recomputed in 16 bits, so a few answers near a tie may flip: up to 1% is rounding, more is another recipe
            print(f"layer {l + 1} retrained on every task: {off} of {len(ref)} answers differ from the shipped head's, mean top-probability difference {d:.1e}"); assert off <= 0.01 * len(ref)
        for f in range(len(KINDS)):
            fit, read = np.flatnonzero(train & (fold != f)), np.flatnonzero(fold == f)
            for q, p in zip(read, eh.readout(eh.train_head(base, Hl, last, start[fit], K[fit], seed=l), Hl, start[read], K[read])): out[q] = p
        per_layer.append(out)
    p = eh.pack(per_layer)
    full = np.concatenate([saved["train_trained_arg"][:, -1], saved["familiar_trained_arg"][:, -1]])
    off = int((p["arg"][:, -1] != full).sum()); print(f"full model: {off} of {len(full)} answers differ from the saved ones"); assert off <= 0.01 * len(full)
    np.savez(PREDS, **p, K=K, src=src, group=grp, fold=fold, train=train)
    print(f"trained {len(KINDS)} x {L - 1} heads in {time.time() - t0:.0f}s -> {PREDS}")


def passes(ok, grp):
    return g.crc_passes(len(np.unique(grp[~ok])), len(np.unique(grp)))


def run(arg, score, S, s, rule, cost):
    """-> agrees, exit layer, predicted ms per example, the rule reading the heads at layers S at setting s. `score` is [Q, |S| + 1]."""
    cols = np.array([l - 1 for l in S] + [arg.shape[1] - 1])
    score, s = np.asarray(score, np.float64), float(s)                               # so a saved setting compares as it did when picked
    ex, ok = g.exits(arg[:, cols], score <= s if rule == "entropy" else score >= s)
    return ok, cols[ex] + 1, (cols[ex] + 1) * cost["layer_ms"] + (ex + 1) * cost["head_and_read_ms"]


def fit(d, S, keep):
    cols = [l - 1 for l in S] + [d["arg"].shape[1] - 1]
    torch.manual_seed(0)
    return g.fit_gate(d["arg"][keep][:, cols], d["top"][keep][:, cols])


def scores(d, S, rule):
    """The rule's score at each head of S for the tuning examples. The gate's are from a gate that did not see the example's fold."""
    cols = [l - 1 for l in S] + [d["arg"].shape[1] - 1]
    if rule != "learned": return d["top" if rule == "threshold" else "ent"][:, cols]
    out = np.zeros((len(d["arg"]), len(cols)), np.float32)
    for f in np.unique(d["fold"]):
        m = d["fold"] == f
        out[m] = fit(d, S, ~m)(d["arg"][m][:, cols], d["top"][m][:, cols])
    return out


def tune(d, S, rule, cost):
    """-> (mean predicted ms, setting) at the loosest setting risk control allows, or None."""
    sc = scores(d, S, rule)
    s = g.walk(GRID[rule], lambda v: passes(run(d["arg"], sc, S, v, rule, cost)[0], d["group"]))
    return None if s is None else (float(run(d["arg"], sc, S, s, rule, cost)[2].mean()), float(s))


def search(d, rule, cost):
    S, best, trace = [], (np.inf, None), []
    while True:
        tried = [(t, sorted(S + [l])) for l in range(1, d["arg"].shape[1]) if l not in S and (t := tune(d, sorted(S + [l]), rule, cost))]
        if not tried or min(tried)[0][0] >= best[0] - 1e-4: return S, best[1], trace
        best, S = min(tried); trace.append({"heads": S, "setting": best[1], "predicted_ms": best[0]})


def summary(ok, layer, ms, L, full):
    return {"agree": float(ok.mean()), "disagree": int((~ok).sum()), "depth": float(layer.mean() / L), "predicted_ms": float(ms.mean()), "predicted_x": full / float(ms.mean())}


def tuning(d, cost):
    L, full = d["arg"].shape[1], cost["full_pass_ms"]
    G = len(np.unique(d["group"])); off = 100 * (d["arg"] != d["arg"][:, [-1]]).mean(0)
    sp = json.loads((g.OUT / "sparse_gate.json").read_text())
    print(f"{len(d['arg'])} familiar examples in {G} groups; heads that did not see the {'example' if SAME else 'task'} disagree on " + ", ".join(f"{off[l - 1]:.1f}% at layer {l}" for l in sp["heads"]))
    # the paper's sparse gate on the same answers: does this predict how it does on new tasks?
    lin = lambda a, t: 1 / (1 + np.exp(-(g.features(a, t) @ np.array(sp["weights"]) + sp["bias"])))
    cols = [l - 1 for l in sp["heads"]] + [L - 1]
    r = run(d["arg"], lin(d["arg"][:, cols], d["top"][:, cols]), sp["heads"], sp["setting"], "learned", cost)
    print(f"the paper's sparse gate on them: {100 * r[0].mean():.1f}% agree (on the new tasks {100 * sp['new']['agree']:.1f}%)\n")
    out = {"examples": len(d["arg"]), "groups": G, "costs": cost, "sparse_gate_on_unseen_task_answers": float(r[0].mean()), "rules": {}}
    for rule in GRID:
        S, s, trace = search(d, rule, cost)
        if s is None: print(f"{rule}: never exits"); out["rules"][rule] = None; continue
        ok, layer, ms = run(d["arg"], scores(d, S, rule), S, s, rule, cost)
        e = {"heads": S, "setting": s, "search": trace, "tuning": summary(ok, layer, ms, L, full) | {"wrong_groups": len(np.unique(d["group"][~ok])),
             "agree_by_fold": {k: float(ok[d["fold"] == f].mean()) for f, k in enumerate(PARTS)}}}
        if rule == "learned":
            lin = fit(d, S, np.ones(len(d["arg"]), bool)).lin
            e |= {"weights": lin.weight.detach()[0].tolist(), "bias": lin.bias.item()}
        out["rules"][rule] = e; t = e["tuning"]
        print(f"{rule:9s} heads {S}, setting {s:.4f}: {100 * t['agree']:.2f}% agree ({t['wrong_groups']} of {G} groups wrong), depth {100 * t['depth']:.1f}%, predicted {t['predicted_x']:.2f}x; "
              + ", ".join(f"{k} {100 * v:.1f}" for k, v in t["agree_by_fold"].items()))
    RULES.write_text(json.dumps(out, indent=1))


def score_new():
    """The saved rules, reading the shipped heads, on the new-task split g.SPLIT."""
    out = json.loads(RULES.read_text()); cost = out["costs"]; arg, top = g.load(g.SPLIT); L = arg.shape[1]
    z, pre = (np.load(g.OUT / "exit_heads_preds.npz"), ("heldout_trained_", "heldout_")) if g.SPLIT == "heldout" else (np.load(g.OUT / f"exit_heads_{g.SPLIT}.npz"), ("", ""))
    d = {"arg": arg, "top": top, "ent": g.entropy(z[pre[0] + "probs"], z[pre[1] + "K"], top)}
    src, gold = g.new_labels(); src = src.astype(str); grp = np.array([str(r["_meta"]["group_id"]) for r in g.new_rows()])
    gate = lambda e: 1 / (1 + np.exp(-(g.features(*(d[k][:, [l - 1 for l in e["heads"]] + [L - 1]] for k in ("arg", "top"))) @ np.array(e["weights"]) + e["bias"])))
    sp = json.loads((g.OUT / "sparse_gate.json").read_text()); agrees = {"sparse gate": run(arg, gate(sp), sp["heads"], sp["setting"], "learned", cost)[0].astype(float)}
    if SAME: u = json.loads((g.OUT / "unseen_gate.json").read_text())["rules"]["learned"]; agrees["unseen-task gate"] = run(arg, gate(u), u["heads"], u["setting"], "learned", cost)[0].astype(float)
    for rule, e in out["rules"].items():
        if not e: continue
        cols = [l - 1 for l in e["heads"]] + [L - 1]
        sc = d["top"][:, cols] if rule == "threshold" else d["ent"][:, cols] if rule == "entropy" else gate(e)
        ok, layer, ms = run(d["arg"], sc, e["heads"], e["setting"], rule, cost); agrees[rule] = ok.astype(float)
        by = {t: float(ok[src == t].mean()) for t in sorted(set(src))}
        e["new"] = summary(ok, layer, ms, L, cost["full_pass_ms"]) | {"agree_interval": ec.interval(ok.astype(float), src, grp)[1:], "agree_by_task": by,
            "accuracy": float((d["arg"][np.arange(len(ok)), layer - 1] == gold).mean()), "full_accuracy": float((d["arg"][:, -1] == gold).mean())}
        n = e["new"]; w = min(by, key=by.get)
        print(f"{rule:9s} heads {e['heads']}, setting {e['setting']:.4f}: {100 * n['agree']:.1f}% agree ({n['disagree']} of {len(ok)} differ; 95% interval {100 * n['agree_interval'][0]:.1f} to "
              f"{100 * n['agree_interval'][1]:.1f}), depth {100 * n['depth']:.1f}%, predicted {n['predicted_x']:.2f}x, accuracy {100 * n['accuracy']:.1f}% (full {100 * n['full_accuracy']:.1f}%), worst task {w} {100 * by[w]:.1f}%")
    ec.LEVEL = 0.98                                                                  # differences between rules, as in dev_intervals.py; points
    out["learned_minus"] = {}
    for other in [k for k in agrees if k != "learned"]:
        v = 100 * (agrees["learned"] - agrees[other]); est, *groups = ec.interval(v, src, grp); _, *tasks = ec.interval(v, np.zeros(len(v)), src)
        out["learned_minus"][other] = {"points": est, "interval": groups, "interval_whole_tasks": tasks}
        print(f"the gate minus {other}: {est:+.1f} points, 98% interval {groups[0]:+.1f} to {groups[1]:+.1f}; whole tasks resampled {tasks[0]:+.1f} to {tasks[1]:+.1f}")
    RULES.with_name(f"{RULES.stem}{g.TAG}.json").write_text(json.dumps(out, indent=1))


def self_check():
    src = np.array(["agnews", "agnews_yn", "yelp", "mnli", "banking77", "trec", "rule_a", "rule_b", "rule_c"] * 2); grp = np.array([f"{s}{i}" for i, s in enumerate(src)])
    grp[[6, 7]] = "shared"
    f = folds(src, grp); of = dict(zip(src, f))
    assert of["agnews"] == of["agnews_yn"] == 0 and of["yelp"] == 1 and of["rule_a"] == of["rule_b"] and all(len(set(f[grp == q])) == 1 for q in grp)
    many = np.repeat(["x", "y"], 50); pair = np.array([f"{t}{i // 2}" for i, t in enumerate(many)]); f = same_task_folds(many, pair)
    assert all(len(set(f[pair == q])) == 1 for q in pair) and all(8 <= ((f == k) & (many == t)).sum() <= 12 for k in range(5) for t in "xy")
    arg = np.array([[0, 1, 1], [1, 1, 0], [1, 1, 1]]); top = np.array([[.5, .9, 1], [.99, .99, 1], [.9, .95, 1]])
    cost = {"layer_ms": 1.0, "head_and_read_ms": 0.5}
    ok, layer, ms = run(arg, top[:, [1, 2]], [2], 0.95, "threshold", cost)
    assert ok.tolist() == [True, False, True] and layer.tolist() == [3, 2, 2] and ms.tolist() == [4.0, 2.5, 2.5]
    d = {"arg": arg, "top": top, "group": np.array(["a", "b", "c"]), "fold": np.array([0, 1, 2])}
    assert tune(d, [2], "threshold", cost) is None                                   # 3 groups can never certify 1%
    n = 400; arg = np.ones((n, 3), int); top = np.full((n, 3), 0.9); arg[:10, 1] = 0; top[:10, 1] = np.linspace(0.6002, 0.6902, 10)
    d = {"arg": arg, "top": top, "group": np.arange(n).astype(str)}                  # 10 wrong at 0.60 to 0.69; 3 of 400 groups are allowed
    assert tune(d, [2], "threshold", cost)[1] == 0.6605 and (search(d, "threshold", cost)[0]) == [1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--heads", action="store_true"); ap.add_argument("--new", action="store_true"); ap.add_argument("--same-tasks", action="store_true"); a = ap.parse_args()
    self_check()
    if a.same_tasks: SAME, PREDS, RULES, PARTS = True, g.OUT / "same_task_preds.npz", g.OUT / "same_task_gate.json", [f"part {f + 1}" for f in range(len(KINDS))]
    if a.heads: train_folds()
    elif a.new: score_new()
    else:
        z = np.load(PREDS); d = {k: z[k] for k in z.files}
        d["ent"] = g.entropy(d["probs"], d["K"], d["top"])
        tuning(d, json.loads((g.OUT / "sparse_gate.json").read_text())["costs"])
