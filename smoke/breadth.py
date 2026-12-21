"""The frozen rules on tasks from other sources: Kev's breadth-v1 panel, in parts (issue #53, where the plan was posted
before any result).

Nothing is fit here. freeze.py score applies freeze/<model>.json to the scored panel and writes the counts. This file applies
the same settings with the same functions, keeps each question's outcome, and so can count any part of the panel (a dataset,
an area, a question type, the requests that fit Kev's training context and those outside it) and resample it. Its counts on the whole panel must
equal the ones freeze.py wrote, or it stops.

The panel is 14 public datasets no Kev trained on; scripts/build_breadth_v1.py in Kev's repository builds it, and its files
stay out of git. Run from this directory:

    python breadth.py index /path/to/breadth-v1/development.jsonl      # once: one row per question, no text -> results/breadth_dev_index.json
    EXIT_MAX_STATE=8192 EXIT_MAX_BRANCH=8192 NAME=breadth_dev FILE=/path/to/breadth-v1/development.jsonl sbatch hpc/score.sbatch
    EXIT_OUT=results/a100/kev-4b python freeze.py score --familiar familiar --new breadth_dev --out breadth_dev_scores.json
    EXIT_OUT=results/a100/kev-4b python breadth.py parts               # -> results/a100/kev-4b/breadth_dev_parts.json
    EXIT_OUT=results/a100/kev-4b python breadth.py matched             # after the fact: the few-check rules at equal depth -> breadth_dev_matched.json
    EXIT_OUT=results/a100/kev-4b python breadth.py crossfit            # the second plan: a setting chosen on the other areas, scored on the one left out -> breadth_dev_crossfit.json
    python breadth.py report                                           # every table the plan promised, for the three sizes -> results/a100/breadth_dev.md

Timing. exit_timing_torch.py runs a request in Kev's training context: it would cut a longer task state and it stops on a
longer row. So the speeds are on the questions that fit that context unchanged:
    python breadth.py fits /path/to/breadth-v1/development.jsonl /path/to/development_fits.jsonl   # those questions, one per record
    NAME=breadth_fit FILE=/path/to/development_fits.jsonl sbatch hpc/score.sbatch                    # the default context; the same answers as breadth_dev's rows
    SPLIT_NAME=breadth_fit SPLIT_FILE=/path/to/development_fits.jsonl sbatch hpc/timing.sbatch split          # the gates and the threshold rules
    SPLIT_NAME=breadth_fit SPLIT_FILE=/path/to/development_fits.jsonl sbatch hpc/timing.sbatch split_entropy  # the entropy rules, in a run of their own
`report` adds the speeds when results/a100/<size>/cluster/exit_timing_a100_breadth_fit_*.json are there.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

NAME = "breadth_dev"
INDEX = Path(__file__).parent / "results" / f"{NAME}_index.json"
COLUMNS = ("id", "question", "dataset", "area", "type", "group", "fits", "state_tokens", "row_tokens")
TARGET, RESAMPLES, SEED = 0.99, 10_000, 0
# issue #53: the few-check gate with familiar tuning (the talk's main rule) and with left-out tuning, and entropy on the gate's layers
PRIMARY = ("sparse_gate/learned", "learned, unseen tasks", "entropy, gate's heads")
PICK = {"kev-0.8b": "sparse_gate/learned", "kev-4b": "sparse_gate/learned", "kev-9b": "learned, unseen tasks"}   # Q&A 36: left-out tuning where the warning fires


def index(path):
    """One row per question in scoring order (exit_heads.single_questions), without any text: its dataset, area, type and
    group, and whether it fits Kev's training context (384-token state, 1,024-token row) under the admission tokenizer."""
    sys.path.insert(0, str(Path(__file__).parent / "ext" / "kev"))
    from exit_heads import single_questions
    from kev.api import SystemOneRequest, to_record
    from kev.model import ContextOverflow, encode, load_tokenizer
    from kev.suite import ADMISSION_TOKENIZER
    tok, rows = load_tokenizer(*ADMISSION_TOKENIZER), []
    for r in single_questions(path):
        rec, _ = to_record(SystemOneRequest.model_validate(r))
        enc = encode(tok, rec, max_state=8192, max_branch=8192, strict=True)        # the panel's own context: every question fits it
        try: encode(tok, rec, strict=True); fits = True
        except ContextOverflow: fits = False
        (k, q), m = *r["questions"].items(), r["_meta"]
        rows.append((m["id"], k, m["source"], m["area"], q["type"], m["group_id"], fits, enc["state_tokens"], len(enc["ids"])))
    INDEX.write_text(json.dumps({"file": Path(path).name, "tokenizer": list(ADMISSION_TOKENIZER), "questions": len(rows),
                                 **{c: [r[i] for r in rows] for i, c in enumerate(COLUMNS)}}))
    print(f"{INDEX}: {len(rows)} questions, {sum(r[6] for r in rows)} fit the training context")


def outcomes(freeze, z):
    """-> {rule: (same answer [Q], share of layers run [Q], right [Q], heads run [Q] or None)}. The lines of freeze.scores and
    freeze.few, keeping one value per question where they keep a mean."""
    import freeze as F, gate_rules as g
    arg, top, gold, K, probs = (z[k] for k in ("arg", "top", "gold", "K", "probs"))
    L, q = arg.shape[1], np.arange(len(arg))
    gate = 1 / (1 + np.exp(-(g.features(arg, top) @ np.array(freeze["gate"]["weights"], np.float32) + freeze["gate"]["bias"])))
    ent = g.entropy(probs, K, top); fires = g.rules(arg, top, None, ent)
    out = {}
    for e in freeze["settings"]:
        s = e["setting"]
        fire = np.zeros(arg.shape, bool) if s is None else gate >= s if e["family"] == "learned" else fires[(e["family"], F.key(s))]
        ex, ok = g.exits(arg, fire)
        out[f"{e['name']}/{e['family']}"] = (ok, (ex + 1) / L, arg[q, ex] == gold, None)
    out["full model"] = (np.ones(len(arg), bool), np.ones(len(arg)), arg[:, -1] == gold, None)
    for name, rule in ({"sparse_gate/learned": freeze["sparse_gate"]} | freeze["simple_rules"] | freeze["unseen_rules"]).items():
        s, cols = rule["setting"], np.array([l - 1 for l in sorted(rule["heads"])] + [L - 1])
        if "weights" in rule: fire = 1 / (1 + np.exp(-(g.features(arg[:, cols], top[:, cols]) @ np.array(rule["weights"], np.float32) + rule["bias"]))) >= s
        else: fire = {"threshold": top[:, cols] >= s, "entropy": ent[:, cols] <= s}[rule["family"]]
        ex, ok = g.exits(arg[:, cols], fire)
        out[name] = (ok, (cols[ex] + 1) / L, arg[q, cols[ex]] == gold, ex + 1)
    return out


def allowed(n):
    """The most answers of n that may change at the target (99%: 7 of 764, 30 of 3,075)."""
    return math.floor(n * (1 - TARGET) + 1e-9)


def count(o, mask):
    """One rule on one part of the split."""
    ok, depth, right, heads = o
    n = int(mask.sum())
    return {"questions": n, "disagree": int((~ok[mask]).sum()), "allowed": allowed(n), "agree": float(ok[mask].mean()),
            "depth": float(depth[mask].mean()), "accuracy": float(right[mask].mean())} | ({} if heads is None else {"heads_run": float(heads[mask].mean())})


def interval(ok, unit, dataset, mask, rng):
    """95% interval for agreement on a part: units (records, or question groups) are resampled within each dataset, and a
    unit brings all its questions."""
    same, n = np.zeros(RESAMPLES), np.zeros(RESAMPLES)
    for d in np.unique(dataset[mask]):
        m = mask & (dataset == d)
        _, inv = np.unique(unit[m], return_inverse=True)
        per_ok, per_n = np.bincount(inv, ok[m].astype(float)), np.bincount(inv).astype(float)
        draw = rng.integers(0, len(per_n), (RESAMPLES, len(per_n)))
        same += per_ok[draw].sum(1); n += per_n[draw].sum(1)
    return [float(x) for x in np.percentile(same / n, (2.5, 97.5))]


def parts(out_dir):
    import freeze as F
    model = out_dir.name
    freeze = json.loads((Path(__file__).parent / "freeze" / f"{model}.json").read_text())
    z, ix = np.load(out_dir / f"exit_heads_{NAME}.npz"), json.loads(INDEX.read_text())
    col = {c: np.array(ix[c]) for c in COLUMNS}
    Q, L = z["arg"].shape
    assert Q == ix["questions"] and all(str(s).startswith(d) for s, d in zip(z["src"], ix["dataset"])), "the scored file and the index are not the same questions in the same order"   # a question's src names its dataset, or a part of it (musr_murder_mystery)
    need = [max(ix["state_tokens"]), max(ix["row_tokens"])]                  # the longest state and the longest row in the panel
    if "context" in z.files:
        used = z["context"].tolist()
        assert used[0] >= need[0] and used[1] >= need[1], f"scored with a state and row limit of {used}, but the panel needs {need}: score it again with EXIT_MAX_STATE and EXIT_MAX_BRANCH set"
    else: print(f"warning: exit_heads_{NAME}.npz was scored before the context was saved, so it cannot be checked that no state was cut")
    res = outcomes(freeze, z)
    official = json.loads((out_dir / f"{NAME}_scores.json").read_text())["new"]
    assert set(official) == set(res), "not the rules freeze.py scored"
    for name, o in res.items():                                              # the whole split must be what freeze.py score wrote
        mine = count(o, np.ones(Q, bool))
        for k in ("disagree", "depth", "agree", "accuracy"): assert abs(mine[k] - official[name][k]) < 1e-9, (name, k, mine[k], official[name][k])
    everything, fits = np.ones(Q, bool), col["fits"].astype(bool)
    rng, rules = np.random.default_rng(SEED), {}
    for name, o in res.items():
        r = {"all": count(o, everything), "fits_training_context": count(o, fits), "outside_training_context": count(o, ~fits)}
        for key, mask in (("all", everything), ("fits_training_context", fits), ("outside_training_context", ~fits)):
            r[key]["interval_records"] = interval(o[0], col["id"], col["dataset"], mask, rng)
            r[key]["interval_groups"] = interval(o[0], col["group"], col["dataset"], mask, rng)
        for by in ("dataset", "area", "type"):
            r[by] = {v: count(o, col[by] == v) for v in sorted(set(ix[by]))}
        r["mean_over_datasets"] = float(np.mean([p["agree"] for p in r["dataset"].values()]))
        r["datasets_within_target"] = int(sum(p["disagree"] <= p["allowed"] for p in r["dataset"].values()))
        rules[name] = r
    first = {}                                                               # the head at each few-check rule's first check, against the full model
    for name, rule in ({"sparse_gate/learned": freeze["sparse_gate"]} | freeze["simple_rules"] | freeze["unseen_rules"]).items():
        l = min(rule["heads"]); off = z["arg"][:, l - 1] != z["arg"][:, -1]; leave = res[name][3] == 1
        first[name] = {"layer": l, "head_disagrees": float(off.mean()), "head_disagrees_fits": float(off[fits].mean()), "head_disagrees_outside": float(off[~fits].mean()),
                       "leave_here": float(leave.mean()), "changed_here": int((leave & ~res[name][0]).sum())}
    out = {"model": freeze["model"], "split": NAME, "questions": Q, "fit_training_context": int(fits.sum()), "target": TARGET,
           "primary": list(PRIMARY), "pick": PICK[model], "resamples": RESAMPLES, "seed": SEED, "rules": rules, "first_check": first}
    (out_dir / f"{NAME}_parts.json").write_text(json.dumps(out, indent=1))
    show = lambda p: f"{p['disagree']:4d} of {p['questions']:4d} (allowed {p['allowed']:2d}) {100 * p['agree']:6.2f}%  depth {100 * p['depth']:5.1f}%  right {100 * p['accuracy']:5.1f}%"
    print(f"{model}: {Q} questions, {int(fits.sum())} fit the training context; full model right on {100 * rules['full model']['all']['accuracy']:.1f}%")
    for name in dict.fromkeys((*PRIMARY, "threshold, gate's heads", "gate_no_familiar_disagreement/learned", "default/learned", "gate_strict_0.995/learned")):
        r = rules[name]
        print(f"  {name}{' (the pick)' if name == PICK[model] else ''}")
        print(f"    all     {show(r['all'])}  95% {100 * r['all']['interval_records'][0]:.1f} to {100 * r['all']['interval_records'][1]:.1f}")
        print(f"    fits    {show(r['fits_training_context'])}")
        print(f"    outside {show(r['outside_training_context'])}")
        print(f"    mean over the 14 datasets {100 * r['mean_over_datasets']:.2f}%, {r['datasets_within_target']} of {len(r['dataset'])} datasets within the target")
    print(f"{out_dir / f'{NAME}_parts.json'}: {len(rules)} rules")


MATCHED = {"gate, familiar tuning": ("sparse_gate", None, "sparse_gate/learned"), "gate, left-out tuning": ("unseen_rules", "learned, unseen tasks", "learned, unseen tasks"),
           "entropy, gate's layers": ("simple_rules", "entropy, gate's heads", "entropy, gate's heads"),
           "threshold, gate's layers": ("simple_rules", "threshold, gate's heads", "threshold, gate's heads")}


def matched(out_dir):
    """Not in the plan of issue #53, and after its results were read: each few-check rule along its whole range of settings on
    the panel, with its layers and weights frozen. It asks whether a rule that held did so by a better score or by a stricter
    setting. Every setting but the frozen one is picked on the panel itself, so these are readings in hindsight, not tests."""
    import gate_rules as g
    model = out_dir.name
    F = json.loads((Path(__file__).parent / "freeze" / f"{model}.json").read_text())
    z = np.load(out_dir / f"exit_heads_{NAME}.npz"); arg, top = z["arg"], z["top"]
    ent = g.entropy(z["probs"], z["K"], top); L, Q = arg.shape[1], len(arg)
    parts_file = json.loads((out_dir / f"{NAME}_parts.json").read_text())["rules"]
    curves, out = {}, {"model": model, "split": NAME, "questions": Q, "allowed": allowed(Q), "note": matched.__doc__.split(":")[0].strip(), "rules": {}}
    for name, (group, key, scored) in MATCHED.items():
        rule = F[group] if key is None else F[group][key]
        cols = np.array([l - 1 for l in sorted(rule["heads"])] + [L - 1])
        if "weights" in rule: score, s0 = 1 / (1 + np.exp(-(g.features(arg[:, cols], top[:, cols]) @ np.array(rule["weights"], np.float32) + rule["bias"]))), rule["setting"]
        elif rule["family"] == "threshold": score, s0 = top[:, cols], rule["setting"]
        else: score, s0 = -ent[:, cols], -rule["setting"]                 # the entropy rule fires at or below its setting

        def at(s):
            ex, ok = g.exits(arg[:, cols], score >= s)
            return {"depth": float(((cols[ex] + 1) / L).mean()), "disagree": int((~ok).sum())}
        frozen = at(s0); p = parts_file[scored]["all"]
        assert frozen["disagree"] == p["disagree"] and abs(frozen["depth"] - p["depth"]) < 1e-9, f"{name}: the frozen point is not the one in {NAME}_parts.json"
        grid = np.unique(np.concatenate([np.quantile(score[:, :-1], np.linspace(0, 1, 2001)), [s0]]))
        curves[name] = pts = [at(s) for s in grid]
        within = [q for q in pts if q["disagree"] <= allowed(Q)]
        out["rules"][name] = {"heads": sorted(rule["heads"]), "frozen": frozen, "least_depth_within_target": min(within, key=lambda q: q["depth"]) if within else None}
    near = lambda name, depth: min(curves[name], key=lambda q: abs(q["depth"] - depth))
    for anchor in ("gate, familiar tuning", "entropy, gate's layers"):
        d = out["rules"][anchor]["frozen"]["depth"]
        out[f"at the frozen depth of: {anchor}"] = {name: (out["rules"][name]["frozen"] if name == anchor else near(name, d)) for name in MATCHED}
    out["at_depth"] = {f"{d:.2f}": {name: near(name, d)["disagree"] for name in MATCHED} for d in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)}
    (out_dir / f"{NAME}_matched.json").write_text(json.dumps(out, indent=1))
    print(f"{model}: {Q} questions, 99% allows {allowed(Q)}; settings other than the frozen ones are picked on the panel, in hindsight")
    for name, r in out["rules"].items():
        b = r["least_depth_within_target"]
        print(f"  {name:25s} frozen: {100 * r['frozen']['depth']:5.1f}% of the layers, {r['frozen']['disagree']:3d} changed | least depth within {allowed(Q)}: " + (f"{100 * b['depth']:5.1f}% ({b['disagree']})" if b else "none"))
    for anchor in ("gate, familiar tuning", "entropy, gate's layers"):
        row = out[f"at the frozen depth of: {anchor}"]
        print(f"  at the depth of {anchor} ({100 * row[anchor]['depth']:.1f}%): " + ", ".join(f"{name} {q['disagree']}" for name, q in row.items()))
    print(f"{out_dir / f'{NAME}_matched.json'}")


PLAN2 = "issue 53, comment 7766226037 (2026-12-16 09:44 UTC), posted before this ran"
# a design's name: what is left out in turn, and the share of the 1% allowance that the tuning questions may use
CROSSFIT = {"areas, 1% on the tuning areas": ("area", 1.0), "areas, 0.5% on the tuning areas": ("area", 0.5), "datasets, 1% on the tuning datasets": ("dataset", 1.0)}
PRIMARY2 = ("areas, 1% on the tuning areas", ("gate, familiar tuning", "entropy, gate's layers"))


def choose(dis, limit):
    """The index of the loosest setting on an ascending grid from which every stricter setting is within the limit too;
    the strictest setting if none is."""
    good = np.flip(np.logical_and.accumulate(np.flip(np.asarray(dis) <= limit)))
    return (int(np.argmax(good)), True) if good.any() else (len(dis) - 1, False)


def crossfit(out_dir):
    """The second plan of issue #53, posted after the first results and before this ran: each few-check rule's setting is
    chosen on the panel's other areas and applied to the area left out, with its layers and weights frozen. So every
    question is scored once, with a setting that never saw its area. Nothing is fit and no forward pass is run."""
    import gate_rules as g
    model = out_dir.name
    F = json.loads((Path(__file__).parent / "freeze" / f"{model}.json").read_text())
    z, ix = np.load(out_dir / f"exit_heads_{NAME}.npz"), json.loads(INDEX.read_text())
    col = {c: np.array(ix[c]) for c in COLUMNS}
    arg, top = z["arg"], z["top"]; ent = g.entropy(z["probs"], z["K"], top); L, Q = arg.shape[1], len(arg)
    assert Q == ix["questions"] and all(str(a).startswith(d) for a, d in zip(z["src"], ix["dataset"]))
    parts_file = json.loads((out_dir / f"{NAME}_parts.json").read_text())["rules"]
    hindsight = json.loads((out_dir / f"{NAME}_matched.json").read_text())["rules"]
    rng, everything = np.random.default_rng(SEED), np.ones(Q, bool)
    out = {"model": model, "split": NAME, "questions": Q, "allowed": allowed(Q), "plan": PLAN2, "target": TARGET, "grid": "2,001 linearly interpolated quantiles of the rule's scores on the tuning questions, pooled over its checks without the last layer, and the frozen setting",
           "choice": choose.__doc__.split(";")[0].replace("The index of the", "the").strip(), "resamples": RESAMPLES, "seed": SEED, "primary": {"design": PRIMARY2[0], "rules": list(PRIMARY2[1])}, "rules": {}}
    for name, (group, key, scored) in MATCHED.items():
        rule = F[group] if key is None else F[group][key]
        cols = np.array([l - 1 for l in sorted(rule["heads"])] + [L - 1])
        if "weights" in rule: score, s0, sign = 1 / (1 + np.exp(-(g.features(arg[:, cols], top[:, cols]) @ np.array(rule["weights"], np.float32) + rule["bias"]))), rule["setting"], 1
        elif rule["family"] == "threshold": score, s0, sign = top[:, cols], rule["setting"], 1
        else: score, s0, sign = -ent[:, cols], -rule["setting"], -1          # the entropy rule fires at or below its setting

        def run(s, mask):
            ex, ok = g.exits(arg[mask][:, cols], score[mask] >= s)
            return ok, (cols[ex] + 1) / L
        ok0, depth0 = run(s0, everything); p = parts_file[scored]["all"]
        assert int((~ok0).sum()) == p["disagree"] and abs(float(depth0.mean()) - p["depth"]) < 1e-9, f"{name}: the frozen point is not the one in {NAME}_parts.json"
        r = {"heads": sorted(rule["heads"]), "frozen": {"setting": rule["setting"], "disagree": p["disagree"], "depth": p["depth"]}, "hindsight": hindsight[name]["least_depth_within_target"]}
        for design, (by, share) in CROSSFIT.items():
            ok_all, depth_all, seen, folds = np.zeros(Q, bool), np.zeros(Q), np.zeros(Q, int), {}
            for v in sorted(set(ix[by])):
                test = col[by] == v; tune = ~test; n = int(tune.sum()); limit = math.floor(n * (1 - TARGET) * share + 1e-9)
                grid = np.unique(np.concatenate([np.quantile(score[tune][:, :-1], np.linspace(0, 1, 2001)), [s0]]))
                dis = [int((~run(s, tune)[0]).sum()) for s in grid]
                i, found = choose(dis, limit); s = grid[i]              # kept as the grid's float64, so that it is applied exactly as it was chosen
                ok, depth = run(s, test); ok_all[test], depth_all[test] = ok, depth; seen[test] += 1
                okf, depthf = ok0[test], depth0[test]                        # the frozen setting on the same questions, for the fold's row
                folds[v] = {"setting": float(sign * s), "a_setting_within_the_limit": found, "tuning_questions": n, "tuning_limit": limit, "tuning_disagree": dis[i], "tuning_depth": float(run(s, tune)[1].mean()),
                            "questions": int(test.sum()), "disagree": int((~ok).sum()), "allowed": allowed(int(test.sum())), "depth": float(depth.mean()),
                            "frozen_disagree": int((~okf).sum()), "frozen_depth": float(depthf.mean())}
            assert (seen == 1).all(), "a question is not scored exactly once"
            assert sum(f["frozen_disagree"] for f in folds.values()) == p["disagree"]
            per = {d: (int((~ok_all[col["dataset"] == d]).sum()), int((col["dataset"] == d).sum())) for d in sorted(set(ix["dataset"]))}
            r[design] = {"pooled": {"questions": Q, "disagree": int((~ok_all).sum()), "allowed": allowed(Q), "agree": float(ok_all.mean()), "depth": float(depth_all.mean()),
                                    "interval_records": interval(ok_all, col["id"], col["dataset"], everything, rng),
                                    "mean_over_datasets": float(np.mean([1 - d / n for d, n in per.values()])), "datasets_within_target": int(sum(d <= allowed(n) for d, n in per.values()))},
                         "dataset": {d: {"questions": n, "disagree": k, "allowed": allowed(n)} for d, (k, n) in per.items()}, "folds": folds}
        out["rules"][name] = r
    (out_dir / f"{NAME}_crossfit.json").write_text(json.dumps(out, indent=1))
    print(f"{model}: {Q} questions, 99% allows {allowed(Q)}; each setting is chosen on the other areas (or datasets) and scored on the one left out")
    for name, r in out["rules"].items():
        print(f"  {name}: frozen {r['frozen']['disagree']} ({100 * r['frozen']['depth']:.1f}% of the layers)")
        for design in CROSSFIT:
            q = r[design]["pooled"]
            print(f"    {design:38s} {q['disagree']:4d} changed, {100 * q['agree']:6.2f}% (95% {100 * q['interval_records'][0]:.1f} to {100 * q['interval_records'][1]:.1f}), {100 * q['depth']:5.1f}% of the layers | folds: "
                  + ", ".join(f"{v} {f['disagree']}/{f['allowed']}" for v, f in r[design]["folds"].items()))
    print(f"{out_dir / f'{NAME}_crossfit.json'}")


def fits(path, out):
    """The questions that fit Kev's training context, one per record and in the index's order, for timing. The file holds
    the panel's text, so it stays out of git."""
    ix, n, kept = json.loads(INDEX.read_text()), 0, 0
    with open(out, "w", encoding="utf-8") as f:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            for k, q in row["questions"].items():
                assert ix["id"][n] == row["_meta"]["id"] and ix["question"][n] == k, "not the indexed file"
                if ix["fits"][n]: f.write(json.dumps({**row, "questions": {k: q}}, ensure_ascii=False) + "\n"); kept += 1
                n += 1
    assert n == ix["questions"] and kept == sum(ix["fits"])
    print(f"{out}: {kept} of {n} questions")


# a timed row's name in exit_timing_torch.py's output, the frozen rule it times, and whether it is in the entropy rules' run
TIMED = (("sparse gate", "sparse_gate/learned", 0), ("unseen-task gate", "learned, unseen tasks", 0), ("few-check entropy on gate's heads", "entropy, gate's heads", 1),
         ("few-check threshold on gate's heads", "threshold, gate's heads", 0), ("few-check threshold on own heads", "threshold, own heads", 0),
         ("few-check entropy on own heads", "entropy, own heads", 1), ("few-check threshold tuned on unseen tasks", "threshold, unseen tasks", 0),
         ("few-check entropy tuned on unseen tasks", "entropy, unseen tasks", 1), ("threshold@attn", "threshold, attention layers", 0),
         ("learned", "default/learned", 0), ("threshold", "default/threshold", 0), ("fixed", "default/fixed", 0))


class Runs(list):
    """The full pass's time in each run file, with the number of questions and on how many the timed full pass gives another answer than the offline one."""
    n = off = None


def timed(folder, split, entropy, mode="blocking", stem=None, counts=False):
    """{row name: per-run speedups over the same run's full pass, depth, reads} from one size's timing files. With counts,
    also the answers the timed loop changes in each run, counted in the run's .npz: the JSON rounds agreement to three
    decimals, which does not give the count back above 1,000 questions; and the share of layers unrounded, from the
    same file's exit layers."""
    import glob
    files = sorted(glob.glob(str(folder / "cluster" / f"exit_timing_a100_{stem or split + ('_entropy' if entropy else '')}_r[0-9].json")))
    out, full = {}, Runs()
    for f in files:
        s = json.loads(Path(f).read_text())["splits"][split]; base = s["full | blocking | graphs"]["mean_ms"]; full.append(base)
        full.n, full.off = s["n"], round(s["n"] * (1 - s["full_answer_matches_offline"]))
        if counts:
            import numpy as np
            z = np.load(Path(f).with_suffix(".npz")); ref = z[f"{split}/full/blocking/graphs/answer"]
            layers = z[f"{split}/full/blocking/graphs/exit"]; assert len(ref) == s["n"] and (layers == layers.max()).all()
        for key, r in s.items():
            if not isinstance(r, dict) or not key.endswith(f"| {mode} | graphs") or key.startswith("full"): continue
            o = out.setdefault(key.split(" (")[0].split(" |")[0], {"x": [], "depth": r["depth"], "reads": r["syncs"], "changed": [], "exact": [], "n": s["n"], "row": key})
            o["x"].append(base / r["mean_ms"])
            if counts:
                c = int((z[f"{split}/{key.replace(' | ', '/')}/answer"] != ref).sum()); assert round(1 - c / s["n"], 3) == r["agree_vs_full"], (f, key, c)
                d = float(z[f"{split}/{key.replace(' | ', '/')}/exit"].mean()) / int(layers.max()); assert round(d, 3) == r["depth"], (f, key, d)
                o["changed"].append(c); o["exact"].append(d)
    return out, full


def speed_tables(res, P):
    """The speed section of the report, or nothing if no size has timing files."""
    mean = lambda v: sum(v) / len(v)
    pc = lambda v, d=1: f"{100 * v:.{d}f}"
    got = {m: (timed(res / m, "breadth_fit", 0, counts=True), timed(res / m, "breadth_fit", 1, counts=True), timed(res / m, "test_new", 0), timed(res / m, "heldout", 1, stem="entropy")) for m in SIZES}
    if not any(g[0][1] or g[1][1] for g in got.values()): return []
    rules = [k for k in next(iter(P.values()))["rules"] if k != "full model"]; keys = [k for _, k, _ in TIMED]
    out = ["## Speed, on the questions that fit the training context", "",
           "The timing code runs each request in Kev's training context: it would cut a task state over 384 tokens to its first 384, which is another request than the one scored, and it stops on a row over 1,024 tokens. "
           "So these are the questions that fit that context unchanged (`breadth.py fits`), with the frozen settings. Third machine (the course cluster's A100), one request at a time, CUDA graphs, blocking checks. "
           "A speedup is over the full pass of the same run file; the Speedup column is the mean over the run files, and the next column gives each run. "
           "The changed answers are the timed loop's, counted in each run's `.npz` against that run's full pass; the offline count on the same questions is beside it and is the one to quote. "
           "The last column is the same rule on the transfer suite's new-task requests on the same machine: the test requests for the gates and the threshold rules, "
           "and the development requests for the entropy rules, which this machine timed only there.", "",
           "The plan said: a speed only if it is timed, \"and then for every rule from the same run\". Two limits on that. "
           "The entropy rules are timed in a run of their own, as on the transfer suite, because their check computes an entropy where the others return the top probability; "
           "so \"the same run\" holds within each of the two groups and not across them, and each group is compared with its own full pass. "
           f"And these runs time {len(keys)} of the {len(rules)} frozen settings above, the ones in the timing job for another split (`hpc/timing.sbatch split` and `split_entropy`). The other {len(rules) - len(keys)} are not timed on these requests: "
           + ", ".join(f"`{k}`" for k in rules if k not in keys) + ".", ""]
    rows = [(r, P[m]["rules"][key]["fits_training_context"]) for m in SIZES for name, key, own in TIMED if (r := got[m][own][0].get(name))]
    gaps = [abs(mean(r["exact"]) - f["depth"]) for r, f in rows]; reads = [abs(r["reads"] - f["heads_run"]) for r, f in rows if "heads_run" in f]
    assert max(gaps) < 0.005 and max(reads) < 0.05, "a timed row is not its offline rule"
    up = lambda v: math.ceil(v * 100 - 1e-9) / 100
    out += [f"Each timed row is checked against its offline rule on these questions. Over the {len(gaps)} rows the timed share of layers is within {up(100 * max(gaps)):.2f} points of the offline one. "
            f"Over the {len(reads)} rows whose offline rule has a count of checks (the few-check rules), the checks per request are within {up(max(reads)):.2f}. "
            "These are means: the timed loop and the offline scoring are separate passes, and on a single question a timed rule can leave at another layer than its offline rule.", ""]
    for m, size in SIZES.items():
        (gate, gfull), (ent, efull), (test, _), (dev, _) = got[m]
        if not (gfull or efull): continue
        any_ = gfull or efull; assert not (gfull and efull) or (gfull.n, gfull.off) == (efull.n, efull.off)
        out += [f"### {size}", "", f"{any_.n:,} questions. Full pass: " + "; ".join(f"{mean(v):.2f} ms in the {name} ({len(v)} run{'s' if len(v) > 1 else ''})" for name, v in (("gates' runs", gfull), ("entropy rules' runs", efull)) if v)
                + f". On {any_.off} of the questions the timed full pass gives another answer than the offline one, and a timed rule can leave at another layer than its offline rule. "
                + f"So the two counts of changed answers differ, here by at most {max(abs(c - P[m]['rules'][key]['fits_training_context']['disagree']) for name, key, own in TIMED if (r := (ent if own else gate).get(name)) for c in r['changed'])}.", "",
                "| Rule | Speedup | Each run | Layers run % | Checks per request | Changed, timed | Changed, offline | On the transfer suite's requests: speedup (layers run %) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, key, own in TIMED:
            r = (ent if own else gate).get(name)
            if not r: continue
            t = (dev if own else test).get(name); off = P[m]["rules"][key]["fits_training_context"]["disagree"]
            tag = f" (planned {list(PLANNED).index(key) + 1})" if key in PLANNED else ""
            out.append(f"| `{key}`{tag} | {mean(r['x']):.2f}x | {', '.join(f'{v:.3f}' for v in r['x'])} | {pc(r['depth'])} | {r['reads']:.2f} | {', '.join(map(str, sorted(set(r['changed']))))} | {off} | "
                       + (f"{mean(t['x']):.2f}x ({pc(t['depth'])}), {'development' if own else 'test'}" if t else "") + " |")
        p = timed(res / m, "breadth_fit", 0, "pipelined", counts=True)[0].get("learned")
        if p: out.append(f"| `default/learned`, pipelined | {mean(p['x']):.2f}x | {', '.join(f'{v:.3f}' for v in p['x'])} | {pc(p['depth'])} | {p['reads']:.2f} | {', '.join(map(str, sorted(set(p['changed']))))} | {P[m]['rules']['default/learned']['fits_training_context']['disagree']} | |")
        for name, r in {**gate, **ent}.items():                      # timed rows with no offline row in this report
            if name in [n for n, _, _ in TIMED]: continue
            t = test.get(name)
            out.append(f"| timed row `{r['row'].split(' | ')[0]}` | {mean(r['x']):.2f}x | {', '.join(f'{v:.3f}' for v in r['x'])} | {pc(r['depth'])} | {r['reads']:.2f} | {', '.join(map(str, sorted(set(r['changed']))))} | | "
                       + (f"{mean(t['x']):.2f}x ({pc(t['depth'])}), test" if t else "") + " |")
        out.append("")
    return out


def crossfit_tables(res, P):
    """The second plan's section of the report, or nothing if a size has no crossfit file."""
    files = {m: res / m / f"{NAME}_crossfit.json" for m in SIZES}
    if not all(f.exists() for f in files.values()): return []
    C = {m: json.loads(f.read_text()) for m, f in files.items()}
    pc = lambda v, d=1: f"{100 * v:.{d}f}"
    c0 = C["kev-0.8b"]; names, designs, primary = list(c0["rules"]), list(CROSSFIT), c0["primary"]
    assert all(c["plan"] == PLAN2 and list(c["rules"]) == names for c in C.values())
    mark = lambda name, design: " (primary)" if design == primary["design"] and name in primary["rules"] else ""
    every = [f for c in C.values() for r in c["rules"].values() for d in designs for f in r[d]["folds"].values()]; nfolds, nofit = len(every), sum(not f["a_setting_within_the_limit"] for f in every)
    out = ["## Second plan: a setting chosen on other outside tasks", "",
           f"Plan: {PLAN2}. Each rule keeps its frozen layers and weights; only its setting moves. For each of the panel's five areas the setting is chosen on the other four and applied to that area, "
           f"so every question is scored once, with a setting that never saw its area. The choice: on a grid ({c0['grid']}), {c0['choice']}. "
           f"The primary measure is the changed answers pooled over the held-out areas, against {c0['allowed']}, for the design `{primary['design']}` and the rules " + " and ".join(f"`{n}`" for n in primary["rules"]) + ". "
           "The plan named two secondary designs: half the allowance on the tuning areas, and 14 folds by dataset, where a held-out dataset's area is in the tuning data. "
           "The intervals resample records within each dataset with the folds' settings held fixed. These settings are chosen on the panel's development partition and are not timed. "
           "The frozen settings, for reference, were chosen on the transfer suite: on its familiar examples, and for the gate with left-out tuning on its left-out tasks. "
           f"If no setting on a fold's grid were within the limit the code would take the strictest one, which the plan did not say; that happened in {nofit} of the {nfolds} folds. "
           "Not in the plan: the count of datasets within their own 1% (last column of the next table), the table of held-out parts over their own 1%, and the frozen setting's column in the fold tables.", "",
           "### Pooled over the held-out folds", "",
           f"| Size | Rule | Setting chosen on | Changed of {c0['questions']:,} ({c0['allowed']} allowed) | Agreement % | 95% interval | Layers run % | Mean over the datasets % | Datasets within their own 1% (not in the plan) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    scored = {name: v[2] for name, v in MATCHED.items()}
    for m, size in SIZES.items():
        for name in names:
            r = C[m]["rules"][name]; f = P[m]["rules"][scored[name]]; a = f["all"]
            out.append(f"| {size} | `{name}` | the transfer suite (the frozen setting) | {a['disagree']} | {pc(a['agree'], 2)} | {pc(a['interval_records'][0])} to {pc(a['interval_records'][1])} | {pc(a['depth'])} | {pc(f['mean_over_datasets'], 2)} | {f['datasets_within_target']} |")
            for design in designs:
                q = r[design]["pooled"]
                out.append(f"| {size} | `{name}` | {design}{mark(name, design)} | {q['disagree']} | {pc(q['agree'], 2)} | {pc(q['interval_records'][0])} to {pc(q['interval_records'][1])} | {pc(q['depth'])} | {pc(q['mean_over_datasets'], 2)} | {q['datasets_within_target']} |")
            h = r["hindsight"]
            out.append(f"| {size} | `{name}` | the whole panel, in hindsight (least layers within the allowance; not a test) | {h['disagree'] if h else ''} | | | {pc(h['depth']) if h else 'none'} | | |")
    out += ["", "### Held-out parts over their own 1%", "",
            "Not in the plan, whose measure is the pooled count. This table reads the fold tables below one part at a time: the held-out parts whose changed answers are over their own allowance "
            "(the floor of 1% of their questions), with the changed answers and the questions of each.", "",
            "| Setting chosen on | Rule | " + " | ".join(SIZES.values()) + " |", "| --- | --- |" + " --- |" * len(SIZES)]
    totals = []
    for design in designs:
        n_over = n_parts = 0
        for name in names:
            cells = []
            for m in SIZES:
                folds = C[m]["rules"][name][design]["folds"]; over = [f"`{v}` {f['disagree']} of {f['questions']}" for v, f in folds.items() if f["disagree"] > f["allowed"]]
                n_over += len(over); n_parts += len(folds); cells.append(f"{len(over)} of {len(folds)}" + (": " + ", ".join(over) if over else ""))
            out.append(f"| {design} | `{name}` | " + " | ".join(cells) + " |")
        totals.append(f"{n_over} of {n_parts} for `{design}`")
    out += ["", "Over the four rules and the three sizes: " + ", ".join(totals) + "."]
    cell = lambda f: f"{f['disagree']} of {f['allowed']} allowed, {pc(f['depth'])}% of the layers; setting {f['setting']:.4g}, tuning {f['tuning_disagree']} of {f['tuning_limit']}" + ("" if f["a_setting_within_the_limit"] else "; no setting within the limit")
    for design in designs:
        by = CROSSFIT[design][0]
        out += ["", f"### Each fold: {design}", "",
                "A cell: the changed answers on the held-out part against its own 1%, the share of layers run there, the chosen setting, and the changed answers on the tuning part against the limit used for the choice. "
                "The last column is the frozen setting on the same questions, for the gate with familiar tuning.", "",
                f"| Size | Held-out {by} | Questions | " + " | ".join(f"`{n}`" for n in names) + " | Frozen gate: changed (layers run %) |", "| --- | --- | --- |" + " --- |" * (len(names) + 1)]
        for m, size in SIZES.items():
            folds = C[m]["rules"][names[0]][design]["folds"]
            for v in folds:
                g0 = folds[v]
                out.append(f"| {size} | `{v}` | {g0['questions']} | " + " | ".join(cell(C[m]["rules"][n][design]["folds"][v]) for n in names) + f" | {g0['frozen_disagree']} ({pc(g0['frozen_depth'])}) |")
    return out + [""]


SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
PLANNED = {"sparse_gate/learned": "the few-check gate, familiar tuning", "learned, unseen tasks": "the few-check gate, left-out tuning", "entropy, gate's heads": "entropy on the gate's layers"}


def report():
    """Every table the plan of issue #53 promised, for the three sizes, in results/a100/breadth_dev.md. It reads each size's
    parts file (and the matched file, which is not in the plan) and computes nothing new."""
    res = Path(__file__).parent / "results" / "a100"
    P = {m: json.loads((res / m / f"{NAME}_parts.json").read_text()) for m in SIZES}
    M = {m: json.loads((res / m / f"{NAME}_matched.json").read_text()) for m in SIZES}
    ix = json.loads(INDEX.read_text())
    area = dict(zip(ix["dataset"], ix["area"]))
    pc = lambda v, d=1: f"{100 * v:.{d}f}"
    three = lambda f: " / ".join(str(f(k)) for k in PLANNED)                  # one cell: the three planned rules in the plan's order
    q0 = P["kev-0.8b"]["rules"]["full model"]
    n, nf, nl = (q0[k]["questions"] for k in ("all", "fits_training_context", "outside_training_context"))
    out = [f"# The frozen rules on tasks from other sources ({NAME}, issue #53)", "",
           f"`python breadth.py report` writes this file from `<size>/{NAME}_parts.json`, `<size>/{NAME}_matched.json` and `<size>/{NAME}_crossfit.json`, and from the timing runs in `<size>/cluster/`. The plan was posted on issue #53 before any result existed. "
           f"The panel has {n:,} questions in {len(set(ix['id'])):,} records from {len(area)} datasets; {nf:,} questions fit Kev's training context and {nl:,} do not. "
           f"A count is the questions on which a rule's answer differs from the full model's. 99% allows {allowed(n)} of {n:,}, {allowed(nf)} of {nf:,} and {allowed(nl)} of {nl:,}.", "",
           "The three rules the plan named, in its order: " + "; ".join(f"`{k}` ({v})" for k, v in PLANNED.items()) + ". Every other row is a frozen setting that the plan said would be reported and not chosen from.", ""]
    for m, size in SIZES.items():
        out += [f"## Every frozen setting, {size}", "",
                f"The name is the one in `freeze/{m}.json`. The interval is 95%, from resampling records within each dataset. Checks is the mean number of heads read on a request, where the score file has it.", "",
                f"| Rule | Changed of {n:,} | Agreement % | 95% interval | Changed of the {nf:,} that fit | Changed of the {nl:,} outside | Mean over the datasets % | Datasets within their own 1% | Layers run % | Checks | Accuracy % |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        rules = P[m]["rules"]
        for k in ["full model", *PLANNED, *(k for k in rules if k not in PLANNED and k != "full model")]:
            r = rules[k]; a = r["all"]
            tag = f" (planned {list(PLANNED).index(k) + 1}{', the pick' if k == P[m]['pick'] else ''})" if k in PLANNED else ""
            out.append(f"| `{k}`{tag} | {a['disagree']} | {pc(a['agree'], 2)} | {pc(a['interval_records'][0])} to {pc(a['interval_records'][1])} | {r['fits_training_context']['disagree']} | "
                       f"{r['outside_training_context']['disagree']} | {pc(r['mean_over_datasets'], 2)} | {r['datasets_within_target']} | {pc(a['depth'])} | {a['heads_run']:.2f} | {pc(a['accuracy'])} |"
                       if "heads_run" in a else
                       f"| `{k}`{tag} | {a['disagree']} | {pc(a['agree'], 2)} | {pc(a['interval_records'][0])} to {pc(a['interval_records'][1])} | {r['fits_training_context']['disagree']} | "
                       f"{r['outside_training_context']['disagree']} | {pc(r['mean_over_datasets'], 2)} | {r['datasets_within_target']} | {pc(a['depth'])} | | {pc(a['accuracy'])} |")
        out.append("")
    cell = "Each cell is the changed answers of " + " / ".join(PLANNED.values()) + "."
    for by, title, first in (("dataset", "By dataset", "Dataset | Area"), ("area", "By area", "Area"), ("type", "By question type", "Type")):
        keys = sorted(q0[by], key=lambda v: (area[v], v) if by == "dataset" else v)
        out += [f"## {title}", "", cell, "", f"| {first} | Questions | 99% allows | " + " | ".join(SIZES.values()) + " |", "| --- |" + (" --- |" if by == "dataset" else "") + " --- | --- |" + " --- |" * len(SIZES)]
        for v in keys:
            out.append(f"| `{v}` | " + (f"{area[v]} | " if by == "dataset" else "") + f"{q0[by][v]['questions']} | {q0[by][v]['allowed']} | "
                       + " | ".join(three(lambda k: P[m]["rules"][k][by][v]["disagree"]) for m in SIZES) + " |")
        out.append("")
    out += ["## The first check", "", "The head at a rule's first check against the full model, the share of requests that leave there, and the changed answers made there.", "",
            "| Size | Rule | Layer | Head differs from the full model % | On those that fit % | On those outside % | Requests that leave there % | Changed there |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, size in SIZES.items():
        for k in PLANNED:
            f = P[m]["first_check"][k]
            out.append(f"| {size} | `{k}` | {f['layer']} | {pc(f['head_disagrees'])} | {pc(f['head_disagrees_fits'])} | {pc(f['head_disagrees_outside'])} | {pc(f['leave_here'])} | {f['changed_here']} |")
    names = list(MATCHED)
    out += ["", "## After the fact: the few-check rules at equal depth", "",
            "Not in the plan, and made after its results were read. Each rule's setting is moved on the panel itself, with its layers and weights frozen, so these are readings in hindsight and not tests.", "",
            "| Size | Reading | " + " | ".join(names) + " |", "| --- | --- |" + " --- |" * len(names)]
    for m, size in SIZES.items():
        x = M[m]
        out.append(f"| {size} | Frozen: changed (layers run %) | " + " | ".join(f"{x['rules'][k]['frozen']['disagree']} ({pc(x['rules'][k]['frozen']['depth'])})" for k in names) + " |")
        for anchor in ("gate, familiar tuning", "entropy, gate's layers"):
            row = x[f"at the frozen depth of: {anchor}"]
            out.append(f"| {size} | Changed at the frozen depth of {anchor} ({pc(row[anchor]['depth'])}%) | " + " | ".join(str(row[k]["disagree"]) for k in names) + " |")
        out.append(f"| {size} | Least layers run % with at most {x['allowed']} changed | " + " | ".join(pc(x["rules"][k]["least_depth_within_target"]["depth"]) if x["rules"][k]["least_depth_within_target"] else "none" for k in names) + " |")
    out += [""] + speed_tables(res, P)
    out += crossfit_tables(res, P)
    path = res / f"{NAME}.md"; path.write_text("\n".join(out) + "\n"); print(f"{path}: {len(out)} lines")


def self_check():
    assert [allowed(n) for n in (764, 3075, 2086, 989, 150)] == [7, 30, 20, 9, 1]
    assert choose([9, 3, 5, 2, 1, 0], 3) == (3, True) and choose([0, 0, 0], 0) == (0, True) and choose([5, 4], 3) == (1, False)   # 3 at index 1 does not count: a stricter setting is over
    ok = np.array([True, False, True, True]); unit = np.array(["a", "a", "b", "c"]); data = np.array(["x", "x", "x", "y"])
    lo, hi = interval(ok, unit, data, np.ones(4, bool), np.random.default_rng(0))
    assert 0.5 <= lo <= 0.75 <= hi <= 1.0, (lo, hi)                           # dataset y always agrees; x gives 1/2, 2/3 or 1
    lo, hi = interval(ok, unit, data, data == "y", np.random.default_rng(0)); assert lo == hi == 1.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index").add_argument("file"); sub.add_parser("parts"); sub.add_parser("matched"); sub.add_parser("report"); sub.add_parser("check"); sub.add_parser("crossfit")
    f = sub.add_parser("fits"); f.add_argument("file"); f.add_argument("out")
    args = ap.parse_args()
    self_check()
    if args.cmd == "index": index(args.file)
    elif args.cmd == "report": report()
    elif args.cmd == "fits": fits(args.file, args.out)
    elif args.cmd in ("parts", "matched", "crossfit"):
        import gate_rules
        {"parts": parts, "matched": matched, "crossfit": crossfit}[args.cmd](gate_rules.OUT)
