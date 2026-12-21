"""The freeze: one settings file per model size, and the one script that scores the test splits from it (#40).

`write` collects, for one size, everything that was chosen on development data into freeze/<model>.json: every rule's setting
under each way of picking it, the gate's weights, the sparse gate's heads, weights and setting, the layers and setting of each simple rule
in the paper's Table 3, the three rules tuned on unseen tasks, the seeds, a checksum of the exit heads and the list of main and exploratory analyses. The file is committed and tagged (freeze-*); from then on nothing in it changes.

`score` reads only that file and the two scored test splits (exit_heads.py --score; hpc/score.sbatch). It fits nothing and
tunes nothing: each setting is applied to the scored answers, and the script writes depth, agreement and accuracy for each.
The adaptation sims and the intervals (sims/, SPLIT=test_new) read the same scored files, as the run guide's freeze section lists.

`check` compares a `score` run on development questions scored under a throwaway name (see below) with the development numbers
already in git, setting by setting. It has to match to rounding before any test split is scored.

Run from smoke/, one size at a time (EXIT_OUT picks the size's folder as for gate_rules.py):
    EXIT_OUT=results/a100/kev-4b python freeze.py write
    EXIT_OUT=results/a100/kev-4b python freeze.py score                        # test_familiar and test_new -> test_scores.json
    EXIT_OUT=results/a100/kev-4b python freeze.py score --familiar devcheck_familiar --new devcheck --out devcheck_scores.json
    EXIT_OUT=results/a100/kev-4b python freeze.py check devcheck_scores.json
    EXIT_OUT=results/a100/kev-4b python freeze.py score --familiar familiar --new heldout --out dev_scores.json   # from the saved answers, no GPU
paper/figures/latency_agreement.py writes the paper's agreement tables and Figure 1 from dev_scores.json, or from test_scores.json with SCORES=test.
`score` stops on a test split unless the exit heads' checksum matches the one in the file (when the heads are there to read).
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, torch
import gate_rules as g

FAMILIES = ("fixed", "threshold", "patience", "entropy", "learned")
METHODS = ("default", "crc", "crc_question", "worst_task")
SEEDS = {"gate_fit": 0, "bootstrap": 0, "adaptation_draws": 0}
ANALYSES = {
    "main": ["the learned gate against the tuned fixed layer, in agreement (98% interval)",
             "the quick fix against the matched-depth baseline (98% interval)",
             "the gate refit against the quick fix (98% interval)",
             "head adaptation against the matched-depth baseline (98% interval)",
             "the sparse gate against the threshold rule at the threshold rule's predicted time (98% interval)"],
    "exploratory": ["the entropy rule and the cutoff methods (entropy_cutoffs.py)", "the gate on a fine grid and at equal depth (sims/equal_depth.py)",
                    "the setting picked on left-out tasks (sims/pick_strict.py)", "the gate ladder (gate_ladder.py)",
                    "the sparse gate's other comparisons (sims/sparse_gate.py, sims/equal_latency.py)", "pooled head retraining and the label budget (sims/h4_*.py)",
                    "the threshold and entropy rules with few checks and with no familiar disagreement (sims/sparse_simple.py, sims/same_criterion.py), "
                    "and the threshold rule read only after attention layers (sims/attention_checks.py)",
                    "the split of disagreements by who is correct",
                    "the gate, threshold and entropy rules tuned on tasks the exit heads had not seen (sims/unseen_gate.py): whether each agrees on at least 99%, "
                    "and the gate against the threshold rule"],
    "stay_on_development": ["every speedup (timing tunes nothing)", "the shallowest setting that reaches 99% on new tasks (chosen on them)",
                            "the gate at the fixed layer's depth (matched on new-task depth)"]}
SPARSE = ("heads", "setting", "weights", "bias")                               # copied from sparse_gate.json into the freeze file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def key(setting):
    return tuple(setting) if isinstance(setting, list) else setting


def entries(out):
    """Every frozen (name, family, setting) from the development outputs in the folder `out`; setting None never exits early."""
    read = lambda f: json.loads((out / f).read_text())
    rules, cuts, deep, strict = read("gate_rules.json")["tuned_familiar_0.99"], read("entropy_cutoffs.json")["cutoffs"], read("equal_depth.json"), read("pick_strict.json")["rows"]
    rows = [{"name": m, "family": f, "setting": cuts[f][m if m != "default" else "paper"]["setting"]} for m in METHODS for f in FAMILIES]
    for f in ("fixed", "threshold", "patience", "learned"):                      # the defaults must be the ones gate_rules.py tuned
        a = next(r for r in rows if r["name"] == "default" and r["family"] == f)["setting"]
        assert key(a) == key(rules[f]["setting"] if f in rules else None), (f, a, rules.get(f))
    if "patience+threshold" in rules: rows.append({"name": "default", "family": "patience+threshold", "setting": rules["patience+threshold"]["setting"]})
    rows += [{"name": "gate_strict_0.995", "family": "learned", "setting": 0.995},
             {"name": "gate_risk_control_fine", "family": "learned", "setting": deep["risk_control_fine"]["setting"]},
             {"name": "gate_no_familiar_disagreement", "family": "learned", "setting": deep["no_familiar_disagreement"]["setting"]},
             {"name": "gate_left_out_21_of_22", "family": "learned", "setting": strict["primary"]["setting"]},
             {"name": "gate_left_out_all_22", "family": "learned", "setting": strict["worst_task"]["setting"]}]
    return rows


def simple(out):
    """The threshold and entropy rules of the paper's Table 3, and the default threshold read only after attention layers:
    {name: family, the layers it reads before the last, setting}. Copied from the development outputs in the folder `out`."""
    few, every, attn = (json.loads((out / f).read_text()) for f in ("sparse_simple.json", "same_criterion.json", "attention_checks.json"))
    L, (t, m) = attn["layers"], attn["rules"]["threshold"]["same setting"]["setting"]
    rows = {name: {"family": name.split(",")[0], "heads": v["heads"], "setting": v["setting"]} for name, v in few.items()}
    rows |= {f"{f}, every layer": {"family": f, "heads": list(range(every[f]["min_layer"], L)), "setting": every[f]["setting"]} for f in ("threshold", "entropy")}
    rows["threshold, attention layers"] = {"family": "threshold", "heads": [l for l in attn["attention_layers"] if m <= l < L], "setting": t}
    return rows


def unseen(out):
    """The three rules tuned on tasks the exit heads had not seen (sims/unseen_gate.py): {name: family, heads, setting, and the gate's weights}."""
    return {f"{f}, unseen tasks": {"family": f} | {k: r[k] for k in SPARSE if k in r}
            for f, r in json.loads((out / "unseen_gate.json").read_text())["rules"].items()}


def write(model, out):
    torch.manual_seed(SEEDS["gate_fit"])
    gate = g.fit_gate(*g.load("train"))
    arg, top = g.load("heldout")
    saved = json.loads((out / "gate_rules.json").read_text())["tuned_familiar_0.99"]["learned"]
    assert np.allclose(g.point(arg, gate(arg, top) >= saved["setting"]), saved["heldout"], atol=1e-9), "this gate is not the saved gate"
    heads = out / "exit_heads.pt"
    freeze = {"model": model, "layers": int(arg.shape[1]), "seeds": SEEDS,
              "exit_heads": {"file": "exit_heads.pt", "sha256": sha256(heads) if heads.exists() else None},
              "gate": {"weights": gate.lin.weight.detach().numpy()[0].astype(float).tolist(), "bias": float(gate.lin.bias.item())},
              "sparse_gate": {k: json.loads((out / "sparse_gate.json").read_text())[k] for k in SPARSE},
              "simple_rules": simple(out), "unseen_rules": unseen(out), "settings": entries(out), "analyses": ANALYSES}
    path = Path("freeze") / f"{model}.json"
    path.parent.mkdir(exist_ok=True); path.write_text(json.dumps(freeze, indent=1))
    print(f"{path}: {len(freeze['settings'])} settings, {len(freeze['simple_rules'])} simple rules, {len(freeze['unseen_rules'])} rules tuned on unseen tasks, {len(freeze['gate']['weights'])} gate weights, heads "
          + ("checksummed" if freeze["exit_heads"]["sha256"] else "NOT found: write again where exit_heads.pt is"))


def few(rule, arg, top, ent, gold):
    """A frozen rule that reads only the heads at layers rule["heads"] and the last layer, on one split: the sparse gate (it has
    weights), or the threshold or entropy rule. Nothing is fit here. heads_run counts the last layer's, as the cost model does."""
    L, q, s = arg.shape[1], np.arange(len(arg)), rule["setting"]
    cols = np.array([l - 1 for l in sorted(rule["heads"])] + [L - 1])
    if "weights" in rule: fire = 1 / (1 + np.exp(-(g.features(arg[:, cols], top[:, cols]) @ np.array(rule["weights"], np.float32) + rule["bias"]))) >= s
    else: fire = {"threshold": top[:, cols] >= s, "entropy": ent[:, cols] <= s}[rule["family"]]
    ex, ok = g.exits(arg[:, cols], fire)
    return {"setting": s, "heads": sorted(rule["heads"]), "questions": len(arg), "depth": float(((cols[ex] + 1) / L).mean()),
            "heads_run": float((ex + 1).mean()), "agree": float(ok.mean()), "disagree": int((~ok).sum()),
            "accuracy": float((arg[q, cols[ex]] == gold).mean())}


def scores(freeze, name):
    """The frozen settings applied to one scored split -> {setting name: metrics}. Nothing is fit here. "familiar" and "heldout"
    are the development splits, which exit_heads_preds.npz holds under their own names."""
    dev = name in ("familiar", "heldout")
    z = np.load(g.OUT / ("exit_heads_preds.npz" if dev else f"exit_heads_{name}.npz"))
    arg, top, gold, K, probs = (z[f"{name}_{k}" if dev else k] for k in (("trained_arg", "trained_top", "gold", "K", "trained_probs") if dev else ("arg", "top", "gold", "K", "probs")))
    assert arg.shape[1] == freeze["layers"], f"{name} has {arg.shape[1]} layers, the freeze file {freeze['layers']}"
    w, b = np.array(freeze["gate"]["weights"], np.float32), freeze["gate"]["bias"]
    gate = 1 / (1 + np.exp(-(g.features(arg, top) @ w + b)))                   # the frozen logistic regression, [Q, L]
    ent = g.entropy(probs, K, top); fires = g.rules(arg, top, None, ent)
    L, q = arg.shape[1], np.arange(len(arg))
    out = {}
    for e in freeze["settings"]:
        s = e["setting"]
        fire = np.zeros(arg.shape, bool) if s is None else gate >= s if e["family"] == "learned" else fires[(e["family"], key(s))]
        ex, ok = g.exits(arg, fire)
        out[f"{e['name']}/{e['family']}"] = {"setting": s, "questions": len(arg), "depth": float(((ex + 1) / L).mean()),
                                            "agree": float(ok.mean()), "disagree": int((~ok).sum()), "accuracy": float((arg[q, ex] == gold).mean())}
    out["full model"] = {"questions": len(arg), "depth": 1.0, "agree": 1.0, "disagree": 0, "accuracy": float((arg[:, -1] == gold).mean())}
    out["sparse_gate/learned"] = few(freeze["sparse_gate"], arg, top, ent, gold)
    for name, rule in (freeze["simple_rules"] | freeze["unseen_rules"]).items(): out[name] = few(rule, arg, top, ent, gold)
    return out


def score(args):
    freeze = json.loads((Path("freeze") / f"{g.OUT.name}.json").read_text())
    heads = g.OUT / freeze["exit_heads"]["file"]
    if freeze["exit_heads"]["sha256"] and heads.exists():
        assert sha256(heads) == freeze["exit_heads"]["sha256"], "these exit heads are not the frozen ones"
    elif args.new.startswith("test"):
        sys.exit("the freeze file has no checksum for the exit heads, or they are not here: write the file where they are first")
    res = {"model": freeze["model"], "familiar": scores(freeze, args.familiar), "new": scores(freeze, args.new)}
    (g.OUT / args.out).write_text(json.dumps(res, indent=1))
    print(f"{g.OUT / args.out}: {len(res['new'])} settings on {args.familiar} and {args.new}")


def check(path):
    """A scores file made from development questions under a throwaway name, against the development numbers in git."""
    got, read = json.loads(Path(path).read_text() if Path(path).exists() else (g.OUT / path).read_text()), lambda f: json.loads((g.OUT / f).read_text())
    cuts, deep, strict = read("entropy_cutoffs.json")["cutoffs"], read("equal_depth.json"), read("pick_strict.json")["rows"]
    want = {f"{m}/{f}": (cuts[f][m if m != "default" else "paper"]["depth"][0], cuts[f][m if m != "default" else "paper"]["agree"][0],
                         cuts[f][m if m != "default" else "paper"]["accuracy"][0]) for m in METHODS for f in FAMILIES}
    want |= {"gate_risk_control_fine/learned": (deep["risk_control_fine"]["new_depth"], deep["risk_control_fine"]["new_agree"][0] / 100, deep["risk_control_fine"]["new_accuracy"]),
             "gate_no_familiar_disagreement/learned": (deep["no_familiar_disagreement"]["new_depth"], deep["no_familiar_disagreement"]["new_agree"][0] / 100, deep["no_familiar_disagreement"]["new_accuracy"]),
             "gate_strict_0.995/learned": (deep["kept_0.995"]["new_depth"], deep["kept_0.995"]["new_agree"][0] / 100, deep["kept_0.995"]["new_accuracy"]),
             "gate_left_out_21_of_22/learned": (strict["primary"]["depth"], strict["primary"]["agree"], None),
             "gate_left_out_all_22/learned": (strict["worst_task"]["depth"], strict["worst_task"]["agree"], None)}
    pt = read("gate_rules.json")["tuned_familiar_0.99"].get("patience+threshold")
    if pt: want["default/patience+threshold"] = (pt["heldout"][0], pt["heldout"][1], None)
    want["sparse_gate/learned"] = tuple(read("sparse_gate.json")["new"][k] for k in ("depth", "agree", "accuracy"))
    want |= {name: (v["new"]["depth"], v["new"]["agree"], None) for name, v in read("sparse_simple.json").items()}
    want |= {f"{f}, every layer": (v["new"]["depth"], v["new"]["agree"], None) for f, v in read("same_criterion.json").items() if f != "costs"}
    want |= {f"{f}, unseen tasks": tuple(v["new"][k] for k in ("depth", "agree", "accuracy")) for f, v in read("unseen_gate.json")["rules"].items()}
    attn = read("attention_checks.json")["rules"]["threshold"]["same setting"]
    want["threshold, attention layers"] = (attn["depth"], attn["agree"][0], attn["accuracy"])
    bad, n = [], 0
    for name, (d, a, acc) in want.items():
        r = got["new"][name]; n += 1
        if abs(r["depth"] - d) > 1e-9 or abs(r["agree"] - a) > 1e-9 or (acc is not None and abs(r["accuracy"] - acc) > 1e-9): bad.append((name, r["depth"], d, r["agree"], a))
    for b in bad: print("MISMATCH", b)
    print(f"{n - len(bad)} of {n} frozen settings reproduce the development numbers in git" + ("" if not bad else f"; {len(bad)} do not"))
    return not bad


def self_check():
    assert key([0.7, 14]) == (0.7, 14) and key(0.98) == 0.98 and key(None) is None and key(17) == 17


if __name__ == "__main__":
    self_check()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("write")
    s = sub.add_parser("score"); s.add_argument("--familiar", default="test_familiar"); s.add_argument("--new", default="test_new"); s.add_argument("--out", default="test_scores.json")
    c = sub.add_parser("check"); c.add_argument("scores")
    a = ap.parse_args()
    if a.cmd == "write": write(g.OUT.name, g.OUT)
    elif a.cmd == "score": score(a)
    else: sys.exit(0 if check(a.scores) else 1)
