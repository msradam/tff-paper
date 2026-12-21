"""Each rule's disagreements with the full model, split by who gives the correct answer (#4).

For the five rules of Table 1 at their default settings (gate_rules.json; the entropy rule's from entropy_cutoffs.json), on
one split's examples: how many exits disagree with the full model, and of those, how many have the exit alone correct, the
full model alone correct, or neither. Also each rule's accuracy and the full model's, on the same examples as agreement.
equal_depth.py prints the same split for four rules on the new tasks; this adds the entropy rule and takes any split, so the
same code runs on the test splits at the freeze. Counts only: no intervals, no verdict.

Run from smoke/, once per size (it fits the gate, seed 0, as gate_rules.py does):
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev python sims/disagreement_split.py > results/a100/kev-4b/disagreement_split.out
    SPLIT=test_new EXIT_OUT=... sims/disagreement_split.py          # the test split, scored at the freeze (or name a split as the argument)
Writes disagreement_split.json (or disagreement_split_<split>.json for another split, as gate_rules.py's TAG) in that folder.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g

RULES = ("learned", "entropy", "patience", "threshold", "fixed")                 # Table 1's order


def load(split):
    """-> arg, top [Q, L], gold [Q], entropy / log K [Q, L] for a development split or one scored at the freeze."""
    arg, top = g.load(split)
    scored = g.OUT / f"exit_heads_{split}.npz"
    if scored.exists():
        z = np.load(scored); gold, probs, K = z["gold"], z["probs"], z["K"]
    else:
        z = np.load(g.OUT / "exit_heads_preds.npz"); gold, probs, K = z[f"{split}_gold"], z[f"{split}_trained_probs"], z[f"{split}_K"]
    return arg, top, gold, g.entropy(probs, K, top)


def split_of(arg, gold, ex):
    """-> disagreements with the full model, and of them [the exit alone correct, the full model alone correct, neither]."""
    a, full = arg[np.arange(len(arg)), ex], arg[:, -1]
    d = a != full
    return int(d.sum()), [int((d & (a == gold)).sum()), int((d & (full == gold)).sum()), int((d & (a != gold) & (full != gold)).sum())]


def self_check():
    arg = np.array([[0, 1], [1, 0], [2, 0], [0, 0]]); gold = np.array([0, 0, 1, 0])
    # exits at layer 1: q0 exit 0 vs full 1 (exit right), q1 exit 1 vs full 0 (full right), q2 exit 2 vs full 0 (neither), q3 agrees
    assert split_of(arg, gold, np.zeros(4, int)) == (3, [1, 1, 1])


def main():
    self_check()
    name = sys.argv[1] if len(sys.argv) > 1 else g.SPLIT                         # the SPLIT switch (gate_rules.py), heldout by default
    saved = json.loads((g.OUT / "gate_rules.json").read_text())["tuned_familiar_0.99"]
    ent = json.loads((g.OUT / "entropy_cutoffs.json").read_text())["entropy"]["settings"]["entropy"]
    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    arg, top, gold, e = load(name)
    L = arg.shape[1]
    layer = np.arange(1, L + 1)[None]
    (t, m), (k, pm) = saved["threshold"]["setting"], saved["patience"]["setting"]
    fires = {"learned": gate(arg, top) >= saved["learned"]["setting"],
             "entropy": (e <= ent["entropy_over_log_k"]) & (layer >= ent["min_layer"]),
             "patience": (g.run_length(arg) >= k + 1) & (layer >= pm),
             "threshold": (top >= t) & (layer >= m),
             "fixed": np.broadcast_to(layer == saved["fixed"]["setting"], arg.shape)}
    out = {"split": name, "examples": len(arg), "layers": L,
           "full_model_accuracy": float((arg[:, -1] == gold).mean()), "rules": {}}
    for f in RULES:
        ex, ok = g.exits(arg, fires[f])
        n, s = split_of(arg, gold, ex)
        out["rules"][f] = {"depth": float(((ex + 1) / L).mean()), "agree": float(ok.mean()),
                           "accuracy": float((arg[np.arange(len(arg)), ex] == gold).mean()),
                           "disagree": n, "exit_correct": s[0], "full_correct": s[1], "neither": s[2]}
        if name == "heldout" and f != "entropy":                                  # the same numbers as the saved run
            assert np.allclose([out["rules"][f]["depth"], out["rules"][f]["agree"]], saved[f]["heldout"], atol=1e-9), f
    if name == "heldout":
        eq = json.loads((g.OUT / "equal_depth.json").read_text())["default_split"]
        for f, v in eq.items():
            r = out["rules"][f]; assert [r["exit_correct"], r["full_correct"], r["neither"]] == v, f"{f} differs from equal_depth.json"
    (g.OUT / ("disagreement_split.json" if name == "heldout" else f"disagreement_split_{name}.json")).write_text(json.dumps(out, indent=1))
    print(f"{name}: {len(arg)} examples, {L} layers; full model accuracy {100 * out['full_model_accuracy']:.1f}%\n")
    print(f"{'rule':10s} {'agree':>6s} {'acc':>6s} {'depth':>6s} | {'disagree':>8s} = {'exit right':>10s} + {'full right':>10s} + {'neither':>7s} | accuracy cost")
    for f, r in out["rules"].items():
        print(f"{f:10s} {100 * r['agree']:6.1f} {100 * r['accuracy']:6.1f} {100 * r['depth']:6.1f} | {r['disagree']:8d} = {r['exit_correct']:10d} + "
              f"{r['full_correct']:10d} + {r['neither']:7d} | {100 * (out['full_model_accuracy'] - r['accuracy']):+.1f} points")


if __name__ == "__main__":
    main()
