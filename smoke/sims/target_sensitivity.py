"""How the default setting depends on the tuning target (#23): every rule tuned to 97%, 98% and 99% agreement on the familiar
examples, then scored on the new tasks.

The paper's default is the shallowest setting with at least 99% familiar agreement (at most 4 of the 433 disagree). That
target was chosen after seeing development results; the first plan said 97% (at most 12). Here the five rules of Table 1
are tuned the same way at each target, on their kept grids, and the gate also on the fine grid of equal_depth.py (step
0.0005), where the kept grid of 34 settings jumps from 0.98 to 0.995. Exploratory: no intervals, no verdict.

Run from smoke/, once per size (it fits the gate, seed 0, as gate_rules.py does):
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev python sims/target_sensitivity.py > results/a100/kev-4b/target_sensitivity.out
Writes target_sensitivity.json in that folder; SPLIT=test_new scores the test split and writes target_sensitivity_test_new.json.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec

TARGETS = (0.97, 0.98, 0.99)
RULES = ("learned", "learned_fine", "entropy", "patience", "threshold", "fixed")
FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                         # equal_depth.py's grid


def main():
    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    D = {"familiar": ec.load("familiar"), "heldout": ec.load(g.SPLIT)}    # "heldout": the new-task split SPLIT
    fires = {}
    for s, d in D.items():
        fires[s] = g.rules(d["arg"], d["top"], gate, d["ent"])
        score = gate(d["arg"], d["top"])
        fires[s] |= {("learned_fine", float(t)): score >= t for t in FINE}
    pts = {s: {k: g.point(D[s]["arg"], f) for k, f in fires[s].items()} for s in fires}
    held, fam, L = D["heldout"], D["familiar"], D["heldout"]["arg"].shape[1]
    saved = json.loads((g.OUT / "gate_rules.json").read_text())
    ent99 = json.loads((g.OUT / "entropy_cutoffs.json").read_text())["entropy"]["settings"]["entropy"]
    out = {"familiar_examples": len(fam["arg"]), "new_examples": len(held["arg"]), "layers": L,
           "full_model_accuracy": float((held["arg"][:, -1] == held["gold"]).mean()), "targets": {}}
    for target in TARGETS:
        t = g.tuned(pts["familiar"], pts["heldout"], target)
        row = {}
        for f in RULES:
            if f not in t:
                row[f] = None; continue                                          # no setting reaches the target: never exits
            s = t[f]["setting"]
            ex, ok = g.exits(held["arg"], fires["heldout"][(f, s)])
            fok = g.exits(fam["arg"], fires["familiar"][(f, s)])[1]
            row[f] = {"setting": s, "familiar_disagree": int((~fok).sum()), "familiar_depth": t[f]["familiar"][0],
                      "agree": float(ok.mean()), "accuracy": float((held["arg"][np.arange(len(ex)), ex] == held["gold"]).mean()),
                      "depth": float(((ex + 1) / L).mean())}
        key = f"tuned_familiar_{target}"
        if key in saved:                                                         # the same settings as gate_rules.py chose
            for f in ("learned", "patience", "threshold", "fixed"):
                assert json.loads(json.dumps(row[f]["setting"])) == saved[key][f]["setting"], f"{f} at {target}"
        if target == 0.99:
            assert np.allclose(row["entropy"]["setting"], (ent99["entropy_over_log_k"], ent99["min_layer"])), "entropy at 0.99"
        out["targets"][str(target)] = row
    (g.OUT / f"target_sensitivity{g.TAG}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"{len(fam['arg'])} familiar and {len(held['arg'])} new-task examples, {L} layers; full model accuracy on new tasks "
          f"{100 * out['full_model_accuracy']:.1f}%")
    for target, row in out["targets"].items():
        print(f"\ntarget {float(target):.0%} on familiar (at most {int(np.floor((1 - float(target)) * len(fam['arg']) + 1e-9))} disagree):")
        print(f"  {'rule':13s} {'setting':26s} {'fam. dis.':>9s} | {'new agree':>9s} {'accuracy':>8s} {'depth':>6s}")
        for f, r in sorted(row.items(), key=lambda kv: -(kv[1] or {"agree": -1})["agree"]):
            if r is None:
                print(f"  {f:13s} never exits"); continue
            s = r["setting"]; s = f"({s[0]:.4f}, {s[1]})" if f == "entropy" else str(s)
            print(f"  {f:13s} {s:26s} {r['familiar_disagree']:9d} | {100 * r['agree']:9.1f} {100 * r['accuracy']:8.1f} {100 * r['depth']:6.1f}")


if __name__ == "__main__":
    main()
