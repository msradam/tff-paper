"""Apply the saved control rules (same_task_gate.json) and unseen-task rules to a scored new-task split, counts only.
sims/unseen_gate.py --new --same-tasks does this with intervals, but it reads the question file for the question groups.
This reads only the scored answers, so it can run where the test questions are not, and it tunes nothing.
    SPLIT=test_new PYTHONPATH=$PWD EXIT_OUT=results/a100/kev-9b python control_count.py     # from smoke/
writes same_task_counts_test_new.json: per rule, how many answers differ from the full model, and the predicted speedup.
With SPLIT unset it prints the development counts, which must equal those in same_task_gate.json and unseen_gate.json."""
import json, sys, numpy as np
sys.path.insert(0, "sims")
import gate_rules as g, unseen_gate as u
arg, top = g.load(g.SPLIT); L = arg.shape[1]
z, pre = (np.load(g.OUT / "exit_heads_preds.npz"), ("heldout_trained_", "heldout_")) if g.SPLIT == "heldout" else (np.load(g.OUT / f"exit_heads_{g.SPLIT}.npz"), ("", ""))
d = {"arg": arg, "top": top, "ent": g.entropy(z[pre[0] + "probs"], z[pre[1] + "K"], top)}
gate = lambda e: 1 / (1 + np.exp(-(g.features(*(d[k][:, [l - 1 for l in e["heads"]] + [L - 1]] for k in ("arg", "top"))) @ np.array(e["weights"]) + e["bias"])))
res = {}
for name in ("same_task_gate.json", "unseen_gate.json"):
    out = json.loads((g.OUT / name).read_text()); cost = out["costs"]
    for rule, e in out["rules"].items():
        if not e: continue
        cols = [l - 1 for l in e["heads"]] + [L - 1]
        sc = d["top"][:, cols] if rule == "threshold" else d["ent"][:, cols] if rule == "entropy" else gate(e)
        ok, layer, ms = u.run(d["arg"], sc, e["heads"], e["setting"], rule, cost); res[f"{name.split('_gate')[0]}/{rule}"] = [int((~ok.astype(bool)).sum()), round(float(cost["full_pass_ms"] / ms.mean()), 3) if hasattr(ms, "mean") else None]
print(g.OUT.name, g.SPLIT, len(arg), json.dumps(res))
if g.TAG: (g.OUT / f"same_task_counts{g.TAG}.json").write_text(json.dumps({"split": g.SPLIT, "questions": len(arg), "disagree_and_predicted_x": res}, indent=1))
else:
    for name in ("same_task", "unseen"):
        saved = json.loads((g.OUT / f"{name}_gate.json").read_text())["rules"]
        for rule, e in saved.items(): assert not e or res[f"{name}/{rule}"][0] == e["new"]["disagree"], (name, rule)
