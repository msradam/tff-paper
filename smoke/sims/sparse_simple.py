"""Sparse checking for the two simple confidence rules: does the sparse gate need its learned gate, or only its few heads?

The threshold and entropy rules get the sparse gate's own search (sims/sparse_gate.py): grow a set S of head layers one layer
at a time, at each candidate take the loosest setting before the first familiar example that disagrees, keep the layer that
lowers the predicted familiar time most, stop when none does. Also each rule on the sparse gate's own head layers. Scored on
the new-task development examples. Exploratory: designed after the development results were seen.

Run from smoke/, once per size; it reads saved predictions and costs only, and writes sparse_simple.json:
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev --extra mlx python sims/sparse_simple.py > results/a100/kev-4b/sparse_simple.out
"""
import json, sys
import numpy as np
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec

sp = json.loads((g.OUT / "sparse_gate.json").read_text())
c_layer, c_check, full = (sp["costs"][k] for k in ("layer_ms", "head_and_read_ms", "full_pass_ms"))
fam, new = ec.load("familiar"), ec.load("heldout")
L = fam["arg"].shape[1]
GRID = {"threshold": np.round(np.arange(0.9995, 0.5, -0.0005), 4), "entropy": np.geomspace(1e-4, 1, 600)}   # strict to loose


def run(d, rule, S, s):
    """-> agrees, exit layer, predicted ms per request. The final head's read counts as a check, as in sparse_gate.py."""
    cols = [l - 1 for l in S] + [L - 1]
    fire = d["top"][:, cols] >= s if rule == "threshold" else d["ent"][:, cols] <= s
    ex, ok = g.exits(d["arg"][:, cols], fire)
    layer = np.array(cols)[ex] + 1
    return ok, layer, layer * c_layer + (ex + 1) * c_check


def tune(rule, S):
    """-> (predicted familiar ms, setting) at the loosest setting before the first familiar disagreement, or None."""
    last = None
    for s in GRID[rule]:
        if not run(fam, rule, S, s)[0].all(): break
        last = s
    return None if last is None else (float(run(fam, rule, S, last)[2].mean()), float(last))


def search(rule):
    S, best = [], (np.inf, None)
    while True:
        tried = [(t, sorted(S + [l])) for l in range(1, L) if l not in S and (t := tune(rule, sorted(S + [l])))]
        if not tried or min(tried)[0][0] >= best[0]: return S, best
        best, S = min(tried)


out = {}
for rule in GRID:
    for name, (S, t) in (("own heads", search(rule)), ("gate's heads", (sp["heads"], tune(rule, sp["heads"])))):
        if t is None or t[1] is None: print(f"{rule:10s} {name:13s} {S}: never exits"); continue
        assert run(fam, rule, S, t[1])[0].all()
        ok, layer, ms = run(new, rule, S, t[1])
        out[f"{rule}, {name}"] = {"heads": S, "setting": t[1], "familiar_predicted_ms": t[0], "new": {
            "agree": float(ok.mean()), "disagree": int((~ok).sum()), "depth": float(layer.mean() / L), "predicted_ms": float(ms.mean())}}
        print(f"{rule:10s} {name:13s} {S}, setting {t[1]:.4f}: new tasks agree {100 * ok.mean():.1f}% ({(~ok).sum()} of {len(ok)} disagree), "
              f"depth {100 * layer.mean() / L:.1f}%, predicted {full / ms.mean():.2f}x")
n = sp["new"]
print(f"sparse gate {sp['heads']}: agree {100 * n['agree']:.1f}% ({n['disagree']} disagree), predicted {full / n['predicted_ms']:.2f}x")
(g.OUT / "sparse_simple.json").write_text(json.dumps(out, indent=1))
