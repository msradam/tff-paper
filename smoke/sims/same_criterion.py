"""The sparse gate's criterion given to the two simple confidence rules, so the main comparison uses rules picked the same way.

For each first layer m, a rule's setting is the loosest before the first familiar example that disagrees (walking from
strict); m is the one with the lowest predicted familiar time, as sparse_gate.py picks its heads. A rule runs one head per
layer from m to its exit. The chosen setting is then scored on the new-task development examples. Exploratory: designed
after the development results were seen.

Run from smoke/, once per size; it reads saved predictions and costs only, and writes same_criterion.json:
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev --extra mlx python sims/same_criterion.py > results/a100/kev-4b/same_criterion.out
"""
import json, sys
import numpy as np
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec

cost = json.loads((g.OUT / "sparse_gate.json").read_text())["costs"]
c_layer, c_check, full = cost["layer_ms"], cost["head_and_read_ms"], cost["full_pass_ms"]
fam, new = ec.load("familiar"), ec.load("heldout")
L = fam["arg"].shape[1]
lay = np.arange(1, L + 1)[None]
GRID = {"threshold": np.round(np.arange(0.9995, 0.5, -0.0005), 4), "entropy": np.geomspace(1e-4, 1, 600)}   # strict to loose


def run(d, rule, m, s):
    """-> agrees, exit layer and predicted ms per request; a head at each layer from m to the exit."""
    fire = (d["top"] >= s if rule == "threshold" else d["ent"] <= s) & (lay >= m)
    ex, ok = g.exits(d["arg"], fire)
    return ok, ex + 1, (ex + 1) * c_layer + np.maximum(ex + 2 - m, 1) * c_check


def loosest(rule, m):
    last = None
    for s in GRID[rule]:
        if not run(fam, rule, m, s)[0].all(): break
        last = s
    return last


out = {"costs": cost}
for rule in GRID:
    picks = [(run(fam, rule, m, s)[2].mean(), m, s) for m in range(1, L) if (s := loosest(rule, m)) is not None]
    t, m, s = min(picks)
    assert run(fam, rule, m, s)[0].all()
    ok, ex, ms = run(new, rule, m, s)
    out[rule] = {"setting": float(s), "min_layer": m, "familiar_predicted_ms": float(t),
                 "new": {"agree": float(ok.mean()), "disagree": int((~ok).sum()), "depth": float(ex.mean() / L), "predicted_ms": float(ms.mean())}}
    print(f"{rule:10s} first layer {m}, setting {s:.4f}: new tasks agree {100 * ok.mean():.1f}% ({(~ok).sum()} of {len(ok)} disagree), "
          f"depth {100 * ex.mean() / L:.1f}%, predicted {full / ms.mean():.2f}x")
(g.OUT / "same_criterion.json").write_text(json.dumps(out, indent=1))
