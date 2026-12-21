"""The every-head gate with a minimum layer (#65).

Table 3's every-head gate reads a head after every layer from the first, while the threshold, patience and entropy
rules wait for a minimum layer. Its setting already comes from the fine grid (step 0.0005) at the no-disagreement
criterion (sparse_gate.py's `every_head_same_criterion`). Here it gets a minimum layer m as well: the gate is the sparse
gate's own code with its heads at every layer from m to L - 1, fit on the training examples (seed 0) and set to the
loosest step of the fine grid before the first of the 433 familiar examples that disagrees. m is the one with the
lowest predicted familiar time, as sparse_gate.py picks its heads. The rule is written in sparse_gate.json's format, so
exit_timing_torch.py can time it as it times the sparse gate.

Predicted time is the sparse gate's cost model, with the costs sparse_gate.json was searched at: layers run times the
cost of a layer plus heads run times the cost of a head with its read. The every-head gate (m = 1) and the sparse gate
are scored the same way here, so the three predicted speeds compare directly.

After the fact: designed and run after the test split was scored; it changes no setting of the paper's rules.

Run from smoke/, once per size; it reads saved predictions only (CPU):
    EXIT_OUT=results/a100/kev-4b hpc/run.sh python sims/every_head_min_layer.py > results/a100/kev-4b/every_head_min_layer.out
Writes every_head_min_layer.json (the search, the scores and the chosen rule in sparse_gate.json's format).
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g

FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                         # strict to loose, as sparse_gate.py
SP = json.loads((g.OUT / "sparse_gate.json").read_text())
C_LAYER, C_CHECK, FULL = SP["costs"]["layer_ms"], SP["costs"]["head_and_read_ms"], SP["costs"]["full_pass_ms"]
tr, fam, dev, test = g.load("train"), g.load("familiar"), g.load("heldout"), g.load("test_new")
L = tr[0].shape[1]


def fit(S):
    """As sparse_gate.py: the gate over the heads at layers S and the last layer, seed 0."""
    cols = [l - 1 for l in sorted(S)] + [L - 1]
    torch.manual_seed(0)
    return g.fit_gate(tr[0][:, cols], tr[1][:, cols]), cols


def exits(gate_scores, arg_cols, tau):
    ex, ok = g.exits(arg_cols, gate_scores >= tau)
    return ex, ok


def setting(gate, cols):
    """The loosest step of FINE before the first familiar example that disagrees (None: even the strictest fails)."""
    s, a = gate(fam[0][:, cols], fam[1][:, cols]), fam[0][:, cols]
    return g.walk(FINE, lambda t: exits(s, a, t)[1].all())


def score(gate, cols, tau, split):
    arg, top = split[0][:, cols], split[1][:, cols]
    ex, ok = exits(gate(arg, top), arg, tau)
    layer, heads = np.array(cols)[ex] + 1, ex + 1
    ms = (layer * C_LAYER + heads * C_CHECK).mean()
    return {"agree": float(ok.mean()), "disagree": int((~ok).sum()), "depth": float(layer.mean() / L), "layers": float(layer.mean()),
            "heads": float(heads.mean()), "predicted_ms": float(ms), "predicted_x": float(FULL / ms)}


search = []
for m in range(1, L):
    gate, cols = fit(range(m, L)); tau = setting(gate, cols)
    search.append({"min_layer": m, "setting": None if tau is None else float(tau),
                   "familiar_predicted_ms": None if tau is None else score(gate, cols, tau, fam)["predicted_ms"]})
ok = [s for s in search if s["setting"] is not None]
best = min(ok, key=lambda s: s["familiar_predicted_ms"])
m, tau = best["min_layer"], best["setting"]
gate, cols = fit(range(m, L))
assert float(setting(gate, cols)) == tau

every, every_cols = fit(range(1, L)); every_tau = float(setting(every, every_cols))
assert abs(every_tau - SP["every_head_same_criterion"]["setting"]) < 1e-9, (every_tau, SP["every_head_same_criterion"]["setting"])
def saved(rule):
    """A gate from saved weights (sparse_gate.json's format), as exit_timing_torch.py runs it."""
    lin = torch.nn.Linear(len(rule["weights"]), 1)
    with torch.no_grad(): lin.weight[0] = torch.tensor(rule["weights"]); lin.bias[0] = rule["bias"]
    gate = lambda a, t: torch.sigmoid(lin(torch.from_numpy(g.features(a, t)))).squeeze(-1).detach().numpy()
    gate.lin = lin
    return gate, [l - 1 for l in sorted(rule["heads"])] + [L - 1]


sparse, sparse_cols = saved(SP)                                              # the sparse gate as timed (fit on the cluster)
assert float(setting(sparse, sparse_cols)) == SP["setting"]
assert abs(score(sparse, sparse_cols, SP["setting"], dev)["agree"] - SP["new"]["agree"]) < 1e-9

rows = {"every-head gate": (every, every_cols, every_tau), f"every-head gate from layer {m}": (gate, cols, tau),
        "sparse gate": (sparse, sparse_cols, SP["setting"])}
out = {"after_the_fact": "run after the test split was scored; changes no setting of the paper's rules",
       "costs": SP["costs"], "search": search,
       "chosen": {"min_layer": m, "heads": list(range(m, L)), "setting": tau, "weights": gate.lin.weight.detach()[0].tolist(),
                  "bias": gate.lin.bias.item(), "familiar_budget": 0},
       "scores": {name: {split: score(*r, d) for split, d in (("familiar", fam), ("development", dev), ("test", test))}
                  for name, r in rows.items()}}
(g.OUT / "every_head_min_layer.json").write_text(json.dumps(out, indent=1) + "\n")

print(f"costs as sparse_gate.json: a layer {C_LAYER:.3f} ms, a head with its read {C_CHECK:.3f} ms, the full pass {FULL:.2f} ms; "
      f"no familiar example may disagree\n")
for s in search:
    print(f"  from layer {s['min_layer']:2d}: " + ("no setting passes" if s["setting"] is None else
          f"setting {s['setting']:.4f}, predicted familiar {s['familiar_predicted_ms']:.3f} ms"))
print(f"\nchosen: from layer {m}, setting {tau:.4f}\n")
for name, sc in out["scores"].items():
    for split in ("familiar", "development", "test"):
        r = sc[split]
        print(f"  {name:28s} {split:11s} agree {100 * r['agree']:5.1f}% ({r['disagree']:3d} disagree), {r['layers']:5.2f} layers, "
              f"{r['heads']:5.2f} checks, predicted {r['predicted_x']:.2f}x")
