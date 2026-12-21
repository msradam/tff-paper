"""A learned gate that reads only a few exit heads. On the A100 an exit head costs about half a layer on Kev-0.8B, and the
gate in gate_rules.py needs one after every layer, so it runs no faster than the full pass. Here the head layers are chosen
on the familiar examples to minimize predicted time, as Apparate drops exits that cost more than they save, and the gate
is refit on those heads alone: the same eight inputs, computed over the chosen layers in order.

For a set of head layers S the gate is fit on the training examples; its setting is the loosest on a grid of step 0.0005
before the first familiar example that disagrees (the looser 99% target overfits S: see `--budget`). Predicted time is
layers run times the cost of a layer plus heads run times the cost of a head and its read, both from the size's timing
runs. S grows greedily, one layer at a time, while the predicted familiar time falls. This rule and its criterion were
designed after the new-task development results were seen.

Run from smoke/, once per size; it fits gates (seed 0) and reads the development splits, and writes sparse_gate.json
(the heads, the weights and the setting, which exit_timing_torch.py times) and prints the same numbers:
    EXIT_OUT=results/a100/kev-4b hpc/run.sh python sims/sparse_gate.py > results/a100/kev-4b/sparse_gate.out
    ... --timing results/timing_check/kev-4b/exit_timing_a100_small.json    # costs from another timing file
    ... --budget 4                                                           # allow 4 familiar disagreements (the 99% target)
    ... --timing "results/a100/kev-4b/exit_timing_a100_devcheck_merged_r[0-9].json" --split devcheck --out sparse_gate_merged.json
                                                                             # the search again at the merged head's cheaper check; sparse_gate.json stays
    ... --check-ms 0.02 --out sparse_gate_read_only.json                     # a what-if: the search if a check cost only its read
"""
import argparse, glob, json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec
from exit_heads import splits

ap = argparse.ArgumentParser()
ap.add_argument("--timing", default=str(g.OUT / "exit_timing_a100_r[0-9].json"), help="timing files to take the costs from")
ap.add_argument("--budget", type=int, default=0, help="familiar examples that may disagree at the chosen setting")
ap.add_argument("--split", default="heldout", help="the name the timing files give the development requests (devcheck in a hpc/timing.sbatch merged run)")
ap.add_argument("--out", default="sparse_gate.json", help="the file to write in EXIT_OUT; exit_timing_torch.py times the default")
ap.add_argument("--check-ms", type=float, help="search at this cost of a head with its read, in ms, in place of the timed one (a what-if: about 0.02 is the read alone)")
args = ap.parse_args()
FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                         # strict to loose
tr, fam, new = g.load("train"), g.load("familiar"), g.load("heldout")
L = tr[0].shape[1]
rows = splits()["heldout"]
src, grp = np.array([next(iter(r["questions"].values())).get("src", "?") for r in rows]), np.array([str(r["_meta"]["group_id"]) for r in rows])
gold = np.load(g.OUT / "exit_heads_preds.npz")["heldout_gold"]
DEFAULT = json.loads((g.OUT / "gate_rules.json").read_text())["tuned_familiar_0.99"]["learned"]["setting"]   # names the gate's timing row


def costs():
    """-> (ms per layer, ms per head with its read, ms of the full pass as one CUDA graph), means over the timing files."""
    files = sorted(glob.glob(args.timing))
    if not files: raise SystemExit(f"no timing files match {args.timing}: time this size first, or pass --timing")
    full, check = [], []
    for f in files:
        h = json.loads(open(f).read())["splits"][args.split]
        gate = h[f"learned ({DEFAULT}) | pipelined | graphs"]
        full.append(h["full | pipelined | graphs"]["mean_ms"])
        check.append((gate["mean_ms"] - gate["depth"] * full[-1]) / gate["syncs"])
    return float(np.mean(full)) / L, float(np.mean(check)), float(np.mean(full)), files


C_LAYER, C_CHECK, FULL, FILES = costs()
TIMED_CHECK = C_CHECK
if args.check_ms is not None: C_CHECK = args.check_ms


def fit(S):
    """The gate over the heads at layers S (and the last layer, which always answers) -> (gate, the columns it reads)."""
    cols = [l - 1 for l in sorted(S)] + [L - 1]
    torch.manual_seed(0)
    return g.fit_gate(tr[0][:, cols], tr[1][:, cols]), cols


def run(gate, cols, split, tau):
    """-> (agrees, exit layer, heads run) per example."""
    arg, top = split[0][:, cols], split[1][:, cols]
    ex, ok = g.exits(arg, gate(arg, top) >= tau)
    return ok, np.array(cols)[ex] + 1, ex + 1


def setting(gate, cols):
    return g.walk(FINE, lambda t: (~run(gate, cols, fam, t)[0]).sum() <= args.budget)


def score(gate, cols, tau, split):
    ok, layer, heads = run(gate, cols, split, tau)
    return {"agree": float(ok.mean()), "disagree": int((~ok).sum()), "depth": float(layer.mean() / L), "heads": float(heads.mean()),
            "predicted_ms": float((layer * C_LAYER + heads * C_CHECK).mean())}


S, best, trace = [], None, []
while True:
    cand = []
    for l in range(1, L):
        if l in S: continue
        gate, cols = fit(S + [l]); tau = setting(gate, cols)
        if tau is not None: cand.append((score(gate, cols, tau, fam)["predicted_ms"], l))
    if not cand or (best is not None and min(cand)[0] >= best - 1e-4): break
    best, l = min(cand); S.append(l); trace.append({"added": l, "familiar_predicted_ms": best})
if not S: raise SystemExit("no head layer has a setting within the familiar budget")
gate, cols = fit(S); tau = float(setting(gate, cols))
ok, layer, heads = run(gate, cols, new, tau)
dense = fit(range(1, L)); dense_tau = float(setting(*dense))
out = {"heads": sorted(S), "setting": tau, "weights": gate.lin.weight.detach()[0].tolist(), "bias": gate.lin.bias.item(),
       "familiar_budget": args.budget, "costs": {"layer_ms": C_LAYER, "head_and_read_ms": C_CHECK, "head_and_read_ms_timed": TIMED_CHECK, "full_pass_ms": FULL, "from": FILES},
       "search": trace, "familiar": score(gate, cols, tau, fam),
       "new": score(gate, cols, tau, new) | {"agree_interval": ec.interval(ok.astype(float), src, grp)[1:],
                                             "accuracy": float((new[0][np.arange(len(ok)), layer - 1] == gold).mean())},
       "every_head_same_criterion": {"setting": dense_tau, "new": score(*dense, dense_tau, new), "familiar": score(*dense, dense_tau, fam)}}
(g.OUT / args.out).write_text(json.dumps(out, indent=1))
n, d = out["new"], out["every_head_same_criterion"]
print(f"costs from {len(FILES)} timing file(s): a layer {C_LAYER:.3f} ms, a head with its read {C_CHECK:.3f} ms ({C_CHECK / C_LAYER:.2f} layers"
      f"{'' if args.check_ms is None else f'; set by --check-ms, timed at {TIMED_CHECK:.3f} ms'}), "
      f"the full pass {FULL:.2f} ms; at most {args.budget} familiar disagreement(s)\n")
for t in trace: print(f"  added layer {t['added']:2d}: predicted familiar time {t['familiar_predicted_ms']:.3f} ms")
print(f"\nsparse gate: heads at {sorted(S)}, setting {tau}")
for name, r in (("familiar", out["familiar"]), ("new tasks", n)):
    print(f"  {name:10s} agree {100 * r['agree']:.2f}% ({r['disagree']} disagree), depth {100 * r['depth']:.1f}%, {r['heads']:.2f} heads, "
          f"predicted {r['predicted_ms']:.2f} ms = {FULL / r['predicted_ms']:.2f}x the full pass")
print(f"  new tasks  95% interval {100 * n['agree_interval'][0]:.2f} to {100 * n['agree_interval'][1]:.2f}, accuracy {100 * n['accuracy']:.1f}%")
print(f"every head, same criterion: setting {d['setting']}")
for name in ("familiar", "new"):
    r = d[name]
    print(f"  {name:10s} agree {100 * r['agree']:.2f}% ({r['disagree']} disagree), depth {100 * r['depth']:.1f}%, {r['heads']:.2f} heads, "
          f"predicted {r['predicted_ms']:.2f} ms = {FULL / r['predicted_ms']:.2f}x the full pass")
