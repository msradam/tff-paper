"""Does choosing the check layers matter, and how wide are the intervals on the few-check rules' new-task counts?

1. Placement. sims/sparse_gate.py picks the sparse gate's k head layers by predicted familiar time. Here the same gate is fit
   on other sets of k layers: evenly spaced, the last k before the final layer, evenly spaced over the second half, the
   full-attention layers (their own count), and RANDOM random sets of k layers (seed 0). Every set gets the sparse gate's
   own treatment: the gate is fit on the training examples for those layers (seed 0) and its setting is the loosest on the
   0.0005 grid at which no familiar example disagrees. A set with no such setting never exits early. Each set is scored on
   the familiar examples and on both new-task splits: disagreements, and predicted time from the costs in sparse_gate.json.
   The chosen set is refit here too, and must give sparse_gate.json's setting and development count.
2. Intervals. For the frozen few-check rules (sparse_gate.json, sparse_simple.json, unseen_gate.json) the agreement on each
   new-task split with entropy_cutoffs.interval's bootstrap (question groups resampled within each task), and the share of
   resamples at or above 99%.

This was added after the test split was scored: it changes no setting, and it is an after-the-fact check.
Run from smoke/, once per size, where the test file is (it reads each question's group from it); CPU only, about a minute:
    EXIT_OUT=results/a100/kev-4b hpc/run.sh python sims/placement.py > results/a100/kev-4b/placement.out
Writes placement.json.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec

RANDOM = 200
torch.set_num_threads(2)
FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                         # strict to loose, as in sparse_gate.py
sg = json.loads((g.OUT / "sparse_gate.json").read_text())
C_LAYER, C_CHECK, FULL = (sg["costs"][k] for k in ("layer_ms", "head_and_read_ms", "full_pass_ms"))
tr, fam = g.load("train"), g.load("familiar")
L = tr[0].shape[1]
FILES = {"heldout": "development", "test_new": "test"}
NEW = {s: ec.load(s) for s in FILES if s == "heldout" or (g.OUT / f"exit_heads_{s}.npz").exists()}
for s, d in NEW.items():                                                    # one group per question, in the order the answers were saved
    rows = [(r["_meta"]["group_id"], q["src"]) for r in map(json.loads, open(f"ext/kev/evals/v4/transfer-v4/{FILES[s]}.jsonl")) for q in r["questions"].values()]
    assert [t for _, t in rows] == d["src"].tolist(), s
    d["grp"] = np.array([str(gid) for gid, _ in rows])


def outcome(arg, fire_cols, cols):
    """Exit at the first of `cols` that fires (the last layer always does) -> (agrees, exit layer, heads run) per example."""
    f = fire_cols.copy(); f[:, -1] = True
    ex = f.argmax(1)
    layer = np.array(cols)[ex] + 1
    return arg[np.arange(len(arg)), layer - 1] == arg[:, -1], layer, ex + 1


def summary(ok, layer, heads):
    ms = float((layer * C_LAYER + heads * C_CHECK).mean())
    return {"disagree": int((~ok).sum()), "agree": float(ok.mean()), "depth": float(layer.mean() / L), "heads": float(heads.mean()),
            "predicted_ms": ms, "speedup": FULL / ms}


def place(S):
    """The sparse gate's recipe on the head layers S -> its setting and scores, or a setting of None if it can never exit."""
    cols = [l - 1 for l in sorted(S)] + [L - 1]
    torch.manual_seed(0)
    gate = g.fit_gate(tr[0][:, cols], tr[1][:, cols])
    pf = gate(fam[0][:, cols], fam[1][:, cols])
    tau = g.walk(FINE, lambda t: (~outcome(fam[0], pf >= t, cols)[0]).sum() == 0)
    out = {"heads": sorted(int(l) for l in S), "setting": None if tau is None else float(tau)}
    if tau is None: return out
    out["familiar"] = summary(*outcome(fam[0], pf >= tau, cols))
    for s, d in NEW.items(): out[s] = summary(*outcome(d["arg"], gate(d["arg"][:, cols], d["top"][:, cols]) >= tau, cols))
    return out


k = len(sg["heads"])
att = [l for l in range(4, L, 4)]                                           # every fourth layer is full attention
named = {"chosen by predicted time": sg["heads"],
         "evenly spaced": sorted(set(int(round(x)) for x in np.linspace(0, L, k + 2)[1:-1])),
         "evenly spaced, second half": sorted(set(int(round(x)) for x in np.linspace(L / 2, L, k + 2)[1:-1])),
         "last k layers": list(range(L - k, L)),
         "full-attention layers": att}
res = {n: place(S) for n, S in named.items()}
c = res["chosen by predicted time"]
assert c["setting"] == sg["setting"] and c["heldout"]["disagree"] == sg["new"]["disagree"], (c["setting"], sg["setting"], c["heldout"]["disagree"], sg["new"]["disagree"])
rng = np.random.default_rng(0)
rand = [place(sorted(rng.choice(np.arange(1, L), k, replace=False).tolist())) for _ in range(RANDOM)]
valid = [r for r in rand if r["setting"] is not None]


def fire_of(rule, d, kind):
    cols = [x - 1 for x in rule["heads"]] + [L - 1]
    if kind == "gate":
        X = g.features(d["arg"][:, cols], d["top"][:, cols])
        f = 1 / (1 + np.exp(-(X @ np.array(rule["weights"], np.float32) + rule["bias"]))) >= rule["setting"]
    elif kind == "threshold": f = d["top"][:, cols] >= rule["setting"]
    else: f = d["ent"][:, cols] <= rule["setting"]
    return outcome(d["arg"], f, cols)[0]


frozen = {"sparse gate": (sg, "gate")}
if (g.OUT / "sparse_simple.json").exists():
    ss = json.loads((g.OUT / "sparse_simple.json").read_text())
    frozen |= {n: (ss[n], n.split(",")[0]) for n in ("threshold, gate's heads", "entropy, gate's heads") if n in ss}
if (g.OUT / "unseen_gate.json").exists(): frozen["gate, unseen-task tuning"] = (json.loads((g.OUT / "unseen_gate.json").read_text())["rules"]["learned"], "gate")
B = 10000
intervals = {}
for n, (rule, kind) in frozen.items():
    for s, d in NEW.items():
        ok = fire_of(rule, d, kind).astype(float)
        mean, lo, hi = ec.interval(ok, d["src"], d["grp"])
        r2 = np.random.default_rng(0); S, N = np.zeros(B), np.zeros(B)      # the same resampling, to count the resamples at or above 99%
        for t in np.unique(d["src"]):
            m = d["src"] == t
            _, gi = np.unique(d["grp"][m], return_inverse=True)
            sm, cnt = np.bincount(gi, weights=ok[m]), np.bincount(gi).astype(float)
            pick = r2.integers(0, len(sm), (B, len(sm)))
            S += sm[pick].sum(1); N += cnt[pick].sum(1)
        intervals[f"{n} | {s}"] = {"disagree": int(len(ok) - ok.sum()), "agree": mean, "interval": [lo, hi], "share_of_resamples_at_99": float((S / N >= 0.99).mean())}

(g.OUT / "placement.json").write_text(json.dumps({"k": k, "costs": sg["costs"], "named": res, "random": rand, "intervals": intervals}, indent=1))
splits_ = list(NEW)
print(f"{g.OUT.name}: {L} layers, k = {k} checks; a layer {C_LAYER:.3f} ms, a check {C_CHECK:.3f} ms, the full pass {FULL:.2f} ms\n")
print(f"  {'placement':30s} {'layers':28s} {'setting':>8s} {'familiar x':>10s} " + " ".join(f"{s + ' x':>11s} {'changed':>7s}" for s in splits_))
for n, r in res.items():
    if r["setting"] is None: print(f"  {n:30s} {str(r['heads']):28s} {'none':>8s}   never exits early"); continue
    print(f"  {n:30s} {str(r['heads']):28s} {r['setting']:8.4f} {r['familiar']['speedup']:10.2f} " + " ".join(f"{r[s]['speedup']:11.2f} {r[s]['disagree']:7d}" for s in splits_))
print(f"\n  {RANDOM} random sets of {k} layers: {len(valid)} have a setting with no familiar disagreement")
if valid:
    for s in ["familiar"] + splits_:
        x = np.array([r[s]["speedup"] for r in valid]); dd = np.array([r[s]["disagree"] for r in valid])
        print(f"    {s:10s} speedup min {x.min():.2f}, median {np.median(x):.2f}, max {x.max():.2f}; changed median {np.median(dd):.0f}, range {dd.min()} to {dd.max()}; "
              f"faster than the chosen set: {int((x > c[s]['speedup']).sum())} of {RANDOM}; at least as fast and no more changed: {int(((x >= c[s]['speedup']) & (dd <= c[s]['disagree'])).sum())}")
print("\n  frozen few-check rules, agreement with its 95% interval (question groups resampled within each task)")
for n, v in intervals.items():
    print(f"    {n:40s} {v['disagree']:3d} changed, {100 * v['agree']:.2f}% ({100 * v['interval'][0]:.2f} to {100 * v['interval'][1]:.2f}), {100 * v['share_of_resamples_at_99']:.0f}% of resamples at or above 99%")
