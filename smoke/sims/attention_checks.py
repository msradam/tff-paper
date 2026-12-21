"""Checks only after the attention layers (#36).

Kev's base repeats three Gated DeltaNet layers and one full-attention layer, so the attention layers are 4, 8, 12, ... (1-based;
exit_heads.py's full_attn, exit_timing_torch.py's attention_layers). Two questions, offline, on the development splits:

1. Does agreement with the full model jump right after an attention layer? The jump at layer l is the share of examples whose
   head agrees at l minus the share at l - 1. We compare the mean jump at attention layers with the mean at the other layers
   (layer 1 has no jump and the last layer is the full model, so both are left out), with a 95% bootstrap interval over
   question groups resampled within each task, as entropy_cutoffs.py does.
2. What does checking only there cost? Each rule of Table 1 is allowed to exit only at the attention layers (and the last
   layer, which always ends the pass). "same setting" keeps the every-layer rule's default setting, which is what
   exit_timing_torch.py times as threshold@attn and learned@attn; "retuned" picks the shallowest setting that reaches 99%
   familiar agreement with the restriction in place, as gate_rules.tuned does for every rule. Reads are the host's decisions
   per request: the allowed layers up to and including the exit. The threshold rule needs a head only where it reads; the
   gate and patience read earlier layers' heads, so their heads still run after every layer and only the reads fall.
Exploratory: designed after seeing development results, so intervals and no verdict.

Run from smoke/, once per size (it fits the gate, seed 0, as gate_rules.py does):
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev python sims/attention_checks.py > results/a100/kev-4b/attention_checks.out
SPLIT=test_new scores the test split and writes attention_checks_test_new.json.
Writes attention_checks.json in that folder; paper/figures/attention_layers.py draws the figure from it.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec
from exit_heads import splits

RULES = ("learned", "entropy", "patience", "threshold", "fixed")
B, LEVEL = 10_000, 0.95


def attention_layers(L):
    """1-based full-attention layers of an L-layer Qwen3.5 base, the last included (exit_heads.py's full_attn plus L)."""
    return list(range(4, L + 1, 4))


def jump_gap(agree, attn):
    """agree [Q, L] bool -> per question: mean jump over attention layers minus mean jump over the other layers, 2..L-1."""
    L = agree.shape[1]
    jump = np.diff(agree.astype(float), axis=1)                             # [Q, L-1]: jump at layer l is column l - 2
    at = np.array([l in attn for l in range(2, L)])                           # layers 2..L-1
    jump = jump[:, :L - 2]
    return jump[:, at].mean(1) - jump[:, ~at].mean(1), jump[:, at].mean(1), jump[:, ~at].mean(1)


def reads(ex, allowed, L):
    """Host decisions per request: allowed layers (1-based) before the last up to and including the exit layer. The last
    layer gives the full model's answer and needs no decision, as exit_timing_torch.py counts them ("5 reads in place of 23")."""
    allowed = np.array(sorted(l for l in allowed if l < L))
    return float(np.searchsorted(allowed, ex + 1, side="right").mean())


def self_check():
    agree = np.array([[0, 0, 0, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1]], bool)    # L = 8, attention layers 4 and 8
    d, a, o = jump_gap(agree, [4, 8])
    assert np.allclose(a, [1, 0]) and np.allclose(o, [0, 0.2]) and np.allclose(d, [1, -0.2])
    assert reads(np.array([3, 7]), [4, 8], 8) == 1.0 and reads(np.array([7]), [2, 4, 6, 8], 8) == 3
    assert attention_layers(24) == [4, 8, 12, 16, 20, 24] and attention_layers(32)[-1] == 32


def main():
    self_check()
    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    D = {"familiar": ec.load("familiar"), "heldout": ec.load(g.SPLIT)}    # "heldout": the new-task split SPLIT
    named = splits()
    if g.SPLIT != "heldout": named["heldout"] = g.new_rows()
    for s, rows in named.items():
        if s in D:
            assert [next(iter(r["questions"].values())).get("src", "?") for r in rows] == D[s]["src"].tolist(), s
            D[s]["grp"] = np.array([str(r["_meta"]["group_id"]) for r in rows])
    held, fam = D["heldout"], D["familiar"]
    L = held["arg"].shape[1]
    attn = attention_layers(L)
    mask = np.zeros(L, bool); mask[[l - 1 for l in attn]] = True              # the last layer is in attn: it always fires
    saved = json.loads((g.OUT / "gate_rules.json").read_text())["tuned_familiar_0.99"]
    ent = json.loads((g.OUT / "entropy_cutoffs.json").read_text())["entropy"]["settings"]["entropy"]
    default = {f: saved[f]["setting"] for f in ("learned", "patience", "threshold", "fixed")}
    default["entropy"] = [ent["entropy_over_log_k"], ent["min_layer"]]
    out = {"layers": L, "attention_layers": attn, "level": LEVEL}

    # ---------------------------------------------------------------- 1. agreement by layer and the jump at attention layers
    out["by_layer"], out["jump"] = {}, {}
    for s, d in (("familiar", fam), ("new", held)):
        agree = d["arg"] == d["arg"][:, -1:]
        out["by_layer"][s] = {"agree": agree.mean(0).tolist(), "accuracy": (d["arg"] == d["gold"][:, None]).mean(0).tolist()}
        diff, at, other = jump_gap(agree, attn)
        out["jump"][s] = {"attention": float(100 * at.mean()), "other": float(100 * other.mean()),
                          "difference": [100 * x for x in ec.interval(diff, d["src"], d["grp"])]}
    # ------------------------------------------------------------------------------ 2. every rule read only at those layers
    fires = {s: g.rules(d["arg"], d["top"], gate, d["ent"]) for s, d in D.items()}
    layer = np.arange(1, L + 1)[None]
    for s, d in D.items():                                                    # the fixed layer read only at attention layers:
        for l in range(1, L):                                                 # it exits at the first one at or past its layer
            fires[s][("fixed@attn", l)] = np.broadcast_to(layer >= l, d["arg"].shape)
    keyed = lambda f, s: (f, tuple(s) if isinstance(s, list) else s)
    pts = {s: {k: g.point(D[s]["arg"], f & mask) for k, f in fires[s].items() if k[0] != "fixed"} for s in fires}
    retuned = g.tuned(pts["familiar"], pts["heldout"], 0.99)
    retuned["fixed"] = retuned.pop("fixed@attn")
    fam_of = lambda f: "fixed@attn" if f == "fixed" else f
    out["rules"] = {}
    for f in RULES:
        row = {}
        every = fires["heldout"][keyed(f, default[f])]
        first = default[f][1] if f in ("threshold", "entropy", "patience") else 1
        for name, setting, fire, allowed in (
                ("every layer", default[f], every, range(first, L + 1)),
                ("same setting", default[f], fires["heldout"][keyed(fam_of(f), default[f])] & mask, [l for l in attn if l >= first] + [L]),
                ("retuned", retuned[f]["setting"] if f in retuned else None, None, None)):
            if name == "retuned":
                if setting is None:
                    row[name] = None; continue
                fire = fires["heldout"][keyed(fam_of(f), setting)] & mask
                first_r = setting[1] if f in ("threshold", "entropy", "patience") else 1
                allowed = [l for l in attn if l >= first_r] + [L]
            if f == "fixed":
                allowed = [setting if name == "every layer" else min(l for l in attn if l >= setting)] if setting is not None else [L]
            ex, ok = g.exits(held["arg"], fire)
            fex, fok = g.exits(fam["arg"], fires["familiar"][keyed(f, setting)] if name == "every layer"
                               else fires["familiar"][keyed(fam_of(f), setting)] & mask)
            row[name] = {"setting": setting, "agree": ec.interval(ok.astype(float), held["src"], held["grp"]),
                         "accuracy": float((held["arg"][np.arange(len(ex)), ex] == held["gold"]).mean()),
                         "depth": float(((ex + 1) / L).mean()), "reads": reads(ex, allowed, L),
                         "familiar_agree": float(fok.mean()), "familiar_depth": float(((fex + 1) / L).mean()),
                         "never_exits": bool((ex == L - 1).all()), "_ok": ok}
        if f != "entropy" and g.SPLIT == "heldout":                            # the every-layer row is the saved default
            assert np.allclose([row["every layer"]["depth"], row["every layer"]["agree"][0]], saved[f]["heldout"], atol=1e-9), f
        out["rules"][f] = row
    # ----------------------------- 3. is the attention-only gate more than a stricter gate? the every-layer gate at equal depth
    # The every-layer gate on the fine grid of equal_depth.py, mixed between two neighbouring settings until its new-task depth
    # equals the attention-only gate's (entropy_cutoffs.at_depth); the paired difference in agreement, with its interval.
    score = gate(held["arg"], held["top"])
    FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                     # strict to loose
    runs = [g.exits(held["arg"], score >= t) for t in FINE]
    depth_all = np.array([(ex + 1) / L for ex, _ in runs]); ok_all = np.array([ok for _, ok in runs], float)
    out["gate_equal_depth"] = {}
    for name in ("same setting", "retuned"):
        r = out["rules"]["learned"][name]
        if r is None or r["never_exits"]:
            continue
        mix = ec.at_depth(depth_all, ok_all, r["depth"])
        out["gate_equal_depth"][name] = {"depth": r["depth"], "every_layer_agree": float(mix.mean()),
                                         "attention_minus_every": [100 * x for x in ec.interval(r["_ok"] - mix, held["src"], held["grp"])]}
    for row in out["rules"].values():
        for r in row.values():
            if r: r.pop("_ok")
    (g.OUT / f"attention_checks{g.TAG}.json").write_text(json.dumps(out, indent=1, default=float))

    print(f"{L} layers, attention layers {attn}; {len(fam['arg'])} familiar and {len(held['arg'])} new-task examples\n")
    print("Mean jump in agreement with the full model at a layer, in points (layers 2 to L-1):")
    for s, j in out["jump"].items():
        d = j["difference"]
        print(f"  {s:9s} after an attention layer {j['attention']:+.2f}, after another layer {j['other']:+.2f}; "
              f"difference {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] ({LEVEL:.0%})")
    print("\nAgreement on new tasks by layer (attention layers marked *):")
    print("  " + " ".join(f"{l}{'*' if l in attn else ''}:{100 * a:.0f}" for l, a in enumerate(out["by_layer"]["new"]["agree"], 1)))
    print(f"\nEach rule read only after the attention layers, on the new tasks: agreement ({LEVEL:.0%} interval), accuracy, depth, reads per request")
    for f, row in out["rules"].items():
        for name, r in row.items():
            if r is None or r["never_exits"]:
                print(f"  {f:9s} {name:12s} never exits early"); continue
            a = r["agree"]
            print(f"  {f:9s} {name:12s} {str(r['setting']):28s} agree {a[0] * 100:5.1f} [{a[1] * 100:5.1f}, {a[2] * 100:5.1f}]  acc {100 * r['accuracy']:5.1f}  "
                  f"depth {100 * r['depth']:5.1f}  reads {r['reads']:5.2f}  | familiar {100 * r['familiar_agree']:5.1f} at {100 * r['familiar_depth']:5.1f}")

    print("\nThe attention-only gate against the every-layer gate at the same new-task depth (fine grid), in points:")
    for name, r in out["gate_equal_depth"].items():
        d = r["attention_minus_every"]
        print(f"  {name:12s} depth {100 * r['depth']:.1f}: every-layer gate {100 * r['every_layer_agree']:.1f}%, "
              f"attention-only minus every-layer {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] ({LEVEL:.0%})")


if __name__ == "__main__":
    main()
