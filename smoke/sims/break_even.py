"""Where checking after every layer would beat checking rarely: the two gates at the same agreement, and the cost of a
check at which their predicted times are equal.

Table 1's rows cannot be set against each other for this: at one setting the every-head gate runs fewer layers on
Kev-4B only because it disagrees more. Here the every-head gate is read off its dense sweep (agreement_depth.json,
new-task development examples) at the shallowest setting that agrees at least as often as the sparse gate does there,
and again at the shallowest that reaches 99%. A request costs its layers plus its checks times c, a check in layers
(the cost model of sparse_gate.py), so the two gates cost the same at
    c* = (layers_sparse - layers_every) / (checks_every - checks_sparse),
and the every-head gate is the faster one below it. No c* above zero means the sparse gate runs no more layers, and
wins at any cost of a check.

Beside c* the script puts every check cost that has been timed: the 24-kernel head and the merged head (the full pass
with a check after every layer where a run has it, else the every-head gate's time beyond its layers per read), the
read alone from the profile, and, once those runs exist, the head left out of the graphs (exit_timing_torch.py
--no-head 1) and each batch size (exit_timing_batched.py --rules "full,full + checks,learned").

The matched settings are found on the new-task development examples, in hindsight: they place the comparison and pick
nothing. Both sparse gates are compared, the standard one and the one tuned with tasks left out (unseen_gate.json, whose
checks per request are read back from its predicted time). A sparse gate keeps the heads it was searched with at the 24-kernel cost; a search at a lower cost would
add heads and can only move c* down. Reads saved results only, all three sizes:
    python sims/break_even.py > results/a100/break_even.out        # from smoke/; writes results/a100/break_even.json
"""
import json
from pathlib import Path

A100 = Path(__file__).resolve().parents[1] / "results" / "a100"
SIZES = ("kev-0.8b", "kev-4b", "kev-9b")


def matched(dense, target, L):
    """The shallowest setting of the dense sweep that agrees at least `target` on the new tasks -> (setting, layers, agreement)."""
    s, d, a = min((r[:3] for r in dense if r[2] >= target), key=lambda r: r[1])
    return s, d * L, a


def break_even(Ls, Ks, Le):
    """c* for a sparse gate of Ls layers and Ks checks against an every-head gate of Le layers and as many checks; None if the sparse gate runs no more layers."""
    return (Ls - Le) / (Le - Ks) if Ls > Le else None


def check_in_layers(rows, L, tail=""):
    """A check over a layer from one split's timed rows, pipelined CUDA graphs; `tail` picks the rows with that suffix."""
    get = lambda name: rows.get(f"{name} | pipelined | graphs{tail}")
    full, checks = get("full"), get("full + checks")
    if not full: return None
    layer = full["mean_ms"] / L
    if checks: return (checks["mean_ms"] - full["mean_ms"]) / (L - 1) / layer   # a read after each of the other L - 1 layers
    gate = next((v for k, v in rows.items() if k.startswith("learned (") and k.endswith(f"| pipelined | graphs{tail}")), None)
    return gate and (gate["mean_ms"] - gate["depth"] * full["mean_ms"]) / gate["syncs"] / layer


def timed_costs(d, L):
    """{regime: c}: every check cost the saved runs of one size give."""
    load = lambda name: json.loads((d / name).read_text()) if (d / name).exists() else None
    split = lambda rep: next(iter(rep["splits"].values()))
    out, prof = {}, load("exit_timing_a100_profile.json")
    for label, name, tail in (("24-kernel head", "exit_timing_a100_test_r1.json", ""), ("merged head", "exit_timing_a100_test_merged_r1.json", ""),
                              ("no head", "exit_timing_a100_nohead_r1.json", ", no head")):
        rep = load(name)
        if rep: out[label] = check_in_layers(split(rep), L, tail)
    if prof and "no head" not in out:                                # until it is timed: the blocking read alone, over a layer of the one-graph pass
        out["read alone (profile)"] = prof["profile"]["round_trip_us"]["tolist"] / 1000 / (prof["profile"]["graph_full_ms"] / L)
    for f in sorted(f for f in d.glob("exit_timing_batched*_r1.json") if "mixed" not in f.name):   # batches of like length, the first run
        for B, info in json.loads(f.read_text())["batch_sizes"].items():
            full, checks = (info["rows"].get(f"{n} | wait | graphs") for n in ("full", "full + checks"))
            if full and checks: out[f"batch of {B}"] = (checks["ms_per_batch"] - full["ms_per_batch"]) / (L - 1) / (full["ms_per_batch"] / L)
    return {k: v for k, v in out.items() if v is not None}


def demo():
    assert matched([[0.9, 0.5, 0.97], [0.95, 0.6, 0.99], [0.99, 0.8, 0.995]], 0.99, 10) == (0.95, 6.0, 0.99)
    assert break_even(20, 2, 18) == 2 / 16 and break_even(20, 2, 20.5) is None
    rows = {"full | pipelined | graphs": {"mean_ms": 10.0}, "full + checks | pipelined | graphs": {"mean_ms": 14.5}}
    assert abs(check_in_layers(rows, 10) - 0.5) < 1e-9            # 9 more reads for 4.5 ms, a layer is 1 ms
    gate = {"full | pipelined | graphs": {"mean_ms": 10.0}, "learned (0.98) | pipelined | graphs": {"mean_ms": 8.0, "depth": 0.6, "syncs": 8}}
    assert abs(check_in_layers(gate, 10) - 0.25) < 1e-9


if __name__ == "__main__":
    demo()
    out = {}
    for tag in SIZES:
        d = A100 / tag
        sg, ad, un = (json.loads((d / f).read_text()) for f in ("sparse_gate.json", "agreement_depth.json", "unseen_gate.json"))
        L, left = ad["layers"], un["rules"]["learned"]["new"]
        left["heads"] = (left["predicted_ms"] - left["depth"] * L * un["costs"]["layer_ms"]) / un["costs"]["head_and_read_ms"]   # its checks, from its predicted time
        costs = timed_costs(d, L)
        out[tag] = {"check_in_layers": costs, "gates": {}}
        print(f"{tag}: a check in layers: " + ", ".join(f"{c:.3f} {regime}" for regime, c in costs.items()))
        for name, new in (("sparse gate", sg["new"]), ("sparse gate, tasks left out", left)):
            Ls, Ks = new["depth"] * L, new["heads"]
            res = out[tag]["gates"][name] = {"layers": Ls, "checks": Ks, "agree": new["agree"], "disagree": new["disagree"], "every_head": {}}
            print(f"  {name}: {Ls:.1f} layers, {Ks:.1f} checks, {new['disagree']} disagree ({new['agree']:.2%})")
            for label, target in (("the same agreement", new["agree"]), ("99%", 0.99)):
                s, Le, a = matched(ad["learned_dense"], target, L)
                c = break_even(Ls, Ks, Le)
                faster = [regime for regime, x in costs.items() if c is not None and x < c]
                res["every_head"][label] = {"setting": s, "layers": Le, "agree": a, "break_even": c, "every_head_faster_with": faster}
                print(f"    every-head gate at {label}: setting {s:.4f}, {Le:.1f} layers, {a:.2%}; " +
                      ("no break-even, the sparse gate runs no more layers" if c is None else
                       f"break-even at a check of {c:.3f} layers; every-head gate faster with: {', '.join(faster) or 'nothing timed'}"))
    (A100 / "break_even.json").write_text(json.dumps(out, indent=1))
