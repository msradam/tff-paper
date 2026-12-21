"""The rules compared at equal milliseconds, and the cost model checked against every timed row (#38).

The cost model is sparse_gate.py's: a request's time is (layers run) x (cost of a layer) + (heads run) x (cost of a check),
with both costs taken as sparse_gate.costs() takes them from the size's main timing runs (exit_timing_a100_r?.json): a layer
is the full pass as one CUDA graph over L, and a check is the default gate's time beyond its layers, per read.

Part 1. Every timed row of those files (segment graphs, pipelined and blocking, new and familiar examples) predicted from the
depth and reads it recorded, against its measured mean time. A layer costs more on the longer familiar requests (the
full pass takes longer there), so each split's rows use that split's own full pass over L; the check's cost is the same. Heads run equal reads, except for the gate read only after the
attention layers, whose head still runs after every layer it passes (depth x L heads). Eager rows are left out: issued one
kernel at a time the pass is limited by the host, not by layers and heads (Section 6.3). The pipelined loop also issues one
stretch past the exit, which the model does not count.

Part 2. Each rule swept along one list of settings on the new-task development examples (gate_rules.path; the threshold,
entropy and patience rules at their default minimum layer), each setting's agreement and predicted time per request:
    fixed layer l      l layers, 1 head
    threshold, entropy exit layers, a head at each layer from the minimum layer to the exit
    patience           exit layers, a head at each layer from (minimum layer - patience) to the exit, as exit_timing_torch.py
    learned gate       exit layers, a head at every layer to the exit (equal_depth.py's fine grid)
    sparse gate        its exit layer, a head at each of its layers to the exit (sparse_gate.json, its setting swept on the
                       fine grid)
At the default fixed layer's and the default threshold rule's predicted times, the gate and the sparse gate are mixed between
two neighbouring settings to that time (entropy_cutoffs.at_depth with time in place of depth) and compared with the rule in
agreement: the paired difference, with a 98% interval with whole tasks resampled (by_task, as in equal_depth.py) and one
with groups resampled within each task. Designed after the timing results were seen: exploratory, no verdict here. The sparse
gate at the threshold rule's time is the fifth declared comparison; sims/dev_intervals.py scores it and gives its verdict.

Run from smoke/, once per size, after sims/sparse_gate.py (it fits the gate, seed 0, as gate_rules.py does):
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev python sims/equal_latency.py > results/a100/kev-4b/equal_latency.out
Writes equal_latency.json in that folder; paper/figures/tab_costmodel.py and latency_agreement.py read it.
"""
import glob, json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec
from exit_heads import splits

B, LEVEL = 10_000, 0.98
FINE = np.round(np.arange(0.9995, 0.5, -0.0005), 4)                         # equal_depth.py's grid, strict to loose
MODES = (" | pipelined | graphs", " | blocking | graphs")


def costs(L, default):
    """-> (ms per layer, ms per check, full pass ms, files), as sparse_gate.costs() computes them."""
    files = sorted(glob.glob(str(g.OUT / "exit_timing_a100_r[0-9].json")))
    full, check = [], []
    for f in files:
        h = json.loads(open(f).read())["splits"]["heldout"]
        gate = h[f"learned ({default}) | pipelined | graphs"]
        full.append(h["full | pipelined | graphs"]["mean_ms"])
        check.append((gate["mean_ms"] - gate["depth"] * full[-1]) / gate["syncs"])
    return float(np.mean(full)) / L, float(np.mean(check)), float(np.mean(full)), [f.split("/")[-1] for f in files]


def timed_rows(L, c_layer, c_check):
    """Part 1 -> {split: {row: measured and predicted ms}}, each the mean over the run files that hold it. Most rows are in
    the main runs; a row timed only in a later run (exit_timing_a100_<name>_r?.json) has its time scaled by the main runs'
    full pass over the full pass timed beside it, as paper/figures/latency_agreement.py scales it."""
    acc, main = {}, sorted(glob.glob(str(g.OUT / "exit_timing_a100_r[0-9].json")))
    later = [f for f in sorted(glob.glob(str(g.OUT / "exit_timing_a100_*_r[0-9].json"))) if f not in main]
    base = {s: np.mean([json.loads(open(f).read())["splits"][s]["full | pipelined | graphs"]["mean_ms"] for f in main]) for s in ("heldout", "familiar")}
    for group in (main, later):
        seen = {s: set(rows) for s, rows in acc.items()}
        for f in group:
            for split, h in json.loads(open(f).read())["splits"].items():
                scale = 1.0 if group is main else base[split] / h["full | pipelined | graphs"]["mean_ms"]
                for name, r in h.items():
                    if not (isinstance(r, dict) and name.endswith(MODES)) or name in seen.get(split, ()):
                        continue
                    heads = r["depth"] * L if name.startswith("learned@attn") else (0 if name.startswith("full |") else r["syncs"])
                    a = acc.setdefault(split, {}).setdefault(name, {"ms": [], "depth": [], "reads": [], "heads": []})
                    for k, v in (("ms", r["mean_ms"] * scale), ("depth", r["depth"]), ("reads", r["syncs"]), ("heads", heads)):
                        a[k].append(v)
    out = {}
    for split, rows in acc.items():
        out[split] = {}
        for name, a in rows.items():
            m = {k: float(np.mean(v)) for k, v in a.items()}
            layer_ms = base[split] / L                                       # this split's own layer: familiar requests are longer
            pred = m["depth"] * L * layer_ms + m["heads"] * c_check
            out[split][name] = {"measured_ms": m["ms"], "predicted_ms": pred, "error_pct": 100 * (pred - m["ms"]) / m["ms"],
                                "depth": m["depth"], "reads": m["reads"], "heads": m["heads"], "runs": len(a["ms"])}
            if name.startswith("learned@attn"):
                out[split][name]["predicted_ms_heads_as_reads"] = m["depth"] * L * layer_ms + m["reads"] * c_check
        out[split]["layer_ms"] = float(base[split] / L)
    return out


def by_task(d, src, level=LEVEL, seed=0):
    """equal_depth.by_task: the mean of d in points, its interval with whole tasks resampled -> [lo, hi]."""
    rng = np.random.default_rng(seed); T = np.unique(src)
    s, n = (np.array([f(d[src == t]) for t in T], float) for f in (np.sum, len))
    pick = rng.integers(0, len(T), (B, len(T)))
    return np.percentile(100 * s[pick].sum(1) / n[pick].sum(1), [50 * (1 - level), 100 - 50 * (1 - level)]).tolist()


def within_tasks(d, src, grp, level=LEVEL, seed=0):
    """equal_depth.interval: [mean, lo, hi] in points, question groups resampled within each task."""
    rng = np.random.default_rng(seed); S, N = np.zeros(B), np.zeros(B)
    for t in np.unique(src):
        m = src == t; _, gi = np.unique(grp[m], return_inverse=True)
        s, n = np.bincount(gi, weights=d[m]), np.bincount(gi).astype(float)
        pick = rng.integers(0, len(s), (B, len(s))); S += s[pick].sum(1); N += n[pick].sum(1)
    lo, hi = np.percentile(100 * S / N, [50 * (1 - level), 100 - 50 * (1 - level)])
    return [float(100 * d.mean()), float(lo), float(hi)]


def sweep(exits_of, settings, c_layer, c_check):
    """settings strict to loose; exits_of(s) -> (agrees, exit layer, heads) per request -> per-setting arrays."""
    ok, layer, heads = zip(*(exits_of(s) for s in settings))
    ok, layer, heads = (np.array(x, float) for x in (ok, layer, heads))
    return {"settings": list(settings), "ok": ok, "layer": layer, "time": layer * c_layer + heads * c_check}


def self_check():
    s = sweep(lambda t: (np.array([True, False]), np.array([t, 8]), np.array([1, 1])), [6, 4], 1.0, 0.5)
    assert np.allclose(s["time"].mean(1), [7.5, 6.5]) and s["ok"].shape == (2, 2)
    assert np.allclose(ec.at_depth(s["time"], s["ok"], 7.0), [1.0, 0.0])


def main():
    self_check()
    saved = json.loads((g.OUT / "gate_rules.json").read_text())["tuned_familiar_0.99"]
    ent = json.loads((g.OUT / "entropy_cutoffs.json").read_text())["entropy"]["settings"]["entropy"]
    sp = json.loads((g.OUT / "sparse_gate.json").read_text())
    default = saved["learned"]["setting"]
    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    d = ec.load("heldout")
    d["grp"] = np.array([str(r["_meta"]["group_id"]) for r in splits()["heldout"]])
    arg, top, src, grp = d["arg"], d["top"], d["src"], d["grp"]
    Q, L = arg.shape
    c_layer, c_check, full, files = costs(L, default)
    assert np.isclose(c_layer, sp["costs"]["layer_ms"]) and np.isclose(c_check, sp["costs"]["head_and_read_ms"]), "not sparse_gate.py's costs"
    out = {"layers": L, "files": files, "full_ms": full, "layer_ms": c_layer, "check_ms": c_check, "check_in_layers": c_check / c_layer,
           "level": LEVEL, "timed": timed_rows(L, c_layer, c_check)}
    errs = [abs(r["error_pct"]) for s in out["timed"].values() for n, r in s.items() if n.endswith(MODES[0]) and not n.startswith("full |")]
    out["pipelined_abs_error_pct"] = {"mean": float(np.mean(errs)), "max": float(np.max(errs))}

    # --------------------------------------------------------------------------------------------- part 2: every rule swept
    layer = np.arange(1, L + 1)[None]
    idx = np.arange(Q)
    score = gate(arg, top)
    cols = [l - 1 for l in sp["heads"]] + [L - 1]
    lin = torch.nn.Linear(8 + len(cols), 1)
    with torch.no_grad():
        lin.weight[0] = torch.tensor(sp["weights"]); lin.bias[0] = sp["bias"]
    sa, st = arg[:, cols], top[:, cols]
    sscore = torch.sigmoid(lin(torch.from_numpy(g.features(sa, st)))).squeeze(-1).detach().numpy()

    def plain(fire, first):                                                   # a head at each layer from `first` to the exit
        ex, ok = g.exits(arg, fire)
        return ok, ex + 1, np.maximum(ex + 2 - first, 1)

    def sparse(t):
        ex, ok = g.exits(sa, sscore >= t)
        return ok, np.array(cols)[ex] + 1, ex + 1

    t_m, e_m, (p_k, p_m) = saved["threshold"]["setting"][1], ent["min_layer"], saved["patience"]["setting"]
    run = g.run_length(arg)
    S = {"fixed": sweep(lambda l: (arg[:, l - 1] == arg[:, -1], np.full(Q, l), np.ones(Q)), g.path("fixed", L), c_layer, c_check),
         "threshold": sweep(lambda s: plain((top >= s[0]) & (layer >= s[1]), s[1]), g.path("threshold", L, t_m), c_layer, c_check),
         "entropy": sweep(lambda s: plain((d["ent"] <= s[0]) & (layer >= s[1]), s[1]), g.path("entropy", L, e_m), c_layer, c_check),
         "patience": sweep(lambda s: plain((run >= s[0] + 1) & (layer >= s[1]), max(1, s[1] - s[0])), g.path("patience", L, p_m), c_layer, c_check),
         "learned": sweep(lambda t: plain(score >= t, 1), FINE, c_layer, c_check),
         "sparse gate": sweep(sparse, FINE, c_layer, c_check)}
    out["curves"] = {f: {"settings": [json.loads(json.dumps(x, default=float)) for x in s["settings"]],
                         "predicted_ms": s["time"].mean(1).tolist(), "speedup": (full / s["time"].mean(1)).tolist(),
                         "agree": s["ok"].mean(1).tolist(), "depth": (s["layer"].mean(1) / L).tolist()} for f, s in S.items()}
    # the default settings' own predicted times and agreement
    pos = lambda f, s: next(i for i, x in enumerate(S[f]["settings"]) if json.loads(json.dumps(x, default=float)) == json.loads(json.dumps(s, default=float)))
    anchors = {"fixed": pos("fixed", saved["fixed"]["setting"]), "threshold": pos("threshold", saved["threshold"]["setting"])}
    sp_i = int(np.argmin(np.abs(FINE - sp["setting"])))
    out["defaults"] = {f: {"setting": S[f]["settings"][i], "predicted_ms": float(S[f]["time"][i].mean()), "agree": float(S[f]["ok"][i].mean())}
                       for f, i in anchors.items()}
    out["defaults"]["sparse gate"] = {"setting": float(FINE[sp_i]), "predicted_ms": float(S["sparse gate"]["time"][sp_i].mean()),
                                      "agree": float(S["sparse gate"]["ok"][sp_i].mean())}
    assert abs(out["defaults"]["sparse gate"]["agree"] - sp["new"]["agree"]) < 1e-9, "the sparse gate is not sparse_gate.json's"
    assert np.isclose(out["defaults"]["sparse gate"]["predicted_ms"], sp["new"]["predicted_ms"]), "sparse gate time differs"
    out["equal_time"] = {}
    for at, i in anchors.items():
        t_ref, ok_ref = S[at]["time"][i].mean(), S[at]["ok"][i]
        res = {"predicted_ms": float(t_ref), "speedup": float(full / t_ref), "agree": float(ok_ref.mean())}
        for f in ("learned", "sparse gate"):
            mix = ec.at_depth(S[f]["time"], S[f]["ok"], t_ref)
            if mix is None:
                res[f] = None; continue
            dep = ec.at_depth(S[f]["time"], S[f]["layer"] / L, t_ref)
            diff = mix - ok_ref
            res[f] = {"agree": float(mix.mean()), "depth": float(dep.mean()), "minus_rule_tasks_resampled": [100 * diff.mean()] + by_task(diff, src),
                      "minus_rule_groups_resampled": within_tasks(diff, src, grp)}
        out["equal_time"][at] = res
    (g.OUT / "equal_latency.json").write_text(json.dumps(out, indent=1, default=float))

    print(f"{L} layers; from {len(files)} main timing files: full pass {full:.2f} ms, a layer {c_layer:.3f} ms, a check {c_check:.4f} ms "
          f"({c_check / c_layer:.2f} layers)\n")
    print("Part 1, predicted (layers x layer + heads x check) against measured, segment graphs; error in percent:")
    for split, rows in out["timed"].items():
        print(f"  {split}: a layer {rows['layer_ms']:.3f} ms")
        for n, r in rows.items():
            if n == "layer_ms": continue
            extra = f"   heads counted as reads: {r['predicted_ms_heads_as_reads']:.2f}" if "predicted_ms_heads_as_reads" in r else ""
            print(f"    {n:46s} depth {100 * r['depth']:5.1f} heads {r['heads']:5.2f} | measured {r['measured_ms']:6.2f} predicted "
                  f"{r['predicted_ms']:6.2f} {r['error_pct']:+5.1f}%{extra}")
    e = out["pipelined_abs_error_pct"]
    print(f"  pipelined rows, both splits: mean |error| {e['mean']:.1f}%, largest {e['max']:.1f}%")
    print("\nPart 2, new tasks: each default rule's predicted time, and the gates mixed to it (difference in points, "
          f"{LEVEL:.1%} intervals, tasks resampled / groups resampled):")
    for f, r in out["defaults"].items():
        print(f"  {f:12s} default {str(r['setting']):12s} {r['predicted_ms']:.2f} ms ({full / r['predicted_ms']:.2f}x), agreement {100 * r['agree']:.1f}%")
    for at, res in out["equal_time"].items():
        print(f"  at the {at} rule's time, {res['predicted_ms']:.2f} ms ({res['speedup']:.2f}x), {at} {100 * res['agree']:.1f}%:")
        for f in ("learned", "sparse gate"):
            r = res[f]
            if r is None:
                print(f"    {f:12s} cannot run that fast"); continue
            a, b = r["minus_rule_tasks_resampled"], r["minus_rule_groups_resampled"]
            print(f"    {f:12s} {100 * r['agree']:5.1f}% at depth {100 * r['depth']:4.1f}: {a[0]:+6.2f} [{a[1]:+.2f}, {a[2]:+.2f}] / [{b[1]:+.2f}, {b[2]:+.2f}]")


if __name__ == "__main__":
    main()
