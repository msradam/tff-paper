"""Exit rules on top of the trained exit heads, from the per-layer answers saved by exit_heads.py.

Every rule is causal (it decides at layer l from layers 1..l only). Each rule's settings are tuned on the familiar split
to hit a target agreement, then the same settings are scored on the held-out split, so nothing is tuned on held-out data.
The learned gate is fit on the train split.

Run from this directory:
    uv run --project ext/kev --extra mlx python gate_rules.py
For another model's run, point EXIT_OUT at its folder (it reads and writes there; any number of layers):
    EXIT_OUT=results/a100/kev-4b uv run --project ext/kev --extra mlx python gate_rules.py
The sims named in ANY_SIZE follow EXIT_OUT the same way; the other sims stop if it is set.
SPLIT scores the same familiar-tuned settings on another new-task split (test_new after the freeze) in place of the development
split, and writes gate_rules_{SPLIT}.json, leaving gate_rules.json as it is:
    SPLIT=test_new uv run --project ext/kev --extra mlx python gate_rules.py
"""
import itertools, json, math, os, sys

import numpy as np
import torch

from pathlib import Path

OUT = Path(os.environ.get("EXIT_OUT") or Path(__file__).parent / "results")
# The sims that read and write under OUT and take the layer count from the data (hpc/adapt.sbatch runs them). The others
# still read results/ (Kev-0.8B) and assume 24 layers, so with EXIT_OUT set they would mix two models: they stop here.
ANY_SIZE = {"retune_deepen", "matched", "h3_quickfix_all", "h3_refit", "h3_hindsight", "equal_depth", "sparse_gate", "h4_head_adapt", "h4_baselines",
            "h4_pooled_leftout", "dev_intervals", "pick_strict", "disagreement_split", "target_sensitivity", "attention_checks",
            "equal_latency", "same_criterion", "sparse_example", "sparse_simple", "unseen_gate", "placement", "replicates",
            "every_head_min_layer", "quickfix_sparse", "sparse_refits"}
MAIN = Path(getattr(sys.modules["__main__"], "__file__", ""))
if os.environ.get("EXIT_OUT") and "sims" in MAIN.parts and MAIN.stem not in ANY_SIZE:
    raise SystemExit(f"sims/{MAIN.name} reads results/ (Kev-0.8B) directly and cannot follow EXIT_OUT; unset it")
# The new-task split the sims and analyses score. "heldout" is the development split (the default). "test_new" is the test split,
# scored once at the freeze by `exit_heads.py --score test_new FILE`. "devcheck" is the development questions scored under a new
# name, to try the wiring before any test file. For any other value the scripts' result files carry the suffix _{SPLIT}, so a dry
# run or a test run can never replace a development result.
SPLIT = os.environ.get("SPLIT", "heldout")
SPLIT_FILE = {"heldout": "development", "devcheck": "development", "test_new": "test"}
assert SPLIT in SPLIT_FILE, f"SPLIT must be one of {list(SPLIT_FILE)}, not {SPLIT!r}"
TAG = "" if SPLIT == "heldout" else f"_{SPLIT}"
NEW_FILE = f"ext/kev/evals/v4/transfer-v4/{SPLIT_FILE[SPLIT]}.jsonl"
T_GRID = (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999)
TAUS = tuple(round(float(tau), 3) for tau in np.linspace(0.5, 0.995, 34))          # the learned gate's cutoffs


def binary_entropy(p):
    """Entropy of a two-option answer with top probability p, in bits (so already divided by log K = log 2)."""
    q = np.clip(1 - np.asarray(p, np.float64), 1e-12, 1)
    return -(q * np.log2(q) + (1 - q) * np.log2(1 - q))


# The entropy rule's cutoffs: the threshold rule's own cutoffs, as two-option entropies, so the two grids match
E_GRID = tuple(float(np.float32(binary_entropy(np.float32(t)))) for t in T_GRID)


def entropy(probs, K, top):
    """Entropy / log K per (question, layer): [Q, L], from every option's probability [sum K, L] as gate_ladder computes it.
    Two-option questions use `top` instead, which fixes both probabilities and is stored in float32 (`probs` is float16, and
    its rounding would move a few exits away from the threshold rule's at matching cutoffs)."""
    from gate_ladder import shape_inputs
    ent = shape_inputs(probs.astype(np.float32), K)[..., 1]
    two = K == 2
    ent[two] = binary_entropy(np.clip(top[two], 0.5, 1))
    return ent


def load(split, method="trained"):
    """Per-layer answers and top probabilities [Q, L] for a split: "train", "familiar" or "heldout" (the new tasks) from
    exit_heads_preds.npz, or NAME for a split scored at the freeze with `exit_heads.py --score NAME` (trained heads only).
    Gold labels and task names sit next to them in the same files: `{split}_gold` and `heldout_src`, or `gold` and `src`."""
    scored = OUT / f"exit_heads_{split}.npz"
    if scored.exists():
        z = np.load(scored)
        return z["arg"], z["top"]
    z = np.load(OUT / "exit_heads_preds.npz")
    return z[f"{split}_{method}_arg"], z[f"{split}_{method}_top"]


def new_labels():
    """(task, gold answer) of each question of the new-task split SPLIT, in the order load(SPLIT) returns them."""
    z = np.load(OUT / "exit_heads_preds.npz") if SPLIT == "heldout" else np.load(OUT / f"exit_heads_{SPLIT}.npz")
    return (z["heldout_src"], z["heldout_gold"]) if SPLIT == "heldout" else (z["src"], z["gold"])


def new_rows():
    """The new-task split's file, one row per question, in the order exit_heads.py scores them."""
    return [{**r, "questions": {k: q}} for r in map(json.loads, open(NEW_FILE)) for k, q in r["questions"].items()]


def run_length(arg):
    """[Q, L] -> number of consecutive layers ending at l whose answer equals layer l's."""
    run = np.ones_like(arg)
    for l in range(1, arg.shape[1]):
        run[:, l] = np.where(arg[:, l] == arg[:, l - 1], run[:, l - 1] + 1, 1)
    return run


def exits(arg, fire):
    """Exit at the first layer where `fire` is true (the last layer always fires) -> (exit index, agrees) per question."""
    fire = fire.copy(); fire[:, -1] = True
    ex = fire.argmax(1)
    return ex, arg[np.arange(len(arg)), ex] == arg[:, -1]


def point(arg, fire):
    """-> (mean depth, agreement)."""
    ex, ok = exits(arg, fire)
    return float(((ex + 1) / arg.shape[1]).mean()), float(ok.mean())


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired boolean vectors -> (a-only, b-only, p)."""
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n = n01 + n10
    return n01, n10, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)


def features(arg, top):
    """Per (question, layer) causal features for the learned gate: [Q, L, F]."""
    Q, L = arg.shape
    run = np.minimum(run_length(arg), 8) / 8
    prev = lambda x, k: np.concatenate([np.repeat(x[:, :1], k, 1), x[:, :-k]], 1)
    same1 = (arg == prev(arg, 1)).astype(float); same2 = (arg == prev(arg, 2)).astype(float)
    best_so_far = np.maximum.accumulate(top, 1)
    onehot = np.broadcast_to(np.eye(L), (Q, L, L))
    cols = [top, prev(top, 1), prev(top, 2), same1, same2, run, best_so_far, top * same1]
    return np.concatenate([np.stack(cols, -1), onehot], -1).astype(np.float32)


def fit_gate(arg, top, epochs=300):
    """Logistic regression predicting 'this layer already agrees with the final layer'."""
    X = torch.from_numpy(features(arg, top)[:, :-1].reshape(-1, len(features(arg[:1], top[:1])[0, 0])))
    y = torch.from_numpy((arg[:, :-1] == arg[:, -1:]).reshape(-1).astype(np.float32))
    lin = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    for _ in range(epochs):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(X).squeeze(-1), y)
        opt.zero_grad(); loss.backward(); opt.step()
    gate = lambda a, t: torch.sigmoid(lin(torch.from_numpy(features(a, t)))).squeeze(-1).detach().numpy()
    gate.lin = lin                                                      # exit_timing.py runs the same weights live
    return gate


def rules(arg, top, gate=None, ent=None):
    """{(family, setting): fire matrix} for every rule setting. `ent` (from entropy()) adds the entropy rule; main() leaves
    it out, so gate_rules.json and the scripts that read it keep their families (entropy_cutoffs.py reports it)."""
    L = arg.shape[1]
    layer = np.arange(1, L + 1)[None]
    run = run_length(arg)
    mins = range(1, L - 3)                                              # minimum exit layer: 1 to 20 of 24
    out = {("fixed", l): np.broadcast_to(layer == l, arg.shape) for l in range(1, L)}
    for t, m in itertools.product(T_GRID, mins):
        out[("threshold", (t, m))] = (top >= t) & (layer >= m)
    for k, m in itertools.product(range(1, 7), mins):
        out[("patience", (k, m))] = (run >= k + 1) & (layer >= m)
    for k, t, m in itertools.product(range(1, 4), (0.9, 0.95, 0.99), mins):
        out[("patience+threshold", (k, t, m))] = (run >= k + 1) & (top >= t) & (layer >= m)
    if ent is not None:
        for c, m in itertools.product(E_GRID, mins):
            out[("entropy", (c, m))] = (ent <= c) & (layer >= m)
    if gate is not None:
        g = gate(arg, top)
        for tau, name in zip(np.linspace(0.5, 0.995, 34), TAUS):
            out[("learned", name)] = g >= tau
    return out


def tuned(fam, held, target):
    """Per family: the setting with the lowest familiar depth reaching `target` familiar agreement, scored held out."""
    best = {}
    for key, (d, a) in fam.items():
        if a >= target and (key[0] not in best or d < best[key[0]][1][0]):
            best[key[0]] = (key[1], (d, a))
    return {f: {"setting": s, "familiar": fa, "heldout": held[(f, s)]} for f, (s, fa) in best.items()}


def path(family, L, min_layer=None):
    """One family's settings as a single list from strictest to loosest, with the minimum exit layer held at `min_layer`
    (fixed layer and the learned gate have none)."""
    if family == "fixed": return list(range(L - 1, 0, -1))
    if family == "threshold": return [(t, min_layer) for t in sorted(T_GRID, reverse=True)]
    if family == "entropy": return [(c, min_layer) for c in sorted(E_GRID)]
    if family == "patience": return [(k, min_layer) for k in range(6, 0, -1)]
    if family == "learned": return sorted(TAUS, reverse=True)
    raise ValueError(f"no single path for {family}")


def walk(settings, passes):
    """The loosest setting reached walking `settings` from the strict end, stopping at the first that fails `passes`.
    None means even the strictest fails, so the rule never exits early."""
    chosen = None
    for s in settings:
        if not passes(s): break
        chosen = s
    return chosen


def crc_passes(disagreeing, n, alpha=0.01):
    """Conformal risk control with a 0/1 loss on n exchangeable units: (disagreeing + 1) / (n + 1) <= alpha."""
    return (disagreeing + 1) / (n + 1) <= alpha + 1e-12


def worst_task_disagreements(ok, group, task):
    """The largest number of question groups with a disagreement inside any one task."""
    return max(len(set(group[(task == t) & ~ok])) for t in np.unique(task))


def frontier(points, depth):
    """Per family: best held-out agreement at mean depth <= `depth` (optimistic: chosen on held-out)."""
    out = {}
    for (f, _), (d, a) in points.items():
        if d <= depth + 1e-9: out[f] = max(out.get(f, 0.0), a)
    return out


def self_check():
    arg = np.array([[0, 1, 1, 1], [2, 2, 0, 0]])
    assert run_length(arg).tolist() == [[1, 1, 2, 3], [1, 2, 1, 2]]
    assert point(arg, np.array([[0, 1, 0, 0], [1, 0, 0, 0]], bool)) == ((2 / 4 + 1 / 4) / 2, 0.5)
    for L in (24, 32):
        assert features(np.zeros((2, L), int), np.full((2, L), 0.5)).shape == (2, L, 8 + L)
        assert ("fixed", L - 1) in rules(np.zeros((2, L), int), np.full((2, L), 0.5))
    assert mcnemar(np.array([1, 1, 0], bool), np.array([0, 0, 0], bool))[:2] == (2, 0)
    assert crc_passes(3, 433) and not crc_passes(4, 433) and crc_passes(1, 264) and not crc_passes(2, 264)
    assert walk([3, 2, 1], lambda s: s >= 2) == 2 and walk([3, 2, 1], lambda s: s != 3) is None
    assert worst_task_disagreements(np.array([0, 0, 0, 1], bool), np.array(["a", "a", "b", "c"]), np.array([1, 1, 1, 2])) == 2
    two = np.array([[0.5, 0.9, 0.99]], np.float32)
    assert [(binary_entropy(two).astype(np.float32) <= c).tolist() for c in E_GRID] == [(two >= t).tolist() for t in T_GRID]


def main():
    self_check()
    torch.manual_seed(0)
    gate = fit_gate(*load("train"))
    names = {"familiar": "familiar", "heldout": SPLIT}          # what is scored as "held out"; the tuning stays on familiar
    fires = {s: rules(*load(n), gate) for s, n in names.items()}
    pts = {s: {k: point(load(n)[0], fire) for k, fire in fires[s].items()} for s, n in names.items()}
    if TAG: print(f"held out = split {SPLIT}")
    report = {}
    for target in (0.98, 0.99):
        report[f"tuned_familiar_{target}"] = tuned(pts["familiar"], pts["heldout"], target)
        print(f"\nTuned on familiar to reach {target:.0%} agreement, then scored held out:")
        print(f"  {'rule':20s} {'setting':22s} {'familiar depth/agree':22s} held-out depth/agree")
        for f, r in sorted(report[f"tuned_familiar_{target}"].items(), key=lambda kv: kv[1]["heldout"][0]):
            print(f"  {f:20s} {str(r['setting']):22s} {r['familiar'][0]:.3f} / {r['familiar'][1]:.3f}        "
                  f"{r['heldout'][0]:.3f} / {r['heldout'][1]:.3f}")
    t = report["tuned_familiar_0.99"]
    missing = [f for f in ("learned", "fixed") if f not in t]
    if missing:   # a rule that never reached 99% on familiar has no tuned setting to compare
        print(f"\nHeld out, learned vs fixed: skipped, {' and '.join(missing)} never reached 99% agreement on familiar")
    else:
        ok = {f: exits(load(SPLIT)[0], fires["heldout"][(f, t[f]["setting"])])[1] for f in ("learned", "fixed")}
        report["mcnemar_learned_vs_fixed_0.99"] = dict(zip(("learned_only", "fixed_only", "p"), mcnemar(ok["learned"], ok["fixed"])))
        print("\nHeld out, learned vs fixed (both tuned to 99% on familiar):", report["mcnemar_learned_vs_fixed_0.99"])
    for depth in (0.6, 2 / 3, 0.75):
        report[f"heldout_frontier_{depth:.3f}"] = frontier(pts["heldout"], depth)
        print(f"\nOptimistic (chosen on held-out): best held-out agreement at mean depth <= {depth:.3f}: "
              + ", ".join(f"{f} {a:.3f}" for f, a in sorted(report[f"heldout_frontier_{depth:.3f}"].items(), key=lambda kv: -kv[1])))
    (OUT / f"gate_rules{TAG}.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
