"""Time per request against agreement on the new tasks, at three model sizes, from the A100 timing runs
(smoke/results/a100/<size>/exit_timing_a100*_r?.json: each configuration's mean over the runs that hold it), with each
rule's predicted curve from the cost model (smoke/results/a100/<size>/equal_latency.json, from sims/equal_latency.py).
Draws latency_agreement.pdf/.png, prints every row, and writes the rows of the paper's two timing tables to
tab_time.tex (body), and tab_time_all.tex and tab_time_familiar.tex (appendix). Reads results only.
    uv run --project smoke/ext/kev --extra mlx python paper/figures/latency_agreement.py
It also writes the agreement tables (tab_transfer, tab_transfer_all, tab_q3, tab_sparse, tab_sparse_simple) and Figure 1 from
freeze.py's dev_scores.json. At the freeze, SCORES=test reads test_scores.json in its place: agreement, depth and accuracy
then come from the test split in black. The body's Tables 1 and 3 and Figure 1 take their speeds from the test-split
timing runs (exit_timing_a100_test*_r?.json), in black; the appendix tables keep the development split's, in blue.
tab_batch.tex is the batched runs on the third machine (cluster/exit_timing_batched_r?.json).
"""
import json, os, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RES, HERE = Path(__file__).resolve().parents[2] / "smoke" / "results" / "a100", Path(__file__).parent
SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
KEV, FULL = "full, Kev serving | blocking", "full | blocking | graphs"


def load(tag, split="heldout", main=r"exit_timing_a100_r\d\.json"):
    """-> {configuration: {mean_ms, agree_vs_full, depth, syncs, x_full}} averaged over runs, and the number of run files.
    The main runs (exit_timing_a100_r?.json) give most rows. A configuration timed only in a later run (other gate
    settings, the sparse gate) is taken from there, with its time scaled by the full pass of the main runs over the full
    pass timed beside it, so every row's time and speedup refer to one full pass."""
    # Left out: devcheck and zero (later checks, in no table), merged (another exit head) and cached (100 requests), quoted in the text only.
    files = [f for f in sorted((RES / tag).glob("exit_timing_a100*_r[0-9].json"))
             if not re.search("devcheck|zero|merged|cached", f.name) and split in json.loads(f.read_text())["splits"]]
    main = [f for f in files if re.fullmatch(main, f.name)]
    rows, base = defaultdict(lambda: defaultdict(list)), None
    for group in (main, [f for f in files if f not in main]):
        seen = set(rows)
        for f in group:
            h = json.loads(f.read_text())["splits"][split]
            z = np.load(f.with_suffix(".npz")) if f.with_suffix(".npz").exists() else {}   # the per-request file, not in git: exact mean reads
            for name, r in h.items():
                if isinstance(r, dict) and name not in seen:
                    for k in ("agree_vs_full", "depth"): rows[name][k].append(r[k])
                    key = f"{split}/{name.replace(' | ', '/')}/reads"   # the json rounds reads to 2 digits, so 15.749 would print as 15.8
                    rows[name]["syncs"].append(z[key].mean() if key in z else r["syncs"])
                    rows[name]["x_full"].append(h[FULL]["mean_ms"] / r["mean_ms"])
                    rows[name]["x_idle"].append(h[FULL]["idle_mean_ms"] / r["idle_mean_ms"])   # until the GPU is idle: counts a pipelined loop's wasted stretch
        if base is None and group: base = sum(json.loads(f.read_text())["splits"][split][FULL]["mean_ms"] for f in group) / len(group)
    out = {n: {k: sum(v) / len(v) for k, v in r.items()} | {"runs": len(r["x_full"])} for n, r in rows.items()}
    for r in out.values(): r["mean_ms"] = base / r["x_full"]
    return out, len(files)


def few_checks(tag, rule, run="few"):
    """A rule with few checks as timed ("few-check threshold on own heads", or run="unseen" for the rules tuned on unseen tasks),
    over its three runs on the second machine: the speedup over the full pass timed beside it, and the timed loop's agreement."""
    runs = [json.loads(f.read_text())["splits"]["heldout"] for f in sorted((RES / tag / "second_machine").glob(f"exit_timing_a100_{run}_r[0-9].json"))]
    assert len(runs) == 3, f"{tag}: {len(runs)} {run} runs"
    rows = [(h, next(r for n, r in h.items() if n.startswith(f"{rule} ("))) for h in runs]
    return {"x_full": sum(h[FULL]["mean_ms"] / r["mean_ms"] for h, r in rows) / 3, "agree_vs_full": sum(r["agree_vs_full"] for _, r in rows) / 3,
            "mean_ms": sum(r["mean_ms"] for _, r in rows) / 3, "disagree": [round((1 - r["agree_vs_full"]) * h["n"]) for h, r in rows]}


def pick(rows, family, tail):
    """The one configuration of `family` (e.g. "learned", or "learned (0.995)") that ends with `tail`."""
    hit = [n for n in rows if (n.startswith(family + " (") or n.startswith(family + " |")) and n.endswith(tail)]
    return rows[hit[0]] if len(hit) == 1 else None


def default_gate(rows):
    """The gate's default setting: the one that also has an attention-only row."""
    return next(re.search(r"\((.*?)\)", n).group(1) for n in rows if n.startswith("learned@attn"))


data = {tag: load(tag) for tag in SIZES if (RES / tag).glob("exit_timing_a100*_r[0-9].json") and load(tag)[1]}
TEST = {tag: load(tag, "test_new", r"exit_timing_a100_test_r\d\.json")[0] for tag in data}   # the 764 new-task test requests, first machine


def trow(tag, prefix, how="blocking"):
    """The one test-split configuration whose name starts with `prefix`, with its disagreements among the 764 requests."""
    hit = [r for n, r in TEST[tag].items() if n.startswith(prefix) and n.endswith(f"| {how} | graphs")]
    assert len(hit) == 1 and hit[0]["runs"] == 3, (tag, prefix, len(hit))
    return hit[0] | {"disagree": round(764 * (1 - hit[0]["agree_vs_full"]))}
tx = lambda tag, prefix, how="blocking": trow(tag, prefix, how)["x_full"]


TABLE = [("Kev's serving pass", lambda R, g: R.get(KEV)), ("Eager full pass", lambda R, g: R.get("full | blocking")),
         ("Full pass, one CUDA graph", lambda R, g: R.get(FULL)),
         ("Fixed layer", lambda R, g: pick(R, "fixed", "| blocking | graphs")),
         # Rules with few checks are reported blocking: as fast to the answer as pipelined, and no stretch is wasted.
         ("Threshold", lambda R, g: pick(R, "threshold", "| blocking | graphs")),
         ("Threshold, pipelined", lambda R, g: pick(R, "threshold", "| pipelined | graphs")),
         ("Threshold, attention-only reads", lambda R, g: pick(R, "threshold@attn", "| blocking | graphs")),
         ("Full pass with every head and read", lambda R, g: R.get("full + checks | pipelined | graphs")),
         ("Gate, eager, pipelined", lambda R, g: pick(R, f"learned ({g})", "| pipelined")),
         ("Gate, blocking", lambda R, g: pick(R, f"learned ({g})", "| blocking | graphs")),
         ("Gate, pipelined", lambda R, g: pick(R, f"learned ({g})", "| pipelined | graphs")),
         ("Gate, attention-only reads", lambda R, g: pick(R, "learned@attn", "| pipelined | graphs")),
         ("Gate at the fixed layer's depth", lambda R, g: next((pick(R, f"learned ({x})", "| pipelined | graphs") for x in ("0.9855", "0.9945")
                                                                 if pick(R, f"learned ({x})", "| pipelined | graphs")), None)),
         ("Gate, strict setting", lambda R, g: pick(R, "learned (0.995)", "| pipelined | graphs")),
         ("Sparse gate", lambda R, g: pick(R, "sparse gate", "| blocking | graphs")),
         ("Sparse gate, pipelined", lambda R, g: pick(R, "sparse gate", "| pipelined | graphs"))]
for tag, (R, n) in data.items():
    print(f"\n{SIZES[tag]}: {n} run files; new tasks; ms, x our full graph pass (within each run), agreement, depth, host reads")
    g = default_gate(R)
    for name, get in TABLE:
        r = get(R, g)
        print(f"  {name:34s} " + ("not timed" if r is None else f"{r['mean_ms']:7.2f} {r['x_full']:5.2f}x "
                                  f"{100 * r['agree_vs_full']:6.1f} {100 * r['depth']:6.1f} {r['syncs']:6.2f}  idle {r['x_idle']:5.2f}x  ({r['runs']} runs)"))

# The two tables' rows. A cell with no timing run yet is \tbd.
BODY = ["Kev's serving pass", "Full pass, one CUDA graph", "Fixed layer", "Threshold",
        "Gate, pipelined", "Gate, strict setting", "Sparse gate"]
LABEL = {"Gate, pipelined": "Every-head gate, pipelined", "Gate at the fixed layer's depth": "Every-head gate, fixed layer's depth",
         "Gate, strict setting": "Every-head gate, strict setting", "Gate, blocking": "Every-head gate, blocking",
         "Gate, eager, pipelined": "Every-head gate, eager loop", "Gate, attention-only reads": "Every-head gate, attention-only reads",
         "Sparse gate": "Sparse gate"}
P = lambda x: "\\pilot{" + x + "}"
SCORES = os.environ.get("SCORES", "dev"); assert SCORES in ("dev", "test"), SCORES
A = P if SCORES == "dev" else (lambda x: x)                         # agreement, depth and accuracy: blue until they are test numbers
J = lambda tag, f: json.loads((RES / tag / f).read_text())
S = lambda tag, name: J(tag, f"{SCORES}_scores.json")["new"][name]  # one frozen setting on the new tasks


def cells(name, cols, data=data, P=P):
    out = []
    for tag in SIZES:
        r = dict(TABLE)[name](data[tag][0], default_gate(data[tag][0])) if tag in data else None
        out += ["\\tbd"] * len(cols) if r is None else [P(f"{(100 if k in ('agree_vs_full', 'depth') else 1) * r[k]:{fmt}}") for k, fmt in cols]
    return f"    {LABEL.get(name, name)} & " + " & ".join(out) + " \\\\\n"


(HERE / "tab_time.tex").write_text("".join(cells(n, [("mean_ms", ".2f"), ("x_full", ".2f"), ("agree_vs_full", ".1f")], {t: (TEST[t], 0) for t in TEST}, str) for n in BODY).replace("serving pass", "serving pass, no cached state").replace("Fixed layer", "Fixed layer, default").replace("Threshold", "Threshold, default").replace("gate, pipelined", "gate, default").replace("gate, strict setting", "gate, strict").replace("Sparse gate", "Sparse gate, zero disagreement") + "    \\bottomrule\n")   # the rule sits here: LaTeX rejects it right after an \\input
(HERE / "tab_time_all.tex").write_text("".join(cells(n, [("mean_ms", ".2f"), ("x_full", ".2f"), ("agree_vs_full", ".1f"), ("depth", ".1f"), ("syncs", ".1f")]) for n, _ in TABLE) + "    \\bottomrule\n")
fam = {tag: load(tag, "familiar") for tag in data}
(HERE / "tab_time_familiar.tex").write_text("".join(cells(n, [("mean_ms", ".2f"), ("x_full", ".2f"), ("agree_vs_full", ".1f"), ("depth", ".1f")], fam)
                                                    for n, _ in TABLE if not n.startswith("Sparse gate") or any(dict(TABLE)[n](fam[t][0], None) for t in fam)) + "    \\bottomrule\n")

# The sparse gate's appendix table, from sims/sparse_gate.py's sparse_gate.json: one row for it and one for the every-head
# gate under the same criterion, per size. The measured speedup is the timing row's, where one exists.
rows = []
for tag in SIZES:
    f = RES / tag / "sparse_gate.json"
    if not f.exists(): continue
    sp = json.loads(f.read_text()); full = sp["costs"]["full_pass_ms"]
    timed = dict(TABLE)["Sparse gate"](data[tag][0], None) if tag in data else None
    for label, heads, r, t in ((SIZES[tag] + ", sparse gate", ", ".join(map(str, sp["heads"])), sp, timed),
                               ("\\quad every head", "all", sp["every_head_same_criterion"], None)):
        n, d = S(tag, "gate_no_familiar_disagreement/learned" if heads == "all" else "sparse_gate/learned"), r["new"]
        iv = d.get("agree_interval") if SCORES == "dev" else None             # only computed on the development split
        rows.append(f"    {label} & {heads} & {r['setting']:g} & " + " & ".join(A(x) for x in (
            f"{100 * n['agree']:.1f}" + (f" ({100 * iv[0]:.1f}, {100 * iv[1]:.1f})" if iv else ""), f"{100 * n['depth']:.1f}")) + " & " + " & ".join(P(x) for x in (
            f"{d['heads']:.1f}", f"{full / d['predicted_ms']:.2f}")) + " & " + (P(f"{t['x_full']:.2f}") if t else "\\tbd" if heads != "all" else "") + " \\\\\n")
(HERE / "tab_sparse.tex").write_text("".join(rows) + "    \\bottomrule\n")

# The body's table for Q3: the sparse gate beside the other rules picked by the same criterion (sims/same_criterion.py), and
# the strict setting. Agreement and depth are scored offline; a predicted speedup is in parentheses.
def q3(label, get, P=P, best=None, note=lambda tag: ""):
    out = []
    for tag in SIZES:
        agree, depth, x, measured = get(tag)
        b = (lambda t: "\\textbf{" + t + "}") if x == (best or fastest)(tag) else (lambda t: t)
        out += [A(b(f"{100 * agree:.1f}")) + note(tag), A(b(f"{100 * depth:.1f}")), P(b(f"{x:.2f}")) if measured else "(" + P(b(f"{x:.2f}")) + ")"]
    return f"    {label} & " + " & ".join(out) + " \\\\\n"
def predicted(tag, name, r):
    """Agreement and depth from the scores file; the speedup from r, the same rule's development row."""
    return S(tag, name)["agree"], S(tag, name)["depth"], J(tag, "sparse_gate.json")["costs"]["full_pass_ms"] / r["predicted_ms"], False
Q3 = {"Learned gate": lambda t: (lambda n: (n["agree"], n["depth"], dict(TABLE)["Sparse gate"](data[t][0], None)["x_full"], True))(S(t, "sparse_gate/learned")),
      "Threshold": lambda t: (lambda n: (n["agree"], n["depth"], few_checks(t, "few-check threshold on own heads")["x_full"], True))(S(t, "threshold, own heads")),
      "Entropy": lambda t: predicted(t, "entropy, own heads", J(t, "sparse_simple.json")["entropy, own heads"]["new"]),
      "Learned gate ": lambda t: predicted(t, "gate_no_familiar_disagreement/learned", J(t, "sparse_gate.json")["every_head_same_criterion"]["new"]),
      "Threshold ": lambda t: predicted(t, "threshold, every layer", J(t, "same_criterion.json")["threshold"]["new"]),
      "Entropy ": lambda t: predicted(t, "entropy, every layer", J(t, "same_criterion.json")["entropy"]["new"])}
UNSEEN = {"learned": "unseen-task gate", "threshold": "few-check threshold tuned on unseen tasks"}     # the timed rows' names
def unseen(tag, rule):
    """A rule tuned on tasks the exit heads had not seen (sims/unseen_gate.py): the gate and the threshold are timed, entropy is predicted."""
    n, r = S(tag, f"{rule}, unseen tasks"), J(tag, "unseen_gate.json")["rules"][rule]["new"]
    return n["agree"], n["depth"], few_checks(tag, UNSEEN[rule], "unseen")["x_full"] if rule in UNSEEN else r["predicted_x"], rule in UNSEEN
Q3 |= {"Learned gate  ": lambda t: unseen(t, "learned"), "Threshold  ": lambda t: unseen(t, "threshold"), "Entropy  ": lambda t: unseen(t, "entropy")}
fastest = lambda tag: max(x for agree, _, x, _ in (get(tag) for get in Q3.values()) if agree >= 0.99)
SPAN = lambda t: "    \\multicolumn{10}{l}{\\emph{" + t + "}} \\\\\n"
rows3 = [q3(n, get) for n, get in Q3.items()]
# The body's table times every rule on the test split: (label, its name in the scores file, the start of its timed row's name, loop).
ZERO = lambda t: f"learned ({J(t, 'sparse_gate.json')['every_head_same_criterion']['setting']:g})"   # the every-head gate at the sparse gate's criterion
T3 = [("Every-head gate", "gate_no_familiar_disagreement/learned", ZERO, "pipelined"), ("Sparse gate", "sparse_gate/learned", "sparse gate (", "blocking"),
      ("Threshold", "threshold, own heads", "few-check threshold on own heads", "blocking"), ("Entropy", "entropy, own heads", "few-check entropy on own heads", "blocking"),
      ("Entropy, gate's layers", "entropy, gate's heads", "few-check entropy on gate's heads", "blocking"),
      ("Sparse gate  ", "learned, unseen tasks", "unseen-task gate (", "blocking"), ("Threshold  ", "threshold, unseen tasks", "few-check threshold tuned on unseen tasks", "blocking"),
      ("Entropy  ", "entropy, unseen tasks", "few-check entropy tuned on unseen tasks", "blocking")]
x3 = lambda t, pre, how: tx(t, pre(t) if callable(pre) else pre, how)
best3 = lambda tag: max(x3(tag, pre, how) for _, name, pre, how in T3 if S(tag, name)["agree"] >= 0.99)
t3 = lambda t, pre, how: trow(t, pre(t) if callable(pre) else pre, how)
# a dagger where the offline count is within the limit of 7 and the timed loop's is over it
over = lambda t, name, pre, how: "$^{\\dagger}$" if S(t, name)["disagree"] <= 7 < t3(t, pre, how)["disagree"] else ""
body3 = [q3(label, lambda t, name=name, pre=pre, how=how: (S(t, name)["agree"], S(t, name)["depth"], x3(t, pre, how), True), str, best3,
            lambda t, name=name, pre=pre, how=how: over(t, name, pre, how)) for label, name, pre, how in T3]
# the appendix's table of disagreements, offline and in the timed loop, for every row of Table 3
(HERE / "tab_timed.tex").write_text("".join(("    \\midrule\n" if label == "Sparse gate  " else "") + f"    {label.strip() + (', tasks left out' if label.endswith('  ') else '')} & "
    + " & ".join(f"{S(t, name)['disagree']} & {t3(t, pre, how)['disagree']}" for t in SIZES) + " \\\\\n" for label, name, pre, how in T3) + "    \\bottomrule\n")
LAYERS = {"kev-0.8b": 24, "kev-4b": 32, "kev-9b": 32}
TBD = "\\tbd"


def other_run(t, name, split="test_new"):
    """One later timing run's rows on a split (the merged head, the head left out), each with its speedup over the full pass
    timed beside it; {} until the run exists."""
    f = RES / t / name
    if not f.exists(): return {}
    h = json.loads(f.read_text())["splits"]; h = h.get(split) or next(iter(h.values()))
    return {n: r | {"x_full": h[FULL]["mean_ms"] / r["mean_ms"]} for n, r in h.items() if isinstance(r, dict)}
MERGED = {t: other_run(t, "exit_timing_a100_test_merged_r1.json") for t in SIZES}
one = lambda rows, prefix, tail: next((r for n, r in rows.items() if n.startswith(prefix) and n.endswith(tail)), None)
per_check = lambda gate, full: (gate["mean_ms"] - gate["depth"] * full["mean_ms"]) / gate["syncs"]   # a check: the gate's time beyond its layers, per read
# What a layer and a check cost, in ms and in layers (Table 1): the every-head gate at the sparse gate's criterion, pipelined, on the test split.
COST = {t: {"layer": TEST[t][FULL]["mean_ms"] / LAYERS[t], "24": per_check(trow(t, ZERO(t), "pipelined"), TEST[t][FULL]),
            "merged": per_check(one(MERGED[t], ZERO(t), "| pipelined | graphs"), MERGED[t][FULL]),
            "read": J(t, "exit_timing_a100_profile.json")["profile"]["round_trip_us"]["tolist"] / 1000} for t in SIZES}
def main_row(label, get, changed=None):
    """One row of Table 2: speedup, layers run, checks made and (offline) changed answers per size; a pass with no exit gives its speedup only."""
    out = []
    for t in SIZES:
        r = get(t)
        out += [TBD] * 4 if r is None else [f"{r['x_full']:.2f}"] + ([f"{r['depth'] * LAYERS[t]:.1f}", f"{r['syncs']:.1f}", str(S(t, changed)["disagree"])] if changed else [""] * 3)
    return f"    {label} & " + " & ".join(out) + " \\\\\n"
EVERY, SPARSE = "gate_no_familiar_disagreement/learned", "sparse_gate/learned"
LEFT = ("learned, unseen tasks", "unseen-task gate (", "blocking")
cached = {t: other_run(t, "exit_timing_a100_test_cached_r1.json") for t in SIZES}
def timed_row(label, pick, name, how=None, bold=()):
    """One exit rule of Table 3: the timed row `pick` gives and the offline count of `name`, with a dagger where the timed loop is over the limit."""
    out = []
    for t in SIZES:
        r = pick(t); x = r.get("x_full") or TEST[t][FULL]["mean_ms"] / r["mean_ms"]
        b = (lambda v: f"\\textbf{{{v}}}") if t in bold else str
        out += [b(f"{x:.2f}"), f"{r['syncs']:.1f}", b(f"{100 * S(t, name)['agree']:.1f}") + (over(t, name, *how) if how else ""), b(f"{100 * S(t, name)['accuracy']:.1f}")]
    return f"    {label} & " + " & ".join(out) + " \\\\\n"
full_acc = lambda t: 100 * float((lambda z: (z["arg"][:, -1] == z["gold"]).mean())(np.load(RES / t / "exit_heads_test_new.npz")))
CHOSEN = ("kev-0.8b", "kev-4b"), ("kev-9b",)   # fixed in 737bece, before the test split was scored: standard tuning unless the standard gate agrees on under 99% of the left-out answers
# The body's main table: one row per rule, the sparse gate with the tuning picked for each size.
def slim(label, get, b=str):
    """Speedup (timed), agreement and accuracy (offline) per size; `get(t)` gives the timed row and the offline name."""
    cells = []
    for t in SIZES:
        r, name = get(t); x = r.get("x_full") or TEST[t][FULL]["mean_ms"] / r["mean_ms"]
        cells += [b(f"{x:.2f}"), f"{r['syncs']:.1f}", b(f"{100 * S(t, name)['agree']:.1f}"), b(f"{100 * S(t, name)['accuracy']:.1f}")]
    return f"    {label} & " + " & ".join(cells) + " \\\\\n"
PICKED = lambda t: (trow(t, "sparse gate ("), SPARSE) if t in CHOSEN[0] else (trow(t, LEFT[1]), LEFT[0])
(HERE / "tab_main.tex").write_text(
    "    Full model & " + " & ".join(f"1.00 & {TEST[t][FULL]['syncs']:.1f} & 100.0 & {full_acc(t):.1f}" for t in SIZES) + " \\\\\n"
    + slim("Every-head gate", lambda t: (trow(t, ZERO(t), "pipelined"), EVERY))
    + slim("\\textbf{Sparse gate (ours)}", PICKED) + "    \\midrule\n"
    + "".join(slim(lab, lambda t, i=i: (t3(t, T3[i][2], T3[i][3]), T3[i][1])) for lab, i in (("Threshold, few checks", 2), ("Entropy, gate's layers", 4))) + "    \\bottomrule\n")

# Table 1: the five rules at the 99% criterion, on the familiar and the new test split, with speed. Patience and entropy were not
# timed at this setting, so their speed is the cost model's on their own test exits, at Table 3's costs, in blue.
def rule_x(t, rule):
    sys.path.insert(0, str(RES.parent.parent / 'sims')); from recheck import entropy, runs
    z = np.load(RES / t / "exit_heads_test_new.npz"); v = S(t, f"default/{rule}")["setting"]; lay = np.arange(1, LAYERS[t] + 1)[None]
    fire = (lay >= v[1]) & {"patience": lambda: runs(z["arg"]) >= v[0] + 1, "entropy": lambda: entropy(z["probs"], z["K"]) <= v[0] + 1e-6, "threshold": lambda: z["top"] >= v[0]}[rule]()
    fire[:, -1] = True; e = fire.argmax(1) + 1
    first = max(1, v[1] - v[0]) if rule == "patience" else v[1]    # patience runs the k heads before its minimum layer too, as exit_timing_torch.py does
    return TEST[t][FULL]["mean_ms"] / (e.mean() * COST[t]["layer"] + (e - first + 1).mean() * COST[t]["24"])
def rule_cells(t, rule):
    f, n = json.loads((RES / t / "test_scores.json").read_text())["familiar"][f"default/{rule}"], S(t, f"default/{rule}")
    x = P(f"{rule_x(t, rule):.2f}") if rule in ("patience", "entropy") else f"{tx(t, {'fixed': 'fixed (', 'threshold': 'threshold (', 'learned': 'learned (0.98)'}[rule], 'pipelined' if rule == 'learned' else 'blocking'):.2f}"
    return f"{100 * f['agree']:.1f} & {100 * n['agree']:.1f} & {100 * n['accuracy']:.1f} & {x}"
(HERE / "tab_rules.tex").write_text("    Full model & " + " & ".join(f"100.0 & 100.0 & {full_acc(t):.1f} & 1.00" for t in SIZES) + " \\\\\n    \\midrule\n" + "".join(f"    {label} & " + " & ".join(rule_cells(t, rule) for t in SIZES) + " \\\\\n" for label, rule in (
    ("Fixed layer", "fixed"), ("Threshold", "threshold"), ("Patience", "patience"), ("Entropy", "entropy"), ("Every-head gate", "learned")))
    + "    \\bottomrule\n")
print("threshold, predicted against timed:", {t: (round(rule_x(t, "threshold"), 2), round(tx(t, "threshold ("), 2)) for t in SIZES})
# The three tunings of the sparse gate (Table 3): changed answers offline and speed. The control was not timed: its speed is the cost model's, in blue.
CONTROL = lambda t: J(t, "same_task_counts_test_new.json")["disagree_and_predicted_x"]["same_task/learned"]
dis = lambda name, pre: [(f"{tx(t, pre):.2f}", f"{100 * S(t, name)['agree']:.1f}") for t in SIZES]   # timed speedup and offline agreement
ways = lambda label, answers, crit, counts: f"    {label} & {answers} & {crit} & " + " & ".join(counts) + " \\\\\n"
OUT = lambda t, name: f"{100 * J(t, 'breadth_dev_parts.json')['rules'][name]['all']['agree']:.1f}"   # the 14 datasets from other sources
PICK = lambda t, name, cell: cell   # the tuning the left-out test keeps
(HERE / "tab_ladder.tex").write_text(
    ways("Standard", "433 tuning examples", "none", [PICK(t, "sparse_gate/learned", c) for t, cs in zip(SIZES, dis(SPARSE, "sparse gate (")) for c in cs] + [PICK(t, "sparse_gate/learned", OUT(t, "sparse_gate/learned")) for t in SIZES])
    + ways("Tasks left out", "2,616 held-out answers", "1\\% of groups", [PICK(t, "learned, unseen tasks", c) for t, cs in zip(SIZES, dis(LEFT[0], LEFT[1])) for c in cs]
           + [PICK(t, "learned, unseen tasks", OUT(t, "learned, unseen tasks")) for t in SIZES]) + "    \\bottomrule\n")
(HERE / "tab_q3.tex").write_text("".join(body3[:5]) + "    \\midrule\n" + SPAN("Tuned with tasks left out: at most 1\\% of groups disagree")
                                 + "".join(body3[5:]) + "    \\bottomrule\n")
(HERE / "tab_every.tex").write_text("".join(rows3[3:6]) + "    \\bottomrule\n")   # the same familiar tuning with a check after every layer, in the appendix

# The appendix's table of the rules tuned on unseen tasks: what the search chose, how it did on the tuning answers and on the new tasks.
out = []
for tag in SIZES:
    u = J(tag, "unseen_gate.json")
    for rule, e in u["rules"].items():
        n, t = S(tag, f"{rule}, unseen tasks"), e["new"]
        iv = f" ({100 * t['agree_interval'][0]:.1f}, {100 * t['agree_interval'][1]:.1f})" if SCORES == "dev" else ""
        out.append(f"    {SIZES[tag] if rule == 'learned' else ''} & {'Learned gate' if rule == 'learned' else rule.capitalize()} & {', '.join(map(str, e['heads']))} & " + P(f"{100 * e['tuning']['agree']:.1f}") + " & "
                   + A(f"{100 * n['agree']:.1f}{iv}") + " & " + A(str(n["disagree"])) + " & " + A(f"{100 * n['depth']:.1f}") + " & " + P(f"{t['predicted_x']:.2f}") + " & "
                   + (P(f"{few_checks(tag, UNSEEN[rule], 'unseen')['x_full']:.2f}") if rule in UNSEEN else "") + " \\\\\n")
    out.append("    \\midrule\n" if tag != list(SIZES)[-1] else "    \\bottomrule\n")
(HERE / "tab_unseen.tex").write_text("".join(out))

out = []
for tag in SIZES:
    full = J(tag, "sparse_gate.json")["costs"]["full_pass_ms"]
    for k, r in J(tag, "sparse_simple.json").items():
        n, (rule, who) = S(tag, k), k.split(", ")
        out.append(f"    {SIZES[tag] if k.startswith('threshold, own') else ''} & {rule.capitalize()}{'' if who == 'own heads' else ', gate' + chr(39) + 's layers'} & {', '.join(map(str, r['heads']))} & "
                   + A(f"{100 * n['agree']:.1f}") + " (" + A(str(n["disagree"])) + ") & " + A(f"{100 * n['depth']:.1f}") + " & " + P(f"{full / r['new']['predicted_ms']:.2f}")
                   + " & " + (P(f"{few_checks(tag, 'few-check threshold on ' + who)['x_full']:.2f}") if rule == "threshold" else "") + " \\\\\n")
    out.append("    \\midrule\n" if tag != list(SIZES)[-1] else "    \\bottomrule\n")
(HERE / "tab_sparse_simple.tex").write_text("".join(out))

# Table 2 and its full version in the appendix: agreement, and with it accuracy and depth, for each frozen setting. The gate
# at the fixed layer's depth is matched on the new development examples themselves, so it has no test row.
def scored(label, name, keys, get=S):
    return f"    {label} & " + " & ".join((lambda x: x if name == "full model" and k != "accuracy" else A(x))(f"{100 * get(t, name)[k]:.1f}") for t in SIZES for k in keys) + " \\\\\n"
DEFAULT = (("Every-head gate", "learned"), ("Entropy", "entropy"), ("Patience", "patience"), ("Threshold", "threshold"), ("Fixed layer", "fixed"))
PICKED = (("risk control", "gate_risk_control_fine"), ("tasks left out", "gate_left_out_21_of_22"), ("strict, $\\tau = 0.995$", "gate_strict_0.995"))
(HERE / "tab_transfer.tex").write_text(
    "".join(scored(f"{l} & default", f"default/{f}", ("agree",)) for l, f in DEFAULT if f != "patience") + "    \\midrule\n"
    "    \\multicolumn{5}{l}{\\emph{The every-head gate with its setting picked another way}} \\\\\n"
    + "".join(scored(f"Every-head gate & {l}", f"{n}/learned", ("agree",)) for l, n in PICKED if l != "tasks left out") + "    \\bottomrule\n")
ALL = ("agree", "accuracy", "depth")
(HERE / "tab_transfer_all.tex").write_text(
    scored("Full model", "full model", ALL) + "    \\midrule\n" + SPAN("Default setting") + "".join(scored(l, f"default/{f}", ALL) for l, f in DEFAULT)
    + "    \\midrule\n" + SPAN("Every-head gate at higher $\\tau$")
    + (scored("At the fixed layer's depth", "", ALL, lambda t, _: J(t, "equal_depth.json")["gate_at_fixed_depth"]) if SCORES == "dev" else "")
    + scored("Picked by risk control (fine grid)", "gate_risk_control_fine/learned", ALL) + scored("Strict ($\\tau = 0.995$)", "gate_strict_0.995/learned", ALL)
    + "    \\midrule\n" + scored("Sparse gate, zero disagreement", "sparse_gate/learned", ALL) + "    \\bottomrule\n")

# The appendix's batching table: the sparse gate, and the every-head gate at its default setting, in batches of like length on the
# third machine (smoke/exit_timing_batched.py), three seeds, each speedup over the batched full pass as CUDA graphs; the first rows
# are the same machine one request at a time. Development requests, so blue.
def batched(tag, size, how, rule, key="speedup"):
    runs = [J(tag, f"cluster/exit_timing_batched_r{i}.json") for i in (1, 2, 3)]
    assert all(r["split"] == "heldout" and r["group"] == "bucket" for r in runs)
    return [next(v for n, v in r["batch_sizes"][str(size)]["rows"].items() if n.startswith(rule) and n.endswith(f"| {how} | graphs"))[key] for r in runs]
def single(tag, rule, how):
    x = [h[FULL]["mean_ms"] / r["mean_ms"] for f in sorted((RES / tag / "cluster").glob("exit_timing_a100*_r[0-9].json")) for h in [json.loads(f.read_text())["splits"].get("heldout")] if h   # the cluster also has runs on other requests
         for n, r in h.items() if isinstance(r, dict) and n.startswith(rule) and n.endswith(f"| {how} | graphs")]
    assert len(x) >= 3, (tag, rule); return x
mean = lambda v: sum(v) / len(v)
brow = lambda size, label, get: f"    {size} & {label} & " + " & ".join(P(f"{mean(get(t)):.2f}") for t in SIZES) + " \\\\\n"
GATE, EVERY = "sparse gate (", "learned (0.98)"
out = [brow(1, "Sparse gate", lambda t: single(t, GATE, "blocking")), brow("", "Every-head gate, default", lambda t: single(t, EVERY, "pipelined"))]
for size in (4, 16, 64):
    out += ["    \\midrule\n", brow(size, "Sparse gate, finished requests leave", lambda t: batched(t, size, "drop", GATE)), brow("", "Sparse gate, all wait for the slowest", lambda t: batched(t, size, "wait", GATE)),
            brow("", "Every-head gate, default, finished requests leave", lambda t: batched(t, size, "drop", EVERY))]
(HERE / "tab_batch.tex").write_text("".join(out) + "    \\bottomrule\n")
print("\nbatches on the third machine")
for t in SIZES:
    n = lambda size, i: J(t, f"cluster/exit_timing_batched_r{i}.json")["batch_sizes"][str(size)]["requests"]
    print(f"  {SIZES[t]}: requests a second at 64, full pass {mean(batched(t, 64, 'wait', 'full |', 'requests_per_s')):.0f}, sparse gate {mean(batched(t, 64, 'drop', GATE, 'requests_per_s')):.0f};",
          "sparse gate's disagreements, leaving:", {size: ([round((1 - a) * n(size, i)) for i, a in zip((1, 2, 3), batched(t, size, "drop", GATE, "agree_vs_full"))], n(size, 1)) for size in (4, 16, 64)},
          "every-head default agreement at 64:", round(100 * mean(batched(t, 64, "drop", EVERY, "agree_vs_full")), 1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6})
# One panel, the size of agreement_depth.py's and in its colors and markers, so the two sit side by side as Figure 1.
from matplotlib.lines import Line2D
COLOR = {"kev-0.8b": "#1f5fbf", "kev-4b": "#2a9d5c", "kev-9b": "#c0392b"}
K = lambda label, **k: Line2D([], [], color="0.3", label=label, **k)


def draw(name, size):
    """The appendix figure: measured markers over every rule's settings, predicted by the cost model (sims/equal_latency.py)."""
    fig, ax = plt.subplots(figsize=size)
    for tag, (R, n) in data.items():
        g, c = default_gate(R), COLOR[tag]
        xy = lambda name: (lambda r: (r["x_full"], 100 * r["agree_vs_full"]))(dict(TABLE)[name](R, g))
        swept = json.loads((RES / tag / "equal_latency.json").read_text())["curves"]
        for f, ls, lw in (("learned", "-", 1.1), ("sparse gate", "-.", 1.0), ("threshold", "--", 0.8)):
            ax.plot(swept[f]["speedup"], [100 * a for a in swept[f]["agree"]], ls, lw=lw, color=c, zorder=2)
        ax.plot(*xy("Gate, pipelined"), "o", ms=4.5, color=c, mec="black", mew=0.4, zorder=5)
        ax.plot(*xy("Gate, strict setting"), "D", ms=4, mfc="white", mec=c, mew=1, zorder=7)
        ax.plot(*xy("Fixed layer"), "s", ms=4, color=c, mec="black", mew=0.4, zorder=5)
        ax.plot(*xy("Threshold"), "^", ms=4.5, color=c, mec="black", mew=0.4, zorder=5)
        ax.plot(*xy("Sparse gate"), "X", ms=7.5, color=c, mec="black", mew=0.5, zorder=8)   # the headline rule, drawn largest and on top
    ax.axvline(1, color="0.6", lw=0.8, ls="-", zorder=1)                                     # the full pass
    ax.axhline(99, color="#555555", lw=0.7, ls=":", zorder=1); ax.text(1.985, 99.06, "99%", ha="right", va="bottom", fontsize=5.5, color="#555555")
    ax.set_xlabel("Speedup over the full pass ($\\times$)"); ax.set_ylabel("Agreement with the full model (%)")
    ax.set_ylim(93, 100.6); ax.set_xlim(0.6, 2.0); ax.grid(alpha=0.3, lw=0.5)
    handles = [K("sparse gate", marker="X", ls="", ms=5.5, mec="black", mew=0.4), K("gate, strict setting", marker="D", ls="", ms=3.5, mfc="white", mew=1),
               K("gate, default", marker="o", ls="", ms=4, mec="black", mew=0.4), K("threshold, default", marker="^", ls="", ms=4, mec="black", mew=0.4),
               K("fixed layer, default", marker="s", ls="", ms=3.5, mec="black", mew=0.4)]
    handles += [K("predicted: gate", ls="-", lw=1.1), K("predicted: sparse gate", ls="-.", lw=1.0), K("predicted: threshold", ls="--", lw=0.8)]
    ax.legend(handles=handles, loc="lower left", fontsize=5, frameon=True, framealpha=0.9, borderpad=0.3, handlelength=2.2, labelspacing=0.25)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"): fig.savefig(HERE / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def hook(name="latency_agreement", size=(5.0, 1.62), slide=False):
    """Figure 1: the same tuning for both gates (no familiar disagreement), every speed timed on the test split."""
    fig, ax = plt.subplots(figsize=size)
    if not slide: ax.tick_params(labelsize=7)
    ax.axhspan(99, 101, xmin=0, color="#e9f3ec", zorder=0); ax.text(1.83, 100.28, "goal" if slide else "99% or more", ha="right", va="center", fontsize=6.5 if slide else 7, color="#3c6e4c")
    for tag, (R, n) in data.items():
        c, sp = COLOR[tag], J(tag, "sparse_gate.json")
        agree = lambda name: 100 * S(tag, name)["agree"]   # agreement offline and speed timed on the test split, as in Table 3
        std, left = (tx(tag, "sparse gate ("), agree("sparse_gate/learned")), (tx(tag, "unseen-task gate ("), agree("learned, unseen tasks"))
        a = (tx(tag, ZERO(tag), "pipelined"), agree("gate_no_familiar_disagreement/learned"))
        b, other = (std, left) if slide or tag in CHOSEN[0] else (left, std)
        bend = 0 if slide else {"kev-4b": 0.22, "kev-0.8b": 0.16}.get(tag, 0)   # the paper bends Kev-4B's arrow below Kev-9B's every-head marker and Kev-0.8B's below its entropy marker, which sit on the straight paths
        ax.annotate("", b, a, zorder=4, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.3, shrinkA=4, shrinkB=6, mutation_scale=9, connectionstyle=f"arc3,rad={bend}"))
        ax.plot(*a, "D", ms=5, mfc="white", mec=c, mew=1.2, zorder=5); ax.plot(*b, "X", ms=9, color=c, mec="black", mew=0.5, zorder=6)
        ax.plot(tx(tag, "few-check threshold on own heads"), 100 * S(tag, "threshold, own heads")["agree"], "^", ms=5.5, mfc="white", mec=c, mew=1.2, zorder=5)
        if not slide: ax.plot(tx(tag, "few-check entropy on gate's heads"), 100 * S(tag, "entropy, gate's heads")["agree"], "p", ms=4.8, mfc="white", mec=c, mew=1.2, zorder=5)
        ax.annotate(SIZES[tag], b if slide or tag != "kev-0.8b" else a, {"kev-0.8b": (14, 3) if slide else (-5, 6), "kev-4b": (-7, 4) if slide else (5, -20), "kev-9b": (4, 8) if slide else (9, 1.5)}[tag], textcoords="offset points", ha="right" if slide and tag == "kev-4b" else "left", fontsize=7.5, color=c, weight="bold")
    ax.axvline(1, color="0.5", lw=0.8, zorder=1); ax.text(*((0.995, 95.3) if slide else (1.012, 95.12)), "full model's speed", rotation=90 if slide else 0, ha="right" if slide else "left", va="bottom", fontsize=6 if slide else 7, color="0.35")   # flat in the paper, where the legend sits above it
    ax.axhline(99, color="#555555", lw=0.7, ls=":", zorder=1)
    ax.set_xlabel("Speedup over the full model ($\\times$)"); ax.set_ylabel("Agreement with\nthe full model (%)")
    ax.set_ylim(95, 100.6 if slide else 100.95); ax.set_xlim(0.75, 1.95 if slide else 1.85); ax.grid(alpha=0.3, lw=0.5)
    if not slide: ax.legend(handles=[K("every-head gate", marker="D", ls="", ms=4.5, mfc="white", mew=1.1), K("sparse gate", marker="X", ls="", ms=6.5, mec="black", mew=0.4), K("threshold, few checks", marker="^", ls="", ms=5, mfc="white", mew=1.1), K("entropy, gate's layers", marker="p", ls="", ms=5, mfc="white", mew=1.1)],
              loc="upper left", bbox_to_anchor=(0.0, 0.705), fontsize=7, frameon=True, framealpha=0.9, borderpad=0.4)
    fig.tight_layout(pad=0.3)
    for ext in ("png",) if slide else ("pdf", "png"): fig.savefig(HERE / f"{name}.{ext}", dpi=300)
    plt.close(fig)


hook()
hook("latency_agreement_slide", (3.9, 1.6), slide=True)   # larger type; the legend is text on the slide
draw("latency_curves", (4.2, 2.6))
print("\nwrote", HERE / "latency_agreement.pdf", "and latency_curves.pdf")
