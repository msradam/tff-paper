"""The appendix's per-task table (tab:tasks): the sparse gate's disagreements with the full model on each new task, under both
tunings. Reads saved answers and saved rules; fits nothing. SPLIT=test_new scores the test split, as in smoke/gate_rules.py.
Run from the repo root: uv run --project smoke/ext/kev --extra mlx python paper/figures/tab_tasks.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "smoke"))
import gate_rules as g

RES = HERE.parents[1] / "smoke/results/a100"; SIZES = ("kev-0.8b", "kev-4b", "kev-9b")
NAMES = {"mmlu": "MMLU", "emotion": "Emotion", "sciq": "SciQ", "qnli": "QNLI", "paws": "PAWS", "tweet_offensive": "TweetEval offensive", "contrastive_authorization": "Policy: authorization",
         "contrastive_deadline": "Policy: deadline", "composition_held_and_or": "Rules: and, or", "composition_held_conditional": "Rules: conditional", "composition_held_or_not": "Rules: or, not",
         "composition_final_combination": "Rules: combination", "composition_final_exception": "Rules: exception", "composition_final_negation": "Rules: negation"}   # the test split has three other rule tasks
KNOWN = {"kev-0.8b": (1, 8), "kev-4b": (7, 7), "kev-9b": (30, 4)}     # sparse_gate.json and unseen_gate.json on the development split


def wrong(rule, arg, top):
    """Whether each question's exit answer differs from the full model's: the first head whose score reaches the setting, else the last layer."""
    cols = [l - 1 for l in rule["heads"]] + [arg.shape[1] - 1]
    score = 1 / (1 + np.exp(-(g.features(arg[:, cols], top[:, cols]) @ np.array(rule["weights"]) + rule["bias"])))
    go = score >= rule["setting"]; go[:, -1] = True; at = go.argmax(1)
    return arg[np.arange(len(arg)), np.array(cols)[at]] != arg[:, -1]


count, size = {}, {}
for m in SIZES:
    g.OUT = RES / m; arg, top = g.load(g.SPLIT); src = g.new_labels()[0].astype(str)
    rules = json.loads((g.OUT / "sparse_gate.json").read_text()), json.loads((g.OUT / "unseen_gate.json").read_text())["rules"]["learned"]
    bad = [wrong(r, arg, top) for r in rules]
    if g.SPLIT == "heldout": assert tuple(int(b.sum()) for b in bad) == KNOWN[m], (m, [int(b.sum()) for b in bad])
    for t in NAMES: size[t] = int((src == t).sum()); count[t, m] = [int(b[src == t].sum()) for b in bad]
NAMES = {t: n for t, n in NAMES.items() if size[t]}                    # the split's own 11 tasks
assert sum(size.values()) == len(src) and len(NAMES) == 11
P = lambda n: f"\\pilot{{{n}}}" if g.SPLIT == "heldout" else str(n)
row = lambda name, n, c: f"    {name} & {n} & " + " & ".join(P(x) for x in c) + " \\\\\n"
(HERE / "tab_tasks.tex").write_text("".join(row(NAMES[t], size[t], sum((count[t, m] for m in SIZES), [])) for t in NAMES) + "    \\midrule\n"
    + row("All 11 tasks", sum(size.values()), [sum(count[t, m][k] for t in NAMES) for m in SIZES for k in (0, 1)]) + "    \\bottomrule\n")
print((HERE / "tab_tasks.tex").read_text())
