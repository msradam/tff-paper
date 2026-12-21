"""Table: each rule read after every layer and only after the attention layers, on the new tasks, at three sizes.

Reads smoke/results/a100/kev-{0.8b,4b,9b}/attention_checks.json (sims/attention_checks.py) and writes tab_attention.tex,
the rows of the table in the appendix. Run from anywhere:
    python3 paper/figures/tab_attention.py
"""
import json, os
from pathlib import Path

HERE = Path(__file__).parent
TAG = "" if os.environ.get("SPLIT", "heldout") == "heldout" else f"_{os.environ['SPLIT']}"   # SPLIT=test_new: the test split
RESULTS = HERE.parents[1] / "smoke" / "results" / "a100"
SIZES = ("kev-0.8b", "kev-4b", "kev-9b")
NAMES = {"learned": "Every-head gate", "entropy": "Entropy", "patience": "Patience", "threshold": "Threshold", "fixed": "Fixed layer"}
ROWS = {"every layer": "every layer", "same setting": "\\quad attention only", "retuned": "\\quad attention only, retuned"}
P = lambda s: str(s) if TAG else f"\\pilot{{{s}}}"             # blue: development numbers

data = {s: json.loads((RESULTS / s / f"attention_checks{TAG}.json").read_text())["rules"] for s in SIZES}
rows = []
for i, (f, name) in enumerate(NAMES.items()):
    for j, (variant, label) in enumerate(ROWS.items()):
        cells = []
        for s in SIZES:
            r = data[s][f][variant]
            if r is None or r["never_exits"]:
                cells += ["\\multicolumn{3}{c}{never exits}"]
            else:
                cells += [P(f"{100 * r['agree'][0]:.1f}"), P(f"{100 * r['depth']:.1f}"), P(f"{r['reads']:.1f}")]
        rows.append(("    \\midrule\n" if i and not j else "") + f"    {name + ', ' if not j else ''}{label} & " + " & ".join(cells) + " \\\\\n")
(HERE / "tab_attention.tex").write_text("".join(rows) + "    \\bottomrule\n")
print("".join(rows))
