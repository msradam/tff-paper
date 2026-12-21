"""Table: each rule's new-task disagreements with the full model at its default setting, split by who gives the correct answer.

Reads smoke/results/a100/kev-{0.8b,4b,9b}/disagreement_split.json (sims/disagreement_split.py) and writes tab_split.tex,
the rows of the table in the appendix. Run from anywhere:
    python3 paper/figures/tab_split.py
"""
import json, os
from pathlib import Path

HERE = Path(__file__).parent
TAG = "" if os.environ.get("SPLIT", "heldout") == "heldout" else f"_{os.environ['SPLIT']}"   # SPLIT=test_new: the test split
RESULTS = HERE.parents[1] / "smoke" / "results" / "a100"
SIZES = ("kev-0.8b", "kev-4b", "kev-9b")
NAMES = {"learned": "Every-head gate", "entropy": "Entropy", "patience": "Patience", "threshold": "Threshold", "fixed": "Fixed layer"}
P = lambda s: str(s) if TAG else f"\\pilot{{{s}}}"             # blue: development numbers

data = {s: json.loads((RESULTS / s / f"disagreement_split{TAG}.json").read_text()) for s in SIZES}
rows = []
for f, name in NAMES.items():
    cells = []
    for s in SIZES:
        r = data[s]["rules"][f]
        assert r["disagree"] == r["exit_correct"] + r["full_correct"] + r["neither"]
        cells += [P(r["disagree"]), P(r["exit_correct"]), P(r["full_correct"]), P(r["neither"])]
    rows.append(f"    {name} & " + " & ".join(cells) + " \\\\\n")
total = [sum(data[s]["rules"][f][k] for f in NAMES) for s in SIZES for k in ("disagree", "exit_correct", "full_correct", "neither")]
rows.append("    \\midrule\n    All five & " + " & ".join(P(t) for t in total) + " \\\\\n")
(HERE / "tab_split.tex").write_text("".join(rows) + "    \\bottomrule\n")
print("".join(rows))
