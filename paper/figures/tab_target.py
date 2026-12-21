"""Table: every rule tuned to 97%, 98% and 99% agreement on the familiar examples, scored on the new tasks.

Reads smoke/results/a100/kev-{0.8b,4b,9b}/target_sensitivity.json (sims/target_sensitivity.py) and writes tab_target.tex,
the rows of the table in the appendix. Run from anywhere:
    python3 paper/figures/tab_target.py
"""
import json, os
from pathlib import Path

HERE = Path(__file__).parent
TAG = "" if os.environ.get("SPLIT", "heldout") == "heldout" else f"_{os.environ['SPLIT']}"   # SPLIT=test_new: the test split
RESULTS = HERE.parents[1] / "smoke" / "results" / "a100"
SIZES = ("kev-0.8b", "kev-4b", "kev-9b")
NAMES = {"learned": "Every-head gate", "learned_fine": "\\quad on the fine grid", "entropy": "Entropy", "patience": "Patience",
         "threshold": "Threshold", "fixed": "Fixed layer"}
P = lambda s: str(s) if TAG else f"\\pilot{{{s}}}"             # blue: development numbers

data = {s: json.loads((RESULTS / s / f"target_sensitivity{TAG}.json").read_text())["targets"] for s in SIZES}
rows = []
for i, target in enumerate(("0.97", "0.98", "0.99")):
    rows.append((("    \\midrule\n" if i else "") + f"    \\emph{{Tuned to {float(target):.0%}}}" + " &" * 6 + " \\\\\n").replace("%", "\\%"))   # a plain cell: \multicolumn cannot open a table after \input
    for f, name in NAMES.items():
        cells = []
        for s in SIZES:
            r = data[s][target][f]
            cells += ["never", "100.0"] if r is None else [P(f"{100 * r['agree']:.1f}"), P(f"{100 * r['depth']:.1f}")]
        rows.append(f"    {name} & " + " & ".join(cells) + " \\\\\n")
(HERE / "tab_target.tex").write_text("".join(rows) + "    \\bottomrule\n")
print("".join(rows))
