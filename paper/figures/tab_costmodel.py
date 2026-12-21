"""Table: the cost model's predicted time against the measured time of every timed configuration (pipelined, segment graphs,
new-task development examples), at three sizes. Reads smoke/results/a100/kev-{0.8b,4b,9b}/equal_latency.json
(sims/equal_latency.py) and writes tab_costmodel.tex, the rows of the table in the appendix. Run from anywhere:
    python3 paper/figures/tab_costmodel.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE.parents[1] / "smoke" / "results" / "a100"
SIZES = ("kev-0.8b", "kev-4b", "kev-9b")
MODE = " | pipelined | graphs"
P = lambda s: f"\\pilot{{{s}}}"
ROWS = [("Fixed layer", lambda n, d: n.startswith("fixed (")),
        ("Threshold", lambda n, d: n.startswith("threshold (")),
        ("Threshold, attention-only reads", lambda n, d: n.startswith("threshold@attn")),
        ("Every-head gate", lambda n, d: n == f"learned ({d})"),
        ("Every-head gate at the fixed layer's depth", lambda n, d: n in ("learned (0.9855)", "learned (0.9945)")),
        ("Every-head gate, strict setting", lambda n, d: n == "learned (0.995)"),
        ("Every-head gate, attention-only reads", lambda n, d: n.startswith("learned@attn")),
        ("Sparse gate", lambda n, d: n.startswith("sparse gate (")),
        ("Full pass with every head and read", lambda n, d: n == "full + checks")]

data = {s: json.loads((RESULTS / s / "equal_latency.json").read_text()) for s in SIZES}
default = {s: json.loads((RESULTS / s / "gate_rules.json").read_text())["tuned_familiar_0.99"]["learned"]["setting"] for s in SIZES}
rows = []
for label, match in ROWS:
    cells = []
    for s in SIZES:
        hit = [r for n, r in data[s]["timed"]["heldout"].items() if n.endswith(MODE) and match(n[:-len(MODE)], default[s])]
        assert len(hit) == 1, f"{len(hit)} timed rows for {label!r} at {s}: did a rerun change a setting named in ROWS?"
        if hit:
            r = hit[0]
            cells += [P(f"{r['measured_ms']:.2f}"), P(f"{r['predicted_ms']:.2f}"), P("0.0" if abs(r["error_pct"]) < 0.05 else f"{r['error_pct']:+.1f}")]
        else:
            cells += ["", "", ""]
    rows.append(f"    {label} & " + " & ".join(cells) + " \\\\\n")
(HERE / "tab_costmodel.tex").write_text("".join(rows) + "    \\bottomrule\n")
print("".join(rows))
