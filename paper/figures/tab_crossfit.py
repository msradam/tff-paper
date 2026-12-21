"""The appendix's table of the second plan on the outside panel (tab:crossfit): each few-check rule's setting chosen on
other outside areas, or datasets, and applied to the part left out (issue 53; the plan was posted before it ran). From
smoke/results/a100/<size>/breadth_dev_crossfit.json and breadth_dev_parts.json, which smoke/breadth.py writes. Reads
results only; prints the numbers the appendix quotes. Run from the repo root:
    python paper/figures/tab_crossfit.py"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "smoke/results/a100"; SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
ROWS = (("gate, familiar tuning", "sparse_gate/learned", "Sparse gate, standard tuning"), ("gate, left-out tuning", "learned, unseen tasks", "Sparse gate, tasks left out"),
        ("entropy, gate's layers", "entropy, gate's heads", "Entropy, the gate's layers"), ("threshold, gate's layers", "threshold, gate's heads", "Threshold, the gate's layers"))
DESIGNS = (("areas, 1% on the tuning areas", "four other areas, 1\\%"), ("areas, 0.5% on the tuning areas", "four other areas, 0.5\\%"), ("datasets, 1% on the tuning datasets", "13 other datasets, 1\\%"))
C = {m: json.loads((RES / m / "breadth_dev_crossfit.json").read_text()) for m in SIZES}
P = {m: json.loads((RES / m / "breadth_dev_parts.json").read_text()) for m in SIZES}
assert all(c["questions"] == 3075 and c["allowed"] == 30 for c in C.values()) and all(list(c["rules"]) == [r[0] for r in ROWS] for c in C.values())
cells = lambda v: " & ".join(f"{x['disagree']} & {100 * x['depth']:.1f}" for x in v)
out = []
for i, (key, frozen, label) in enumerate(ROWS):
    fr = [P[m]["rules"][frozen]["all"] for m in SIZES]
    assert all(C[m]["rules"][key]["frozen"]["disagree"] == f["disagree"] for m, f in zip(SIZES, fr))
    out.append(f"    {label} & the transfer suite (frozen) & {cells(fr)} \\\\\n")
    for design, name in DESIGNS:
        out.append(f"     & {name} & {cells([C[m]['rules'][key][design]['pooled'] for m in SIZES])} \\\\\n")
    out.append("    \\midrule\n" if i < len(ROWS) - 1 else "    \\bottomrule\n")
(HERE / "tab_crossfit.tex").write_text("".join(out)); print("".join(out))
for design, name in DESIGNS:
    v = [C[m]["rules"][k][design]["pooled"]["disagree"] for k, _, _ in ROWS for m in SIZES]
    over = [(f["disagree"], f["questions"], k, m, a) for k, _, _ in ROWS for m in SIZES for a, f in C[m]["rules"][k][design]["folds"].items() if f["disagree"] > f["allowed"]]
    parts = sum(len(C[m]["rules"][k][design]["folds"]) for k, _, _ in ROWS for m in SIZES)
    print(f"{design}: pooled {min(v)} to {max(v)}, within 30 in {sum(x <= 30 for x in v)} of {len(v)}; held-out parts over their own 1%: {len(over)} of {parts}; largest share {max(over, key=lambda o: o[0] / o[1])}")
