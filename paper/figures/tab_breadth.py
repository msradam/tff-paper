"""The appendix's table of the frozen rules on tasks from other sources (tab:breadth): Kev's breadth-v1 panel, whose plan was
fixed before any result. From smoke/results/a100/<size>/breadth_dev_parts.json, which smoke/breadth.py writes.
Reads results only; prints the numbers the appendix quotes. Run from the repo root:
    python paper/figures/tab_breadth.py"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "smoke/results/a100"; SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
ROWS = (("sparse_gate/learned", "Sparse gate, standard tuning"), ("learned, unseen tasks", "Sparse gate, tasks left out"),
        ("entropy, gate's heads", "Entropy, the gate's layers"))
out = []
for m, name in SIZES.items():
    p = json.loads((RES / m / "breadth_dev_parts.json").read_text())
    for i, (key, label) in enumerate(ROWS):
        r = p["rules"][key]; a, f, l = r["all"], r["fits_training_context"], r["outside_training_context"]
        B = (lambda v: f"\\textbf{{{v}}}") if key == p["pick"] else str   # the tuning Section 6.4 picks for this size
        out.append(f"    {name if not i else ''} & {label} & {B(a['disagree'])} & {B(f'{100 * a['agree']:.1f}')} & {100 * a['interval_records'][0]:.1f} to {100 * a['interval_records'][1]:.1f} & "
                   f"{B(f['disagree'])} & {100 * a['depth']:.1f} & {100 * a['accuracy']:.1f} \\\\\n")
    out.append("    \\midrule\n" if m != list(SIZES)[-1] else "    \\bottomrule\n")
    full, first = p["rules"]["full model"]["all"]["accuracy"], p["first_check"]["sparse_gate/learned"]
    print(f"{name}: {p['questions']} questions, {p['fit_training_context']} fit the training context; allowed {a['allowed']}, {f['allowed']}, {l['allowed']}; full model right on {100 * full:.1f}%; "
          f"primary rules' accuracy within {max(abs(p['rules'][k]['all']['accuracy'] - full) for k in p['primary']) * 100:.1f} points; the gate's first check at layer {first['layer']}: "
          f"{100 * first['leave_here']:.0f}% exit there with {first['changed_here']} disagreements, its head off on {100 * first['head_disagrees']:.1f}%")
(HERE / "tab_breadth.tex").write_text("".join(out)); print("".join(out))
