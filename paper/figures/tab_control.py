"""The appendix's table of the control for unseen-task tuning (tab:control): each rule with few checks, tuned on answers from
heads that had seen the task but not the example (the control) and from heads that had not seen the task, on the new tasks'
development examples. Reads saved answers and saved rules; fits nothing. Run from the repo root:
    uv run --project smoke/ext/kev --extra mlx python paper/figures/tab_control.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "smoke/sims"))
import unseen_gate as u
g, ec = u.g, u.ec

RES = HERE.parents[1] / "smoke/results/a100"; SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
P, out = lambda x: f"\\pilot{{{x}}}", []
assert g.SPLIT == "heldout", "the control is scored on development data only"
ec.LEVEL = 0.98
for m, name in SIZES.items():
    g.OUT = RES / m; arg, top = g.load(g.SPLIT); L = arg.shape[1]; z = np.load(g.OUT / "exit_heads_preds.npz")
    ent = g.entropy(z["heldout_trained_probs"], z["heldout_K"], top); src = g.new_labels()[0].astype(str)
    control, unseen = (json.loads((g.OUT / f).read_text()) for f in ("same_task_gate.json", "unseen_gate.json"))
    for rule in control["rules"]:
        ok = []
        for e in (control["rules"][rule], unseen["rules"][rule]):
            cols = [l - 1 for l in e["heads"]] + [L - 1]
            sc = {"threshold": top, "entropy": ent}[rule][:, cols] if rule != "learned" else 1 / (1 + np.exp(-(g.features(arg[:, cols], top[:, cols]) @ np.array(e["weights"]) + e["bias"])))
            ok.append(u.run(arg, sc, e["heads"], e["setting"], rule, control["costs"])[0].astype(float))
            assert int((1 - ok[-1]).sum()) == e["new"]["disagree"], (m, rule)
        est, lo, hi = ec.interval(100 * (ok[1] - ok[0]), np.zeros(len(src)), src)      # whole tasks resampled
        if rule == "learned": s = control["learned_minus"]["unseen-task gate"]; assert np.allclose([-est, -hi, -lo], [s["points"], *s["interval_whole_tasks"]], atol=0.1), (est, lo, hi, s)
        c, n = control["rules"][rule], unseen["rules"][rule]
        out.append(f"    {name if rule == 'learned' else ''} & {'Learned gate' if rule == 'learned' else rule.capitalize()} & {', '.join(map(str, c['heads']))} & "
                   + " & ".join([P(c["new"]["disagree"]), P(f"{c['new']['predicted_x']:.2f}"), P(n["new"]["disagree"]), P(f"{n['new']['predicted_x']:.2f}"), P(f"${est:+.1f}$ (${lo:+.1f}$, ${hi:+.1f}$)")]) + " \\\\\n")
    out.append("    \\midrule\n" if m != list(SIZES)[-1] else "    \\bottomrule\n")
(HERE / "tab_control.tex").write_text("".join(out)); print("".join(out))
