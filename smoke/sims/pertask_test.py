"""Disagreements with the full model on each new task of the test split, for the frozen gates. Writes the appendix's per-task table.

Applies the weights in freeze/ to the saved test answers (no model, no fit) and checks each total against test_scores.json.
Run from smoke/: ext/kev/.venv/bin/python sims/pertask_test.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent.parent; sys.path.insert(0, str(ROOT)); sys.argv = sys.argv[:1]
import gate_rules as g

NAMES = {"emotion": "Emotion", "mmlu": "MMLU", "paws": "PAWS", "qnli": "QNLI", "sciq": "SciQ", "tweet_offensive": "Offensive tweets",
         "contrastive_authorization": "Policy: authorization", "contrastive_deadline": "Policy: deadline", "composition_final_combination": "Rules: combination",
         "composition_final_exception": "Rules: exception", "composition_final_negation": "Rules: negation"}
col, n = {}, {}
for s in ("kev-0.8b", "kev-4b", "kev-9b"):
    fr, res = json.loads((ROOT / f"freeze/{s}.json").read_text()), ROOT / "results/a100" / s
    z, scores = np.load(res / "exit_heads_test_new.npz"), json.loads((res / "test_scores.json").read_text())["new"]
    L, src = z["arg"].shape[1], z["src"]; assert set(src) == set(NAMES)
    n = {t: int((src == t).sum()) for t in NAMES}
    for key, d in (("default/learned", fr["gate"] | {"heads": range(1, L), "setting": 0.98}), ("sparse_gate/learned", fr["sparse_gate"]), ("learned, unseen tasks", fr["unseen_rules"]["learned, unseen tasks"])):
        c = [l - 1 for l in d["heads"]] + [L - 1]; arg = z["arg"][:, c]
        score = 1 / (1 + np.exp(-(g.features(arg, z["top"][:, c]) @ np.array(d["weights"], np.float32) + np.float32(d["bias"]))))
        ok = g.exits(arg, score >= d["setting"])[1]
        assert (~ok).sum() == scores[key]["disagree"], (s, key)
        col[s, key] = {t: int((~ok[src == t]).sum()) for t in NAMES}
COLS = [(s, k) for k in ("default/learned", "sparse_gate/learned") for s in ("kev-0.8b", "kev-4b", "kev-9b")] + [("kev-9b", "learned, unseen tasks")]
row = lambda name, vals: f"    {name} & " + " & ".join(map(str, vals)) + " \\\\\n"
(ROOT.parent / "paper/figures/tab_pertask.tex").write_text("".join(row(NAMES[t], [n[t]] + [col[c][t] for c in COLS]) for t in NAMES)
    + "    \\midrule\n" + row("All", [sum(n.values())] + [sum(col[c].values()) for c in COLS]) + "    \\bottomrule\n")
print("totals", [sum(col[c].values()) for c in COLS])
