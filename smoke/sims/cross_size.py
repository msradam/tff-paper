"""Kev-9B with its picked sparse gate against the full Kev-4B, on the same 764 new-task test examples: accuracy of each and
the paired difference, with 98% intervals from resampling examples within tasks and from resampling whole tasks.
The saved answers carry no group key, so the first interval is narrower than the paper's group intervals.

Applies the frozen weights to the saved test answers (no model, no fit), as pertask_test.py does. After the fact: changes no setting.
Run from smoke/: ext/kev/.venv/bin/python sims/cross_size.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent.parent; sys.path.insert(0, str(ROOT)); sys.argv = sys.argv[:1]
import gate_rules as g

def load(s): return np.load(ROOT / "results/a100" / s / "exit_heads_test_new.npz")
big, mid = load("kev-9b"), load("kev-4b")
assert (big["gold"] == mid["gold"]).all() and (big["src"] == mid["src"]).all()   # the same examples, in order
d = json.loads((ROOT / "freeze/kev-9b.json").read_text())["unseen_rules"]["learned, unseen tasks"]   # the tuning picked for Kev-9B
L = big["arg"].shape[1]; c = [l - 1 for l in d["heads"]] + [L - 1]; arg = big["arg"][:, c]
score = 1 / (1 + np.exp(-(g.features(arg, big["top"][:, c]) @ np.array(d["weights"], np.float32) + np.float32(d["bias"]))))
ex, ok = g.exits(arg, score >= d["setting"]); assert (~ok).sum() == 6, (~ok).sum()   # Table 3's count
gate_right = arg[np.arange(len(ex)), ex] == big["gold"]; mid_right = mid["arg"][:, -1] == mid["gold"]; big_right = big["arg"][:, -1] == big["gold"]
diff = gate_right.astype(float) - mid_right.astype(float)
src = big["src"]; tasks = sorted(set(src)); rng = np.random.default_rng(0); idx = {t: np.flatnonzero(src == t) for t in tasks}
def by_example():
    return np.concatenate([rng.choice(idx[t], len(idx[t])) for t in tasks])
def by_task():
    return np.concatenate([idx[t] for t in rng.choice(tasks, len(tasks))])
out = {"examples": int(len(diff)), "kev9b_gate_accuracy": float(gate_right.mean()), "kev4b_full_accuracy": float(mid_right.mean()), "kev9b_full_accuracy": float(big_right.mean()),
       "difference_points": float(100 * diff.mean()), "gate_only_right": int((gate_right & ~mid_right).sum()), "kev4b_only_right": int((~gate_right & mid_right).sum())}
for name, draw in (("interval98_examples", by_example), ("interval98_tasks", by_task)):
    b = [100 * diff[draw()].mean() for _ in range(10000)]; out[name] = [float(np.percentile(b, 1)), float(np.percentile(b, 99))]
out["per_task_difference_points"] = {t: float(100 * diff[src == t].mean()) for t in tasks}
(ROOT / "results/a100/cross_size_test_new.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
