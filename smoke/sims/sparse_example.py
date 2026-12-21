"""The paper's two support tickets through the sparse gate: its score at each head and where it exits. An illustration.

Run from smoke/; it applies sparse_gate.json's saved weights to demo_examples.json's saved head outputs (no model, no fit):
    EXIT_OUT=results/a100/kev-0.8b uv run --project ext/kev --extra mlx python sims/sparse_example.py > results/a100/kev-0.8b/sparse_example.out
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import entropy_cutoffs as ec

sp = json.loads((g.OUT / "sparse_gate.json").read_text())
W, b, tau, c = np.array(sp["weights"]), sp["bias"], sp["setting"], sp["costs"]


def score(arg, top):
    """[Q, L] answers and top probabilities -> the gate's score at each of its heads, and the exit's column."""
    L = arg.shape[1]
    cols = [l - 1 for l in sp["heads"]] + [L - 1]
    s = torch.sigmoid(torch.from_numpy(g.features(arg[:, cols], top[:, cols]) @ W.astype(np.float32) + np.float32(b))).numpy()
    return s, cols, g.exits(arg[:, cols], s >= tau)


frozen = json.loads((g.Path(g.__file__).parent / "freeze" / f"{g.OUT.name}.json").read_text())["gate"]; every = sp["every_head_same_criterion"]   # the gate with a head after every layer, tuned the same way
def every_head(arg, top): return 1 / (1 + np.exp(-(g.features(arg, top) @ np.array(frozen["weights"]) + frozen["bias"])))


d = ec.load("heldout")                                      # the saved weights must give the saved result before they are used
assert int((~score(d["arg"], d["top"])[2][1]).sum()) == sp["new"]["disagree"], "weights do not reproduce sparse_gate.json"
assert int((~g.exits(d["arg"], every_head(d["arg"], d["top"]) >= every["setting"])[1]).sum()) == every["new"]["disagree"], "the frozen every-head gate does not reproduce its saved result"
for e in json.loads((g.OUT / "demo_examples.json").read_text()):
    if e["name"] not in ("refund", "mixed"): continue
    p = np.array(e["probs"])
    s, cols, (ex, _) = score(p.argmax(1)[None], p.max(1)[None])
    l, n = cols[ex[0]] + 1, ex[0] + 1
    print(f"{e['message']}\n  scores " + ", ".join(f"layer {k}: {v:.3f} ({e['options'][p[k - 1].argmax()].split(':')[0]} {p[k - 1].max():.2f})" for k, v in zip(sp["heads"], s[0]))
          + f"\n  setting {tau}: exits at layer {l} after {n if l < len(p) else n - 1} check(s), answers {e['options'][p[l - 1].argmax()].split(':')[0]}, "
            f"full model {e['full_answer'].split(':')[0]}; predicted {l * c['layer_ms'] + n * c['head_and_read_ms']:.2f} of {c['full_pass_ms']:.2f} ms")
    k = g.exits(p.argmax(1)[None], every_head(p.argmax(1)[None], p.max(1)[None]) >= every["setting"])[0][0] + 1
    print(f"  a head after every layer, setting {every['setting']}: exits at layer {k} after {min(k, len(p) - 1)} check(s); predicted {k * (c['layer_ms'] + c['head_and_read_ms']):.2f} ms")
