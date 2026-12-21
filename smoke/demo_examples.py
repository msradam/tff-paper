"""Example messages for the talk and the paper's Figure 1(b) (ours, except "refund", which is the example in Kev's model card), run through Kev with the trained exit heads and the tuned learned gate.

Illustrations only, not results: nothing here is timed or scored. The list was fixed before the first run.
Follows EXIT_MODEL, EXIT_BACKEND, EXIT_DEVICE and EXIT_OUT as exit_heads.py does, and reads what exit_heads.py and gate_rules.py
left in EXIT_OUT. It writes nothing unless that folder matches the model (check_heads, check_gate). Run from smoke/, once per model:
    EXIT_MODEL=jaredpalmer/kev-4b@v1.0 EXIT_BACKEND=torch EXIT_DEVICE=cuda EXIT_OUT=results/a100/kev-4b hpc/run.sh python demo_examples.py   # -> $EXIT_OUT/demo_examples.json
"""
import json, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent / "ext" / "kev"))
import gate_rules as g  # noqa: E402
from exit_heads import MODEL, OUT, cache, load_model, pack, saved_readout, splits  # noqa: E402

N_DEV = 20   # familiar questions check_heads re-reads
YN = None
EX = [  # name, message, question, options {name: description} (YN = a yes/no question)
    ("refund", "I was charged twice for order 1182. Please refund one of the charges.", "Which team should handle this?",
     {"billing": "Charges and refunds", "shipping": "Deliveries", "returns": "Exchanges"}),
    ("package", "The tracking page says delivered, but nothing is at my door.", "Which team should handle this?",
     {"billing": "Charges and refunds", "shipping": "Deliveries", "returns": "Exchanges"}),
    ("mixed", "The shoes are too small, and you also charged me for two pairs.", "Which team should handle this?",
     {"billing": "Charges and refunds", "shipping": "Deliveries", "returns": "Exchanges"}),
    ("emotion_easy", "I finally passed my driving test and I can't stop smiling!", "Which emotion does this message express?",
     {"sadness": "", "joy": "", "love": "", "anger": "", "fear": "", "surprise": ""}),
    ("emotion_hard", "I can't believe she moved away without even saying goodbye.", "Which emotion does this message express?",
     {"sadness": "", "joy": "", "love": "", "anger": "", "fear": "", "surprise": ""}),
    ("offensive_yes", "You are a complete idiot and nobody wants you here.", "Is this post offensive?", YN),
    ("offensive_no", "Great game last night, congrats to both teams.", "Is this post offensive?", YN),
    ("offensive_slang", "That movie was sick, I'm dead laughing.", "Is this post offensive?", YN),
    ("policy_ok", "Rule: items can be returned within 30 days of purchase. The customer bought the lamp 12 days ago.", "Can the customer return it?", YN),
    ("policy_late", "Rule: items can be returned within 30 days of purchase. The customer bought the lamp 45 days ago.", "Can the customer return it?", YN),
    ("topic", "The central bank raised interest rates again, and shares fell.", "What is the topic of this news?",
     {"World": "", "Sports": "", "Business": "", "Science and technology": ""}),
]


def check_heads(arg, top, K):
    """Stops the run unless the heads in EXIT_OUT give that folder's saved answers at every layer on the first N_DEV
    familiar questions. -> the largest top-probability difference."""
    z = np.load(OUT / "exit_heads_preds.npz")
    assert (K == z["familiar_K"][:N_DEV]).all(), "the familiar split is not the one the saved run read"
    diff = float(np.abs(top - z["familiar_trained_top"][:N_DEV]).max())
    assert (arg == z["familiar_trained_arg"][:N_DEV]).all() and diff < 3e-3, f"saved heads do not reproduce exit_heads_preds.npz (top probability off by {diff:.1e})"
    return diff


def check_gate(gate, tuned, keys):
    """Stops the run unless the refit gate and the settings read from gate_rules.json give that file's own depth and agreement."""
    for split in ("familiar", "heldout"):
        a, t = g.load(split); fires = g.rules(a, t, gate)
        for f, k in keys.items():
            assert np.allclose(g.point(a, fires[k]), tuned[f][split], atol=1e-9), f"{f} {k[1]} on {split}: {g.point(a, fires[k])}, gate_rules.json has {tuned[f][split]}"


def main():
    from kev.api import SystemOneRequest, to_record
    from kev.model import rows_of
    assert N_DEV + len(EX) <= 50, "cache() compares only its first 50 rows with Kev's own answer"
    trained_on = json.load(open(OUT / "exit_heads.json"))["config"]["model"]   # before the model loads: a wrong folder should cost nothing
    assert trained_on == MODEL, f"{OUT} holds heads trained on {trained_on}, not {MODEL}"
    tok, m = load_model()
    rows = []
    for _, state, q, opts in EX:   # cache() reads a gold label from every row; the examples have none, so each gets one nobody reads
        question = {"type": "noul", "instructions": q, "label": 0} if opts is None else {"type": "choice", "instructions": q, "criteria": opts, "label": next(iter(opts))}
        rows.append({"model": "kev", "state": state, "questions": {"q": question}})
    H, s, K, _, _ = cache(splits()["familiar"][:N_DEV] + rows, tok, m)
    per_layer = saved_readout(m, H, s, K)
    p = pack(per_layer); arg, top = p["arg"], p["top"]
    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))                      # as gate_rules.py fits it: saved per-layer answers only
    tuned = json.load(open(OUT / "gate_rules.json"))["tuned_familiar_0.99"]
    as_key = lambda x: tuple(x) if isinstance(x, list) else x   # gate_rules.py's settings are tuples, which JSON stored as lists
    keys = {f: (f, as_key(tuned[f]["setting"])) for f in ("learned", "threshold", "patience")}
    diff = check_heads(arg[:N_DEV], top[:N_DEV], K[:N_DEV]); check_gate(gate, tuned, keys)
    print(f"check passed for {MODEL} ({arg.shape[1]} layers): Kev's own answer reproduced on all {len(K)} rows; saved heads give exit_heads_preds.npz's "
          f"answers on {N_DEV} familiar questions at every layer (top probability within {diff:.1e}); learned, threshold and patience at "
          f"gate_rules.json's settings give its familiar and held-out depth and agreement", flush=True)
    arg, top = arg[N_DEV:], top[N_DEV:]
    fires = g.rules(arg, top, gate)
    exits = {f: g.exits(arg, fires[k])[0] + 1 for f, k in keys.items()}
    out = []
    for i, (name, state, q, _) in enumerate(EX):
        rec, _ = to_record(SystemOneRequest.model_validate(rows[i]))
        S, _, (r,) = rows_of(m.encode(tok, rec))
        names, a, ex = list(rec["questions"][0]["options"]), arg[i].tolist(), {f: int(x[i]) for f, x in exits.items()}
        e, n_tok = ex["learned"], len(S) + len(r["ids"])
        out.append({"name": name, "message": state, "question": q, "options": names, "tokens": n_tok, "gate_exit": e,
                    "gate_answer": names[a[e - 1]], "full_answer": names[a[-1]], "full_prob": round(float(top[i, -1]), 4),
                    "answers": a, "probs": [layer[N_DEV + i].astype(float).round(4).tolist() for layer in per_layer], "exits": ex})
        print(f"{name:16s} {n_tok:4d} tok | full: {names[a[-1]][:28]:28s} {top[i, -1]:.2f} | gate exit {e:2d}: {names[a[e-1]][:28]:28s} {'same' if a[e-1]==a[-1] else 'DIFFERENT'} | path {''.join(map(str, a))} | {ex}")
    (OUT / "demo_examples.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
