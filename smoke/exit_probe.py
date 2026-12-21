"""Zero-training early-exit probe for two open decision models.

Applies each model's own final readout (final norm + its head) to the hidden state after every layer, then asks:
at what depth does the model already give its final answer, and what would a confidence gate on those raw
intermediate probabilities buy? No exit heads are trained (baselines B2 and B3 in the project report).

Run from this directory:
    uv run --project ext/kev --extra mlx python exit_probe.py --n 300
"""
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent / "ext" / "kev"))
from kev.checkpoint import LoadOptions, load as load_kev  # noqa: E402
from kev.model import encode, rows_of  # noqa: E402

OUT = Path(__file__).parent / "results"
KEV = "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f"   # the Hub revision every pilot number came from
REV = {"dair-ai/emotion": "cab853a1dbdf4c42c2b3ef2173804746df8825fe",   # the revision transfer-v4 draws its Emotion rows from
       "fancyzhx/ag_news": "eb185aade064a813bc0b7f42de02595523103ca4",
       "legacy-datasets/banking77": "f54121560de48f2852f90be299010d1d6dc612ec",
       "nyu-mll/glue": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
       "kaivoss/system-one-270m": "a9572e32bbd8b79c03add60d708e505667ff4c9a"}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
THRESHOLDS = (0.8, 0.9, 0.95, 0.99)


# ---------------------------------------------------------------- data

def tasks(n, seed=0):
    """-> {name: (question, option names, [(text, gold index)])}, n items each, sampled with a fixed seed."""
    def sample(ds, text_key, label_key):
        idx = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
        return [(ds[i][text_key], int(ds[i][label_key])) for i in idx]
    b77 = load_dataset("legacy-datasets/banking77", split="test", revision=REV["legacy-datasets/banking77"])
    return {
        "sst2": ("What is the sentiment of this movie review?", ["negative", "positive"],
                 sample(load_dataset("nyu-mll/glue", "sst2", split="validation", revision=REV["nyu-mll/glue"]), "sentence", "label")),
        "ag_news": ("What is the topic of this news article?", ["World", "Sports", "Business", "Science and technology"],
                    sample(load_dataset("fancyzhx/ag_news", split="test", revision=REV["fancyzhx/ag_news"]), "text", "label")),
        "banking77": ("Which banking request is the customer making?",
                      [s.replace("_", " ") for s in b77.features["label"].names], sample(b77, "text", "label")),
    }


# ---------------------------------------------------------------- per-layer readouts

def capture(layers):
    """Forward hooks that keep each decoder layer's output hidden state; returns (store, handles)."""
    store = []
    def hook(_, __, out): store.append(out[0] if isinstance(out, tuple) else out)
    return store, [l.register_forward_hook(hook) for l in layers]


class Kev:
    """Kev-0.8B: pointer head over option-closing tokens, read at every layer through the final norm."""
    name = "kev-0.8b"

    def __init__(self):
        self.tok, self.m = load_kev(KEV, "cpu", LoadOptions(dtype=torch.float32, temperature=1.0, backend="torch"))
        self.layers, self.norm = self.m.lm.layers, self.m.lm.norm

    @torch.no_grad()
    def layer_probs(self, text, question, options):
        enc = encode(self.tok, {"state": text, "questions": [{"instr": question, "options": options, "label": 0}]})
        S, Sp, (r,) = rows_of(enc)
        ids, pos = torch.tensor([S + r["ids"]]), torch.tensor([Sp + r["pos"]])
        d, oi = len(S) + r["decide"], [len(S) + o for o in r["opts"]]
        store, hs = capture(self.layers)
        try:
            final = self.m.lm(input_ids=ids, position_ids=pos).last_hidden_state[0].float()
        finally:
            for h in hs: h.remove()
        probs = [F.softmax(self.m.head(self.norm(h)[0][d].float(), self.norm(h)[0][oi].float()), -1) for h in store]
        ref = F.softmax(self.m.head(final[d], final[oi]), -1)
        assert torch.allclose(probs[-1], ref, atol=1e-4), "last-layer readout does not reproduce the model's own output"
        return torch.stack(probs).numpy()


class Kaivoss:
    """system-one-270m: softmax over the first n letter logits at the answer position, read at every layer."""
    name = "system-one-270m"
    max_options = len(LETTERS)

    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("kaivoss/system-one-270m", revision=REV["kaivoss/system-one-270m"])
        self.m = AutoModelForCausalLM.from_pretrained("kaivoss/system-one-270m", revision=REV["kaivoss/system-one-270m"], dtype=torch.float32).eval()
        self.layers, self.norm = self.m.model.layers, self.m.model.norm
        self.letter_ids = [self.tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]

    @torch.no_grad()
    def layer_probs(self, text, question, options):
        body = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
        prompt = f"<state>\n{text}\n</state>\n\nQuestion: {question}\nOptions:\n{body}\n\nAnswer with one letter.\nAnswer:"
        chat = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ids = torch.tensor([self.tok.encode(chat, add_special_tokens=False)])
        sel = torch.tensor(self.letter_ids[: len(options)])
        store, hs = capture(self.layers)
        try:
            logits = self.m(input_ids=ids, logits_to_keep=1).logits[0, -1]
        finally:
            for h in hs: h.remove()
        probs = [F.softmax(self.m.lm_head(self.norm(h)[0, -1]).index_select(0, sel), -1) for h in store]
        assert torch.allclose(probs[-1], F.softmax(logits.index_select(0, sel), -1), atol=1e-4), "last-layer readout mismatch"
        return torch.stack(probs).numpy()


# ---------------------------------------------------------------- metrics

def ece(conf, correct, bins=10):
    """Expected calibration error with equal-width confidence bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[which == b].mean() - correct[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def summarize(P, gold):
    """P: [N, L, K] per-layer probabilities. -> dict of the probe's numbers."""
    N, L, _ = P.shape
    arg, top = P.argmax(-1), P.max(-1)                 # [N, L]
    final = arg[:, -1]
    agree = arg == final[:, None]
    first_match = agree.argmax(1)                      # earliest layer whose answer equals the final one
    settled = L - np.fliplr(~agree).argmax(1)          # earliest layer from which every later layer agrees
    settled[agree.all(1)] = 0
    gates = {}
    for t in THRESHOLDS:
        hit = top >= t
        exit_at = np.where(hit.any(1), hit.argmax(1), L - 1)
        chosen = arg[np.arange(N), exit_at]
        gates[str(t)] = {"layer_fraction": float(((exit_at + 1) / L).mean()),
                         "agreement": float((chosen == final).mean()), "accuracy": float((chosen == gold).mean())}
    return {
        "n": int(N), "layers": int(L),
        "accuracy": float((final == gold).mean()),
        "ece_raw": ece(top[:, -1], final == gold),
        "agreement_by_layer": agree.mean(0).round(4).tolist(),
        "accuracy_by_layer": (arg == gold[:, None]).mean(0).round(4).tolist(),
        "oracle_exit_fraction": {q: float(np.quantile((first_match + 1) / L, q)) for q in (0.25, 0.5, 0.75)} | {"mean": float(((first_match + 1) / L).mean())},
        "settled_fraction": {q: float(np.quantile((settled + 1) / L, q)) for q in (0.25, 0.5, 0.75)} | {"mean": float(((settled + 1) / L).mean())},
        "raw_confidence_gate": gates,
    }


def self_check():
    """The smallest checks that fail if the metric logic breaks."""
    rng = np.random.default_rng(0)
    c = rng.uniform(0, 1, 20000)
    assert ece(c, rng.uniform(0, 1, 20000) < c) < 0.02, "a calibrated toy should have near-zero ECE"
    assert abs(ece(np.full(1000, 0.9), np.arange(1000) < 500) - 0.4) < 1e-9, "90% confidence at 50% accuracy is ECE 0.4"
    P = np.zeros((2, 4, 2)); P[..., 0] = [[0.9, 0.2, 0.8, 0.7], [0.3, 0.3, 0.4, 0.2]]; P[..., 1] = 1 - P[..., 0]
    s = summarize(P, np.array([0, 1]))
    assert s["agreement_by_layer"] == [1.0, 0.5, 1.0, 1.0] and s["settled_fraction"]["mean"] == (3 / 4 + 1 / 4) / 2
    assert s["raw_confidence_gate"]["0.8"]["agreement"] == 1.0 and s["raw_confidence_gate"]["0.8"]["layer_fraction"] == (1 / 4 + 4 / 4) / 2


def plot(results, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 3.6), squeeze=False)
    for ax, (model, by_task) in zip(axes[0], results.items()):
        for task, s in by_task.items():
            x = np.arange(1, s["layers"] + 1) / s["layers"]
            ax.plot(x, s["agreement_by_layer"], marker=".", label=f"{task} (acc {s['accuracy']:.2f})")
        ax.set(title=model, xlabel="fraction of layers run", ylabel="agrees with final answer", ylim=(0, 1.02))
        ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--models", default="kaivoss,kev")
    args = ap.parse_args()
    self_check()
    torch.set_num_threads(8)
    OUT.mkdir(exist_ok=True)
    data = tasks(args.n)
    results = {}
    for key in args.models.split(","):
        model = {"kev": Kev, "kaivoss": Kaivoss}[key]()
        results[model.name] = {}
        for task, (question, options, items) in data.items():
            if len(options) > getattr(model, "max_options", 255): continue
            t0 = time.time()
            P = np.stack([model.layer_probs(text, question, options) for text, _ in items])
            gold = np.array([g for _, g in items])
            s = summarize(P, gold) | {"seconds": round(time.time() - t0, 1)}
            results[model.name][task] = s
            np.save(OUT / f"{model.name}_{task}_probs.npy", P)
            print(f"{model.name:16s} {task:10s} acc {s['accuracy']:.3f}  ECE {s['ece_raw']:.3f}  "
                  f"oracle exit median {s['oracle_exit_fraction'][0.5]:.2f}  settled median {s['settled_fraction'][0.5]:.2f}  "
                  f"gate@0.9 layers {s['raw_confidence_gate']['0.9']['layer_fraction']:.2f} agree {s['raw_confidence_gate']['0.9']['agreement']:.3f}  "
                  f"({s['seconds']}s)", flush=True)
        (OUT / "summary.json").write_text(json.dumps(results, indent=1, default=str))
    plot(results, OUT / "agreement_by_layer.png")


if __name__ == "__main__":
    main()
