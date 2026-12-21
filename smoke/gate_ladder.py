"""The learned-gate ladder: what should a learned gate read to stay right on new tasks?

One classifier (logistic regression, trained as gate_rules.fit_gate trains today's gate) on the same train questions and
label ("this layer already gives the final layer's answer"), with one kind of input added at each step:
    1  today's 8 confidence numbers and the layer (gate_rules.features)
    2  + the gap between the top two options, entropy / log K, and how far the option probabilities moved since the last layer
    3  + a text score: a word-count ridge regression that reads the question and predicts how many layers it needs
    4  + a probe score: per layer, a logistic regression on the hidden state (top PCA components) predicting agreement
Text and probe scores for train questions come from models that never saw that question's task (folds by task), so the
gate cannot learn to trust them more than they deserve on a task it has not seen. Step 4 runs only if exit_heads.py
saved cache/decide.npz. Each step's cutoff is tuned on the familiar split to 99% agreement over a grid of its own score
quantiles, then scored on the new tasks, for 5 seeds. Exploratory: no step replaces the paper's main gate.

Run from smoke/ (EXIT_OUT picks another model's results, as for gate_rules.py; EXIT_LIMIT must match that run's):
    uv run --project ext/kev --extra mlx python gate_ladder.py            # -> gate_ladder.json in that folder
"""
import json, re, zlib

import numpy as np
import torch

import gate_rules as g

TARGET, SEEDS, FOLDS, PCS, BUCKETS = 0.99, range(5), 5, 64, 2 ** 14


# ---------------------------------------------------------------- inputs

def split_data(name):
    """-> arg, top [Q, L], probs [sum K, L], K, src for a dev split: "train", "familiar" or "heldout"."""
    z = np.load(g.OUT / "exit_heads_preds.npz")
    return (z[f"{name}_trained_arg"], z[f"{name}_trained_top"], z[f"{name}_trained_probs"].astype(np.float32),
            z[f"{name}_K"], z[f"{name}_src"])


def shape_inputs(probs, K):
    """Per (question, layer): gap between the top two probabilities, entropy / log K, and total variation distance to the
    previous layer's probabilities (0 at the first layer) -> [Q, L, 3]."""
    out = np.zeros((len(K), probs.shape[1], 3), np.float32)
    at = 0
    for q, k in enumerate(K):
        p = probs[at:at + k]; at += k
        srt = np.sort(p, 0)
        out[q, :, 0] = srt[-1] - (srt[-2] if k > 1 else 0)
        out[q, :, 1] = -(p * np.log(np.clip(p, 1e-12, 1))).sum(0) / np.log(k) if k > 1 else 0
        out[q, 1:, 2] = 0.5 * np.abs(p[:, 1:] - p[:, :-1]).sum(0)
    return out


def oracle_depth(arg):
    """Share of layers the best possible exit runs: the first layer from which the answer never changes again."""
    same = arg == arg[:, -1:]
    settled = np.flip(np.logical_and.accumulate(np.flip(same, 1), 1), 1)   # this layer and every later one agree
    return (settled.argmax(1) + 1) / arg.shape[1]


def task_folds(src):
    """Fold of each question, whole tasks per fold, the same on every machine."""
    return np.array([zlib.crc32(str(s).encode()) % FOLDS for s in src])


def bag_of_words(texts):
    """Hashed counts of lower-case words and word pairs, log(1 + count), rows scaled to length 1 -> [n, BUCKETS]."""
    X = np.zeros((len(texts), BUCKETS), np.float32)
    for i, t in enumerate(texts):
        w = re.findall(r"[a-z0-9']+", t.lower())
        for tok in w + [a + " " + b for a, b in zip(w, w[1:])]:
            X[i, zlib.crc32(tok.encode()) % BUCKETS] += 1
    X = np.log1p(X)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def ridge(Xtr, y, lam):
    """Ridge regression in its dual form (fewer questions than buckets) -> predict function."""
    mu = y.mean()
    a = np.linalg.solve(Xtr @ Xtr.T + lam * np.eye(len(Xtr)), y - mu)
    w = Xtr.T @ a
    return lambda X: X @ w + mu


def text_scores(texts, target, src, others):
    """Text score for the train questions (each from a model that did not see its task) and for each split in `others`
    (from a model on all train questions). The ridge strength is the one with the lowest out-of-task error."""
    X = bag_of_words(texts); fold = task_folds(src)
    def cross_fit(lam):
        out = np.zeros(len(X))
        for f in range(FOLDS):
            m = fold == f
            if m.any() and (~m).any(): out[m] = ridge(X[~m], target[~m], lam)(X[m])
        return out
    lam = min((0.1, 1.0, 10.0), key=lambda l: ((cross_fit(l) - target) ** 2).mean())
    full = ridge(X, target, lam)
    return cross_fit(lam), {n: full(bag_of_words(t)) for n, t in others.items()}, lam


def logistic(X, y, epochs=300, seed=0):
    """Logistic regression trained as gate_rules.fit_gate trains today's gate -> probability function."""
    torch.manual_seed(seed)
    X, y = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    lin = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    for _ in range(epochs):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(X).squeeze(-1), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda Z: torch.sigmoid(lin(torch.from_numpy(Z))).squeeze(-1).detach().numpy()


def probe_scores(H, agree, src, others):
    """Per layer: PCA of the train hidden states (fit on train only), then a logistic regression on the top PCS components
    predicting agreement. -> train scores (out of task), {split: scores}, each [Q, L]."""
    Q, L, _ = H.shape; fold = task_folds(src)
    tr = np.zeros((Q, L), np.float32); out = {n: np.zeros((len(h), L), np.float32) for n, h in others.items()}
    for l in range(L - 1):
        x = H[:, l].astype(np.float32); mu = x.mean(0)
        _, _, Vt = np.linalg.svd(x - mu, full_matrices=False)
        proj = lambda z: (z.astype(np.float32) - mu) @ Vt[:PCS].T
        P = proj(x); sd = P.std(0) + 1e-6; P /= sd
        for f in range(FOLDS):
            m = fold == f
            if m.any() and (~m).any(): tr[m, l] = logistic(P[~m], agree[~m, l], epochs=200)(P[m])
        full = logistic(P, agree[:, l], epochs=200)
        for n, h in others.items(): out[n][:, l] = full(proj(h[:, l]) / sd)
    for a in (tr, *out.values()): a[:, -1] = 1                        # the last layer is the full model's answer
    return tr, out


# ---------------------------------------------------------------- the ladder

def tune(score, arg):
    """Lowest familiar depth reaching TARGET agreement over the score's own quantiles -> cutoff (inf if none does)."""
    grid = np.unique(np.quantile(score[:, :-1], np.linspace(0.5, 1, 201)))
    best = (np.inf, np.inf)
    for t in grid:
        d, a = g.point(arg, score >= t)
        if a >= TARGET and d < best[0]: best = (d, t)
    return best[1]


def outcome(arg, fire, gold=None):
    ex, ok = g.exits(arg, fire)
    r = {"depth": float(((ex + 1) / arg.shape[1]).mean()), "agree": float(ok.mean())}
    if gold is not None: r["accuracy"] = float((arg[np.arange(len(arg)), ex] == gold).mean())
    return r, ex, ok


def self_check():
    p = np.array([[0.9, 0.5], [0.1, 0.5], [0.7, 0.7], [0.1, 0.3], [0.1, 0.0], [0.1, 0.0]], np.float32)
    s = shape_inputs(p, np.array([2, 4]))
    assert np.allclose(s[0, :, 0], [0.8, 0.0]) and np.allclose(s[0, 1, 1], 1.0) and np.allclose(s[0, 1, 2], 0.4)
    assert np.allclose(s[1, 0, 1], 1.3568 / 2, atol=1e-3) and np.allclose(s[1, 0, 0], 0.6)
    assert oracle_depth(np.array([[0, 1, 1, 1], [2, 2, 0, 2]])).tolist() == [0.5, 1.0]
    X = bag_of_words(["a b", "a b", "c d"]); assert np.allclose(X[0], X[1]) and not np.allclose(X[0], X[2])
    f = ridge(np.eye(3, dtype=np.float32), np.array([1.0, 2.0, 3.0]), 1e-6); assert np.allclose(f(np.eye(3)), [1, 2, 3], atol=1e-4)


def main():
    self_check()
    names = ("train", "familiar", "heldout")
    D = {n: split_data(n) for n in names}
    gold = dict(np.load(g.OUT / "exit_heads_preds.npz")); gold = {n: gold[f"{n}_gold"] for n in names}
    agree = {n: D[n][0] == D[n][0][:, -1:] for n in names}
    base = {n: g.features(D[n][0], D[n][1]) for n in names}
    extra = {n: shape_inputs(D[n][2], D[n][3]) for n in names}

    from exit_heads import splits                                     # the questions, in the order exit_heads.py ran them
    from kev.api import SystemOneRequest, to_record
    def text(row):
        rec, _ = to_record(SystemOneRequest.model_validate(row)); (q,) = rec["questions"]
        return "\n".join([rec["state"], q["instr"], *q["options"]])
    texts = {n: [text(r) for r in rows] for n, rows in splits().items()}
    assert all(len(texts[n]) == len(D[n][0]) for n in names), "questions do not match the saved run; set the same EXIT_LIMIT"
    tr_text, other_text, lam = text_scores(texts["train"], oracle_depth(D["train"][0]), D["train"][4],
                                           {n: texts[n] for n in ("familiar", "heldout")})
    tscore = {"train": tr_text, **other_text}

    steps = {1: {n: base[n] for n in names},
             2: {n: np.concatenate([base[n], extra[n]], -1) for n in names},
             3: {n: np.concatenate([base[n], extra[n], np.broadcast_to(tscore[n][:, None, None], (*base[n].shape[:2], 1))], -1) for n in names}}
    decide = g.OUT / "cache" / "decide.npz"
    if decide.exists():
        Hd = np.load(decide)
        tr_probe, other_probe = probe_scores(Hd["train"], agree["train"], D["train"][4], {n: Hd[n] for n in ("familiar", "heldout")})
        pscore = {"train": tr_probe, **other_probe}
        steps[4] = {n: np.concatenate([steps[3][n], pscore[n][..., None]], -1).astype(np.float32) for n in names}
    else:
        print(f"no {decide}: step 4 (hidden-state probe) skipped")

    report = {"target": TARGET, "text_ridge_strength": lam, "oracle_depth": {n: float(oracle_depth(D[n][0]).mean()) for n in names},
              "steps": {}}
    src_h = D["heldout"][4]
    for k, X in steps.items():
        runs = []
        for seed in SEEDS:
            Xtr = X["train"][:, :-1].reshape(-1, X["train"].shape[-1])
            gate = logistic(np.ascontiguousarray(Xtr, np.float32), agree["train"][:, :-1].reshape(-1), seed=seed)
            sc = {n: gate(np.ascontiguousarray(X[n], np.float32).reshape(-1, X[n].shape[-1])).reshape(X[n].shape[:2]) for n in ("familiar", "heldout")}
            t = tune(sc["familiar"], D["familiar"][0])
            fam, _, _ = outcome(D["familiar"][0], sc["familiar"] >= t, gold["familiar"])
            held, ex, ok = outcome(D["heldout"][0], sc["heldout"] >= t, gold["heldout"])
            L = D["heldout"][0].shape[1]
            per_task = {str(s): {"depth": float(((ex[src_h == s] + 1) / L).mean()), "agree": float(ok[src_h == s].mean())}
                        for s in np.unique(src_h)}
            runs.append({"seed": seed, "cutoff": float(t), "familiar": fam, "heldout": held,
                         "drop": fam["agree"] - held["agree"], "per_task": per_task})
        report["steps"][k] = runs
        h = [r["heldout"] for r in runs]
        print(f"step {k}: familiar agree {np.mean([r['familiar']['agree'] for r in runs]):.3f} | new tasks depth "
              f"{np.mean([x['depth'] for x in h]):.3f} agree {np.mean([x['agree'] for x in h]):.3f} "
              f"(seeds {min(x['agree'] for x in h):.3f} to {max(x['agree'] for x in h):.3f}) accuracy {np.mean([x['accuracy'] for x in h]):.3f}", flush=True)
    (g.OUT / "gate_ladder.json").write_text(json.dumps(report, indent=1))
    print(f"-> {g.OUT / 'gate_ladder.json'}")


if __name__ == "__main__":
    main()
