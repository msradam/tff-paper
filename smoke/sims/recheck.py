"""Recheck the rule comparison from the saved per-layer answers with code that shares nothing with gate_rules.py.

1. The frozen scores: each rule's agreement on familiar and on new test examples (test_scores.json), and the drop between the
   two with 98% bootstrap intervals, resampling examples and resampling whole tasks.
2. The learned gate's sensitivity: refit with five seeds, ten times the epochs, and to convergence, and pick the setting from the
   list of 34 or from a fine grid. No setting in the paper comes from here.

Run from smoke/: ext/kev/.venv/bin/python sims/recheck.py > results/a100/recheck.out
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

RES = Path(__file__).parent.parent / "results/a100"
SIZES = ("kev-0.8b", "kev-4b", "kev-9b")
LIST = [round(x, 3) for x in np.linspace(.5, .995, 34)]
FINE = [round(x, 4) for x in np.arange(.5, .99951, .0005)]


def runs(a):
    r = np.ones(a.shape, int)
    for l in range(1, a.shape[1]): r[:, l] = np.where(a[:, l] == a[:, l - 1], r[:, l - 1] + 1, 1)
    return r


def entropy(p, K):
    """Entropy over log K per (example, layer); p stacks every example's K options."""
    out, i = np.zeros((len(K), p.shape[1])), 0
    for q, k in enumerate(K):
        x = np.clip(p[i:i + k].astype(float), 1e-12, 1); x /= x.sum(0); i += k
        out[q] = -(x * np.log(x)).sum(0) / np.log(k)
    return out


def inputs(a, t):
    """The gate's eight inputs and one offset per layer."""
    n, L = a.shape; X, r = np.zeros((n, L, 8 + L)), np.minimum(runs(a), 8) / 8
    for l in range(L):
        b, c = max(l - 1, 0), max(l - 2, 0); same = a[:, l] == a[:, b]
        X[:, l, :8] = np.c_[t[:, l], t[:, b], t[:, c], same, a[:, l] == a[:, c], r[:, l], t[:, :l + 1].max(1), t[:, l] * same]; X[:, l, 8 + l] = 1
    return X


def agree(a, fire):
    fire = fire.copy(); fire[:, -1] = True
    return a[np.arange(len(a)), fire.argmax(1)] == a[:, -1]


def depth(fire):
    fire = fire.copy(); fire[:, -1] = True
    return (fire.argmax(1) + 1).mean() / fire.shape[1]


def adam(X, y, seed, epochs):
    torch.manual_seed(seed); X = torch.tensor(X, dtype=torch.float32); y = torch.tensor(y, dtype=torch.float32)
    lin = torch.nn.Linear(X.shape[1], 1); opt = torch.optim.Adam(lin.parameters(), lr=.05)
    for _ in range(epochs):
        opt.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(lin(X).squeeze(-1), y).backward(); opt.step()
    return lambda Z: torch.sigmoid(lin(torch.tensor(Z, dtype=torch.float32))).squeeze(-1).detach().numpy()


def converged(X, y, l2):
    def f(w):
        z = X @ w; p = 1 / (1 + np.exp(-z))
        return np.mean(np.logaddexp(0, z) - y * z) + l2 * w @ w / 2, X.T @ (p - y) / len(y) + l2 * w
    w = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=3000)).x
    return lambda Z: 1 / (1 + np.exp(-(Z @ w)))


def drop_interval(f, n, ftask, ntask, by_task, R=10000):
    """98% interval of familiar minus new agreement, in points."""
    g = np.random.default_rng(0)
    if not by_task:
        d = g.binomial(len(f), f.mean(), R) / len(f) - g.binomial(len(n), n.mean(), R) / len(n)
    else:
        def boot(ok, task):
            s = np.array([(ok[task == t].sum(), (task == t).sum()) for t in np.unique(task)]); i = g.integers(len(s), size=(R, len(s)))
            return s[i, 0].sum(1) / s[i, 1].sum(1)
        d = boot(f, ftask) - boot(n, ntask)
    return np.percentile(100 * d, [1, 99])


def main():
    out = {}
    for s in SIZES:
        z = np.load(RES / s / "exit_heads_preds.npz"); scores = json.loads((RES / s / "test_scores.json").read_text())
        D = {n: (z[n + "_trained_arg"], z[n + "_trained_top"]) for n in ("train", "familiar")}; task = {}
        E = {}
        for n in ("test_familiar", "test_new"):
            y = np.load(RES / s / f"exit_heads_{n}.npz"); D[n] = (y["arg"], y["top"]); task[n] = y["src"]; E[n] = entropy(y["probs"], y["K"])
        L = D["train"][0].shape[1]; lay = np.arange(1, L + 1)[None]
        X = {n: inputs(*D[n]) for n in D}; a = D["train"][0]
        Xt = X["train"][:, :-1].reshape(-1, 8 + L); yt = (a == a[:, -1:])[:, :-1].reshape(-1).astype(float)
        fits = {f"seed {k}": adam(Xt, yt, k, 300) for k in range(5)} | {"seed 0, 3000 epochs": adam(Xt, yt, 0, 3000)}
        fits |= {f"converged, L2 {l2:g}": converged(Xt, yt, l2) for l2 in (1e-5, 1e-3)}
        gate = {n: fits["seed 0"](X[n]) for n in task}
        fam = scores["familiar"]; new = scores[[k for k in scores if k not in ("model", "familiar")][0]]
        print(f"\n== {s}: agreement on familiar test, on new test, the drop [98% by example] [98% by task]"); out[s] = {"drop": {}, "refits": {}}
        for rule in ("fixed", "threshold", "patience", "entropy", "learned"):
            v = fam[f"default/{rule}"]["setting"]
            ok = {n: agree(D[n][0], {"fixed": lambda: np.broadcast_to(lay == v, D[n][0].shape), "threshold": lambda: (D[n][1] >= v[0]) & (lay >= v[1]),
                                     "patience": lambda: (runs(D[n][0]) >= v[0] + 1) & (lay >= v[1]), "entropy": lambda: (E[n] <= v[0] + 1e-6) & (lay >= v[1]),
                                     "learned": lambda: gate[n] >= v}[rule]()) for n in task}
            f, w = ok["test_familiar"], ok["test_new"]
            for got, want in ((f, fam), (w, new)):                # two-option entropies are rounded in the saved file: allow one example
                assert abs(int((~got).sum()) - want[f"default/{rule}"]["disagree"]) <= (rule == "entropy"), (s, rule)
            iv = [drop_interval(f, w, task["test_familiar"], task["test_new"], b) for b in (False, True)]
            print(f"{rule:10s} {100 * f.mean():5.1f} {100 * w.mean():5.1f}  {100 * (f.mean() - w.mean()):+5.1f}  " + "  ".join(f"[{l:+.1f}, {h:+.1f}]" for l, h in iv))
            out[s]["drop"][rule] = [round(100 * float(x), 2) for x in (f.mean(), w.mean(), *iv[0], *iv[1])]
        print("gate refits: setting, familiar test, new test, new depth"); got = []
        for name, fit in fits.items():
            P = {n: fit(X[n]) for n in ("familiar", "test_familiar", "test_new")}; line = []
            for grid in (LIST, FINE):
                ok = [(depth(P["familiar"] >= t), t) for t in grid if agree(D["familiar"][0], P["familiar"] >= t).mean() >= .99]
                t = min(ok)[1]; f, w = (100 * agree(D[n][0], P[n] >= t).mean() for n in ("test_familiar", "test_new")); got.append((f, w))
                line.append(f"{t:.4f} {f:5.1f} {w:5.1f} {100 * depth(P['test_new'] >= t):5.1f}")
            print(f"  {name:22s} list {line[0]} | fine {line[1]}")
        lo, hi = min(w for _, w in got), max(w for _, w in got); out[s]["refits"] = [round(float(lo), 1), round(float(hi), 1)]
        print(f"  new-task agreement over the refits: {lo:.1f} to {hi:.1f}; below the familiar test in {sum(w < f for f, w in got)} of {len(got)}")
    (RES / "recheck.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
