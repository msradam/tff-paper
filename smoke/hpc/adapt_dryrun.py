"""hpc/adapt.sbatch on a laptop in about three minutes, with no model and no real results.

Writes made-up results for a model of any depth to a temporary folder laid out like smoke/ (per-layer answers, exit heads and
a hidden-state cache shaped like exit_heads.py's, and a new-task dev file shaped like transfer-v4's), tunes the rules on them
with gate_rules.py, then runs the job's small mode there on 10 draws. It checks the plumbing only: that every script follows
EXIT_OUT, takes the layer count from the data and finds what the script before it wrote. The numbers mean nothing, and no
real result or eval file is read or written.

It then runs the job again with SPLIT=devcheck (the development questions under a throwaway name) and checks that every file it
writes matches the development run's. Run from smoke/ before a change to the sims or to adapt.sbatch costs GPU hours:
    uv run --project ext/kev --extra mlx python hpc/adapt_dryrun.py        # 32 layers, as Kev-4B and Kev-9B
    uv run --project ext/kev --extra mlx python hpc/adapt_dryrun.py 24     # any other depth
H4_DEVICE=mps runs the head retraining on an Apple-silicon GPU, the nearest test of the job's H4_DEVICE=cuda.
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import torch

SMOKE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SMOKE))
import exit_heads as eh  # noqa: E402
import gate_rules as g  # noqa: E402
from kev.model import PointerHead  # noqa: E402

# Eleven new tasks, six of them with 80 questions or more, as in transfer-v4 dev. The small ones are larger than the real
# 32 to 40 so that 10 draws of 20 labels leave every question unlabeled at least once, which dev_intervals.py needs.
TASKS, DRAWS = (100,) * 6 + (60,) * 5, "10"
D, DP = 32, 8                                              # hidden size and pointer size, small


def made_up(root, out, L, seed=0):
    """A folder `root` laid out like smoke/, with the files the adaptation scripts read under root/out."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    final = PointerHead(D, dp=DP).eval()
    heads = []
    for l in range(L - 1):                                 # exit heads: the final head, off by a little
        h = PointerHead(D, dp=DP).eval()
        h.load_state_dict({k: v + 0.002 * torch.randn_like(v) for k, v in final.state_dict().items()})
        heads.append(h)
    # Early layers' states are far from the final layer's and late ones close, so agreement with the final layer rises
    # with depth and every rule reaches 99% somewhere; no exit layer equals the final one, so every head has a loss to lower.
    noise = np.r_[np.geomspace(2, 0.004, L - 1), 0][None, :, None]
    preds, sets = {}, {}
    for name, n in (("train", 400), ("familiar", 300), ("heldout", sum(TASKS))):
        K = rng.integers(2, 6, n); start = np.cumsum(K + 1) - (K + 1)
        last = 3 * rng.normal(size=(int((K + 1).sum()), 1, D))
        H = (last + noise * rng.normal(size=(len(last), L, D))).astype(np.float16)
        p = eh.pack([eh.readout([*heads, final][l], torch.from_numpy(H[:, l].astype(np.float32)), start, K) for l in range(L)])
        gold = rng.integers(0, K)
        preds |= {f"{name}_trained_{k}": v for k, v in p.items()} | {f"{name}_gold": gold, f"{name}_K": K}
        sets[name] = (H, start, K, gold)
    src = np.repeat([f"task{i:02d}" for i in range(len(TASKS))], TASKS)
    out = root / out; (out / "cache").mkdir(parents=True)
    np.savez(out / "exit_heads_preds.npz", **preds, heldout_src=src)
    # A sparse gate for dev_intervals.py's fifth comparison: three heads and the last layer, firing on the top probability.
    at = [L // 4, L // 2, 3 * L // 4]
    n_features = g.features(*(preds[f"train_trained_{k}"][:1, [l - 1 for l in at] + [L - 1]] for k in ("arg", "top"))).shape[2]
    (out / "sparse_gate.json").write_text(json.dumps({"heads": at, "weights": [10.0] + [0.0] * (n_features - 1), "bias": -7.0,
                                                      "costs": {"layer_ms": 1.0, "head_and_read_ms": 0.2}}))
    torch.save({l: h.state_dict() for l, h in enumerate(heads)}, out / "exit_heads.pt")
    H, start, K, gold = sets["heldout"]
    # The same questions under the throwaway name devcheck (SPLIT=devcheck), as the freeze's dry run scores them.
    np.savez(out / "exit_heads_devcheck.npz", arg=preds["heldout_trained_arg"], top=preds["heldout_trained_top"], probs=preds["heldout_trained_probs"],
             K=K, gold=gold, src=src)
    np.savez(out / "cache" / "heldout.npz", H=H, start=start, K=K, gold=gold, src=src, head_temperature=1.0,
             **{f"head24_{k}": v.numpy() for k, v in final.state_dict().items()})
    shutil.copy(out / "cache" / "heldout.npz", out / "cache" / "devcheck.npz")
    dev = root / "ext/kev/evals/v4/transfer-v4"; dev.mkdir(parents=True)
    with open(dev / "development.jsonl", "w") as f:        # one question per record; the first 16 of each task come in pairs
        for i, t in enumerate(src):
            j = i - int(np.argmax(src == t))
            meta = {"group_id": f"{t}-{j // 2 if j < 16 else j}", "variant": "clean"}
            f.write(json.dumps({"questions": {"q": {"src": t}}, "_meta": meta}) + "\n")
    for name in ("gate_rules.py", "gate_ladder.py", "entropy_cutoffs.py", "exit_heads.py", "exit_probe.py", "sims", "hpc"):
        (root / name).symlink_to(SMOKE / name)


def main():
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        made_up(root, "results/a100/made-up", L)
        env = os.environ | {"MODEL": "nobody/made-up@v0", "SMALL": "1", "DRAWS": DRAWS, "RUNNER": "", "SLURM_SUBMIT_DIR": str(root),
                            "H4_DEVICE": os.environ.get("H4_DEVICE", "cpu"),      # H4_DEVICE=mps tries the GPU path on Apple silicon
                            "JOBS": os.environ.get("JOBS", "2"),                # h3_refit.py's worker processes
                            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}   # the job's `python` is this one
        subprocess.run([sys.executable, "gate_rules.py"], cwd=root, check=True, stdout=subprocess.DEVNULL,
                       env=env | {"EXIT_OUT": "results/a100/made-up"})
        subprocess.run(["bash", "hpc/adapt.sbatch"], cwd=root, check=True, env=env)
        # Then the same job on the development questions under the name devcheck: SPLIT must route every script to its own
        # files and give the same arrays (the paper's freeze runs this job on test_new the same way).
        subprocess.run(["bash", "hpc/adapt.sbatch"], cwd=root, check=True, stdout=subprocess.DEVNULL,
                       env=env | {"SPLIT": "devcheck", "FILE": "ext/kev/evals/v4/transfer-v4/development.jsonl"})
        check = root / "results/adapt_check/made-up"
        twins = sorted(p for p in check.rglob("*_devcheck.npz") if not p.is_symlink())
        for t in twins:
            a, b = np.load(t), np.load(t.with_name(t.name.replace("_devcheck", "")))
            same = all(np.allclose(a[k], b[k], atol=1e-6, equal_nan=True) if a[k].dtype.kind == "f" else (a[k] == b[k]).all() for k in b.files)
            assert same, f"{t.name} differs from the development run's file"
        print(f"devcheck run: {len(twins)} files, each the same as the development run's")
        made = sorted(str(p.relative_to(check)) for p in check.rglob("*") if p.is_file() and not p.is_symlink())
        print(f"{L} layers: adapt.sbatch ran every script and wrote {len(made)} files:\n  " + "\n  ".join(made))


if __name__ == "__main__":
    main()
