# Thinking, Fast and Faster: code

Scripts for the report "Thinking, Fast and Faster: Early Exit for Decision Models on New Tasks" by Adam Munawar Rahman, Tomer Ben-Yaakov, Prajanya Gupta and Aryan Thepade (New York University).

The report adds exit heads and a learned exit rule (the sparse gate) to the Kev decision models at three sizes (Kev-0.8B, 4B and 9B) and times them on Nvidia A100 GPUs. This repository holds the scripts that trained the heads, tuned and timed the rules, and drew the tables and figures. It holds no model weights, datasets or saved results.

## Layout

| Path | What it holds |
| --- | --- |
| `smoke/exit_heads.py` | Trains one exit head per layer and saves every layer's answers |
| `smoke/gate_rules.py`, `smoke/gate_ladder.py`, `smoke/entropy_cutoffs.py` | The exit rules (fixed layer, threshold, patience, entropy, learned gate) and their settings |
| `smoke/exit_timing_torch.py` | The serving loop with CUDA graphs, timed one request at a time |
| `smoke/exit_timing_batched.py`, `smoke/exit_timing_parallel.py`, `smoke/exit_timing_procs.py` | Batched, back-to-back and parallel serving |
| `smoke/breadth.py` | The outside datasets |
| `smoke/freeze.py`, `smoke/freeze/` | The settings fixed before the test split was scored |
| `smoke/sims/` | Offline analyses on saved answers: choosing the layers, the rehearsal and tuning with tasks left out (`unseen_gate.py`), adapting with answers (`h3_*.py`, `h4_*.py`), intervals (`dev_intervals.py`), per-task counts (`pertask_test.py`) |
| `smoke/hpc/` | Environment setup and job scripts for a Slurm cluster or a single rented GPU machine |
| `paper/figures/` | Scripts that draw the report's figures and write its table rows |

## Running

The scripts expect Kev's repository at `smoke/ext/kev`, which supplies the models, the data splits and the Python environment:

```sh
git clone https://github.com/jaredpalmer/kev smoke/ext/kev
cd smoke
bash hpc/setup_pod.sh                              # builds the environment on a Linux machine with an Nvidia GPU
SLURM_SUBMIT_DIR=$PWD bash hpc/check.sbatch        # a 20-example check of the whole pipeline
```

Each script's docstring gives its own command line and the files it reads and writes. Results go under `smoke/results/`, which the scripts create.

The report's speed numbers are from A100-SXM4 machines in bfloat16 with PyTorch 2.8 and CUDA 12.8. Some docstrings also mention an MLX backend used for early checks on other hardware; no reported number comes from it.
