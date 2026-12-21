# Thinking, Fast and Faster: Early Exit for Decision Models on New Tasks

Code for the report by Adam Munawar Rahman, Tomer Ben-Yaakov, Prajanya Gupta and Aryan Thepade (New York University, 2026).

Kev is an open family of decision models: language models that score a list of options in one forward pass. The report adds a small exit head after each layer and a learned exit rule, the sparse gate, that checks at only a few layers chosen by measured cost. Serving one request at a time on an Nvidia A100, the sparse gate is 1.18x, 1.59x and 1.69x as fast as the full model on Kev-0.8B, 4B and 9B, and gives the full model's answer on at least 99.2% of examples from tasks Kev was never trained on.

The scripts here trained the heads, tuned and timed the rules, ran the analyses and drew the figures. The repository has no model weights, datasets or saved results: the models and the data splits come from Kev's own repository.

## Where each result comes from

Paths are under `smoke/` unless they start with `paper/`. Jobs are the scripts in `smoke/hpc/` that run a step for one model size.

| In the report | Script | Job |
| --- | --- | --- |
| Exit heads (Section 5.1) | `exit_heads.py` | `exit_heads.sbatch` |
| The five exit rules and their settings (Section 5.1, Table 1) | `gate_rules.py`, `entropy_cutoffs.py` | `analyze.sbatch` |
| Serving loop with CUDA graphs (Algorithm 1), speeds in Table 2 | `exit_timing_torch.py`, `sims/timed_agreement.py` | `timing.sbatch` |
| Choosing the layers by predicted time (Section 5.2) | `sims/sparse_gate.py`, `sims/sparse_simple.py` | |
| Rehearsal and tuning with tasks left out (Section 5.3, Table 3) | `sims/unseen_gate.py`, `sims/sparse_refits.py` | |
| Scoring the test splits at fixed settings | `freeze.py`, `freeze/*.json` | `score.sbatch` |
| Figure 1 and the rows of Tables 1 to 3 | `paper/figures/latency_agreement.py` | |
| Figure 2 | `paper/figures/method.py`, `sims/sparse_example.py` | |
| Who is right when the exit disagrees, other tuning targets, other fits (Section 6.2) | `sims/disagreement_split.py`, `sims/target_sensitivity.py`, `sims/recheck.py` | |
| Adapting with 20 answers (Section 6.2, Tables 5 and 6) | `sims/h3_quickfix_all.py`, `sims/h3_refit.py`, `sims/h4_head_adapt.py`, `sims/quickfix_sparse.py`, `sims/dev_intervals.py` | `adapt.sbatch` |
| Kev-9B with the gate against the full Kev-4B (Section 6.3) | `sims/cross_size.py` | |
| Cost of a check, merged heads, equal speed, minimum layer, attention layers (Section 6.4) | `sims/equal_latency.py`, `paper/figures/merged_head.py`, `sims/every_head_min_layer.py`, `sims/min_layer_timed.py`, `sims/attention_checks.py` | `timing.sbatch` |
| Outside datasets (Section 6.6) | `breadth.py` | `score.sbatch` |
| Batches, energy and parallel streams (Section 6.6) | `exit_timing_batched.py`, `exit_timing_parallel.py`, `exit_timing_procs.py`, `sims/batched_rules_table.py`, `paper/figures/parallel_streams.py` | `batched.sbatch`, `parallel.sbatch` |
| Disagreements per task (Table 4) | `sims/pertask_test.py` | |
| Head seeds and fold splits (Appendix D) | `sims/replicates.py` | |

The remaining scripts in `paper/figures/` tabulate secondary analyses, some of which the final report quotes only in its text.

## Requirements

- A Linux machine with an Nvidia GPU. The report used A100-SXM4 cards (80 GB and 40 GB) in bfloat16 with PyTorch 2.8 and CUDA 12.8.
- [uv](https://docs.astral.sh/uv/), which `hpc/setup_pod.sh` installs.
- Kev's repository at `smoke/ext/kev`, at the commit the report used.

## Running

```sh
git clone https://github.com/msradam/tff-paper && cd tff-paper
git clone https://github.com/jaredpalmer/kev smoke/ext/kev
git -C smoke/ext/kev checkout 1f04cfa28e6a708485b28a9585010b9e436b776e

cd smoke
bash hpc/setup_pod.sh                 # once: builds the environment
export SLURM_SUBMIT_DIR=$PWD          # the job scripts start by changing into it
bash hpc/check.sbatch                 # 20 examples through the pipeline, Kev-0.8B
```

Then, for one model size (`MODEL` unset is Kev-0.8B; the others are `jaredpalmer/kev-4b@v1.0` and `jaredpalmer/kev-9b@v1.0`):

```sh
MODEL=jaredpalmer/kev-4b@v1.0 bash hpc/exit_heads.sbatch     # trains the heads, saves every layer's answers
MODEL=jaredpalmer/kev-4b@v1.0 bash hpc/analyze.sbatch        # tunes the rules; no GPU needed
MODEL=jaredpalmer/kev-4b@v1.0 bash hpc/timing.sbatch small   # a 30-example test of the timing loop
MODEL=jaredpalmer/kev-4b@v1.0 bash hpc/timing.sbatch full    # three timed runs on every request
EXIT_OUT=results/a100/kev-4b hpc/run.sh python sims/sparse_gate.py > results/a100/kev-4b/sparse_gate.out
```

The job scripts also run under Slurm with `sbatch` in place of `bash`; `hpc/setup_env.sh` builds the environment there. Each script's header or docstring lists its arguments and the files it reads and writes. Results go under `smoke/results/a100/<model>/`. The analyses in `sims/` load no model. They read the saved per-layer answers in the folder `EXIT_OUT` names.

Rerunning retrains the exit heads, so agreement counts can differ from the report's by a few examples (Appendix D of the report gives the spread over five head seeds per size).

## Test splits

Settings were fixed on development data, written to `freeze/<model>.json`, and only then applied to the test splits. `hpc/freeze_guard.sh` enforces this: a split whose name starts with `test_` is scored once, and only from a commit tagged `freeze-*`. This repository carries no such tag, so the guard refuses test splits until you tag a commit yourself.

## Names used in the code

The code keeps the working names it had while the project ran.

| Name in the code | In the report |
| --- | --- |
| `familiar`, `heldout` | Familiar tasks; the new-task development split |
| `test_familiar`, `test_new` | The two test splits |
| `learned` | The learned gate with a head after every layer (the every-head gate) |
| `sparse_gate`, "few-check gate" | The sparse gate |
| `unseen`, "left-out tuning" | Tuning with tasks left out |
| `H2`, `H3`, `H4` | The quick fix, the gate refit and head retraining |
| `breadth`, "outside panel" | The outside datasets |
| "pilot" | A first run on Kev-0.8B, whose setup code the adaptation scripts reuse |
| `EXIT_BACKEND=mlx`, `m5pro` | An MLX backend used for early checks on Apple silicon; no reported number comes from it |
| `#58` and similar in output labels | Internal task numbers |

## Citation

```bibtex
@misc{rahman2026thinking,
  title  = {Thinking, Fast and Faster: Early Exit for Decision Models on New Tasks},
  author = {Rahman, Adam Munawar and Ben-Yaakov, Tomer and Gupta, Prajanya and Thepade, Aryan},
  year   = {2026},
  note   = {Course report, New York University}
}
```
