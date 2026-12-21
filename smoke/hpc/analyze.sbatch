#!/bin/bash
# The CPU part of one model's run, after hpc/exit_heads.sbatch: tunes the four rules (gate_rules.py), runs the
# learned-gate ladder (gate_ladder.py), then the entropy rule and cutoff methods (entropy_cutoffs.py) on that model's
# results. Step 4 of the ladder needs results/a100/<model>/cache/decide.npz.
#
# Submit from smoke/:
#   sbatch hpc/analyze.sbatch                                    # Kev-0.8B
#   MODEL=jaredpalmer/kev-4b@v1.0 sbatch hpc/analyze.sbatch
# To test the analysis on a 20-question check's output (32 layers for 4B and 9B) instead:
#   MODEL=jaredpalmer/kev-4b@v1.0 EXIT_OUT=results/hpc_check/kev-4b EXIT_LIMIT=20 sbatch hpc/analyze.sbatch
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --mem=20GB
#SBATCH --time=02:00:00
#SBATCH --job-name=kev-analyze
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL=${MODEL:-}
TAG=$(basename "${MODEL%@*}"); TAG=${TAG:-kev-0.8b}
export EXIT_OUT=${EXIT_OUT:-results/a100/$TAG}
hpc/run.sh python gate_rules.py
hpc/run.sh python gate_ladder.py
hpc/run.sh python entropy_cutoffs.py
