#!/bin/bash
# Scores one split with a model's saved heads (exit_heads.py --score). At the freeze this scores each test split once,
# with the heads from that model's frozen run; before that, test it on a development file under a throwaway name.
# Never use train, familiar or heldout as NAME. A NAME that starts with test_ is a test split: hpc/freeze_guard.sh lets it run
# only from a commit tagged freeze-*, and only once. Bring the test files with hpc/fetch_test.sh first.
#
# Submit from smoke/:
#   NAME=dryrun FILE=ext/kev/evals/v4/transfer-v4/development.jsonl sbatch hpc/score.sbatch                 # Kev-0.8B
#   MODEL=jaredpalmer/kev-4b@v1.0 NAME=dryrun FILE=ext/kev/evals/v4/transfer-v4/development.jsonl sbatch hpc/score.sbatch
# A suite frozen in a longer context than Kev's training context (its manifest's "context") is encoded in its own:
#   EXIT_MAX_STATE=8192 EXIT_MAX_BRANCH=8192 NAME=breadth_dev FILE=/scratch/$USER/breadth-v1/development.jsonl sbatch --time=03:00:00 hpc/score.sbatch
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40GB
#SBATCH --time=01:00:00
#SBATCH --job-name=kev-score
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${NAME:?set NAME}" "${FILE:?set FILE}"
MODEL=${MODEL:-}
TAG=$(basename "${MODEL%@*}"); TAG=${TAG:-kev-0.8b}
hpc/freeze_guard.sh score "$NAME" "$TAG"
EXIT_MODEL="$MODEL" EXIT_BACKEND=torch EXIT_DEVICE=cuda EXIT_OUT="results/a100/$TAG" \
  hpc/run.sh python exit_heads.py --score "$NAME" "$FILE"
