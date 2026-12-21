#!/bin/bash
# The real run for one model on one A100: trains its exit heads and reads out every layer on the three development
# splits (exit_heads.py), then caches the new-task split's hidden states for head adaptation (--cache heldout).
# Writes results/a100/<model>/, plus machine.txt with the GPU, versions and commit for the paper's setup section.
# Starts with hpc/check.sbatch's 20-question check and stops if it fails, so one machine start does both: Cloud
# Bursting rents each GPU machine when a job starts, and starts often fail (NODE_FAIL).
#
# Submit from smoke/:
#   sbatch hpc/exit_heads.sbatch                                 # Kev-0.8B
#   MODEL=jaredpalmer/kev-4b@v1.0 sbatch hpc/exit_heads.sbatch
#   MODEL=jaredpalmer/kev-9b@v1.0 sbatch hpc/exit_heads.sbatch
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80GB
#SBATCH --time=03:00:00
#SBATCH --job-name=kev-exit-heads
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL=${MODEL:-}
TAG=$(basename "${MODEL%@*}"); TAG=${TAG:-kev-0.8b}
if [ "$TAG" = kev-27b ]; then
  echo "Kev-27B does not fit one 40 GB A100 in 16-bit; it needs the two-GPU partition and a split model, not built yet."
  exit 1
fi
bash hpc/check.sbatch                                         # set -e: a failed check ends the job here
export EXIT_MODEL="$MODEL" EXIT_BACKEND=torch EXIT_DEVICE=cuda EXIT_OUT="results/a100/$TAG"
mkdir -p "$EXIT_OUT"

{ date; echo "commit $(git rev-parse HEAD)"; echo "model ${MODEL:-default (Kev-0.8B, pilot revision)}"; hpc/run.sh nvidia-smi
  hpc/run.sh python -c "import sys, torch, transformers; print(sys.version.split()[0], 'torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0), 'transformers', transformers.__version__)"
} > "$EXIT_OUT/machine.txt"

hpc/run.sh python exit_heads.py
hpc/run.sh python exit_heads.py --cache heldout
echo "done: $EXIT_OUT"
