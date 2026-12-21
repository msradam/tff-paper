#!/bin/bash
# A check before any full run (up to an hour the first time, which downloads the weights and compiles kernels): prints the GPU and package versions, then runs exit_heads.py on the first 20
# questions of each split. That run also checks that the cached layers reproduce Kev's own answers, so a broken setup
# fails here, not hours into a full run. Outputs go to results/hpc_check/, never over real results.
#
# Submit from smoke/:
#   sbatch hpc/check.sbatch                                      # Kev-0.8B
#   MODEL=jaredpalmer/kev-4b@v1.0 sbatch hpc/check.sbatch
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40GB
#SBATCH --time=01:00:00
#SBATCH --job-name=kev-check
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL=${MODEL:-}
TAG=$(basename "${MODEL%@*}"); TAG=${TAG:-kev-0.8b}

hpc/run.sh nvidia-smi
hpc/run.sh python -c "import sys, torch, transformers; print(sys.version.split()[0], 'torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0), 'transformers', transformers.__version__)"
# A broken fla import does not stop the run: transformers falls back to slow PyTorch code and prints one warning. Fail here instead.
hpc/run.sh python -c "import fla, triton, causal_conv1d; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('fla', fla.__version__, 'triton', triton.__version__, 'causal-conv1d', causal_conv1d.__version__)"
EXIT_MODEL="$MODEL" EXIT_BACKEND=torch EXIT_DEVICE=cuda EXIT_LIMIT=20 EXIT_OUT="results/hpc_check/$TAG" \
  hpc/run.sh python exit_heads.py
echo "check passed for $TAG"
