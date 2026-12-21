#!/bin/bash
# The environment of hpc/setup_env.sh built straight onto a rented GPU machine that has no Slurm and no container
# runtime (a RunPod pod, say). Keep the three pinned extras in step with setup_env.sh, which explains each pin.
# Run once from smoke/:  bash hpc/setup_pod.sh
# hpc/run.sh then runs commands in it, and the job scripts run under bash:  SLURM_SUBMIT_DIR=$PWD bash hpc/check.sbatch
set -euo pipefail
cd "$(dirname "$0")/.."
E=${KEV_ENV_DIR:-$HOME/kev-env}          # local disk: a pod's volume is a network drive, slow for a Python environment
W=${HF_HOME:-/workspace/hf}              # the weights go on the volume, so they survive a restart
mkdir -p "$E/bin"
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$E/bin" UV_NO_MODIFY_PATH=1 sh
export PATH=$E/bin:$PATH UV_PYTHON_INSTALL_DIR=$E/python UV_PROJECT_ENVIRONMENT=$E/venv UV_CACHE_DIR=$E/uv-cache UV_LINK_MODE=copy
uv sync --project ext/kev --frozen --extra serve --python 3.13
uv pip install --python "$E/venv/bin/python" "flash-linear-attention==0.5.2" "triton==3.8.0"
uv pip install --python "$E/venv/bin/python" --no-deps \
  "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
cat > "$E/env.sh" <<ENV
# Sourced by hpc/run.sh.
export PATH=$E/venv/bin:$E/bin:\$PATH
export HF_HOME=$W
export TRITON_CACHE_DIR=$E/triton-cache
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
# A pod sees every core of its host but owns a few. Uncapped, the exit heads (trained on the CPU) took 414 s on the
# 20-example check; capped they take 1 s with the same numbers.
export OMP_NUM_THREADS=\${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=\${MKL_NUM_THREADS:-16}
ENV
echo "Built $E. Next, from smoke/: SLURM_SUBMIT_DIR=\$PWD bash hpc/check.sbatch"
