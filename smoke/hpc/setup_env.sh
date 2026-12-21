#!/bin/bash
# One time per student: builds the Python environment for the GPU runs inside an overlay file, following NYU's
# "Apptainer with Conda" guide but with uv in place of conda, so the packages are exactly smoke/ext/kev's lock file plus
# the three CUDA extras its Modal image adds (smoke/ext/kev/modal_app.py). About 20 minutes; downloads about 6 GB.
#
# Submit from smoke/ as a batch job: the interactive partition's nodes have 2 CPUs and 1.5 GB, too little to build in.
#   sbatch hpc/setup_env.sh                    # the log is hpc/kev-setup-<job>.out
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=01:30:00
#SBATCH --job-name=kev-setup
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
SMOKE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}   # under sbatch, $0 is Slurm's copy of this file
RUN=$(command -v singularity || command -v apptainer)          # Cloud Bursting has singularity only
OVERLAY=${OVERLAY:-/scratch/$USER/kev-env.ext3}
IMAGE=${IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}   # check `ls /share/apps/images/` if this is gone

if [ -e "$OVERLAY" ]; then echo "$OVERLAY already exists; delete it to rebuild"; exit 1; fi
cp /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz "$OVERLAY.gz"
gunzip "$OVERLAY.gz"

"$RUN" exec --overlay "$OVERLAY:rw" "$IMAGE" bash -s "$SMOKE" <<'INSIDE'
set -euo pipefail
cd "$1"
if command -v curl >/dev/null; then fetch() { curl -LsSf "$1"; }
elif command -v wget >/dev/null; then fetch() { wget -qO- "$1"; }
else fetch() { python3 -c 'import sys, urllib.request; sys.stdout.buffer.write(urllib.request.urlopen(sys.argv[1]).read())' "$1"; }; fi
fetch https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/ext3/bin UV_NO_MODIFY_PATH=1 sh
export PATH=/ext3/bin:$PATH UV_PYTHON_INSTALL_DIR=/ext3/python UV_PROJECT_ENVIRONMENT=/ext3/venv UV_CACHE_DIR=/scratch/$USER/uv-cache UV_LINK_MODE=copy
uv sync --project ext/kev --frozen --extra serve --python 3.13
# triton 3.8.0 is what Kev's own runs recorded. Its image asks for >=3.7.1, which now resolves to 3.9.0, and fla 0.5.2 fails
# to import with that; transformers then falls back to slow PyTorch code with only a warning.
uv pip install --python /ext3/venv/bin/python "flash-linear-attention==0.5.2" "triton==3.8.0"
# --no-deps: resolving its torch requirement would replace the locked torch (see modal_app.py)
uv pip install --python /ext3/venv/bin/python --no-deps \
  "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"

cat > /ext3/env.sh <<'ENV'
# Sourced inside the container by hpc/run.sh. Model weights and compiled kernels live on /scratch, not in the overlay.
export PATH=/ext3/venv/bin:/ext3/bin:$PATH
export HF_HOME=/scratch/$USER/hf
export TRITON_CACHE_DIR=/scratch/$USER/triton-cache
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
ENV
INSIDE

echo "Built $OVERLAY. Next, from smoke/: sbatch hpc/check.sbatch"
