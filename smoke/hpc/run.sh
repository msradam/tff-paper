#!/bin/bash
# Runs one command from smoke/ inside the course container, with the environment hpc/setup_env.sh built.
# The Slurm jobs call it; on a GPU node it passes the GPU through (--nv).
#   hpc/run.sh nvidia-smi
#   EXIT_BACKEND=torch EXIT_DEVICE=cuda hpc/run.sh python exit_heads.py
set -euo pipefail
SMOKE=$(cd "$(dirname "$0")/.." && pwd)
OVERLAY=${OVERLAY:-/scratch/$USER/kev-env.ext3}
IMAGE=${IMAGE:-/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif}
RUN=$(command -v singularity || command -v apptainer || true)   # Cloud Bursting has singularity only
# No container runtime means a rented GPU machine set up by hpc/setup_pod.sh: run the command straight in that environment.
if [ -z "$RUN" ]; then source "${KEV_ENV:-$HOME/kev-env/env.sh}"; cd "$SMOKE"; exec "$@"; fi
# shellcheck disable=SC2016  # $0 and $@ expand in the container's bash, not here
exec "$RUN" exec --nv --overlay "$OVERLAY:ro" "$IMAGE" \
  bash -c 'source /ext3/env.sh && cd "$0" && exec "$@"' "$SMOKE" "$@"
