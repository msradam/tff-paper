#!/bin/bash
# The exit loop in parallel on one GPU (#58) for one model: exit_timing_parallel.py on the new tasks. K requests at a
# time, each on its own CUDA stream with its own graphs (K = 1, 2, 4, 8), and one request at a time with each
# stretch's exit heads on a second stream beside the next stretch's layers. It reads the model's folder
# results/a100/<model>/ as hpc/timing.sbatch does and writes exit_timing_parallel_*.json, .npz and .log there.
#
# Submit from smoke/:
#   sbatch hpc/parallel.sbatch small     # do this first: 64 sampled requests, 1, 2 and 4 at a time, two passes; every
#                                        # check before the clock runs as in the full job
#   sbatch hpc/parallel.sbatch full      # every request, three runs with seeds 1 to 3
#   MODEL=jaredpalmer/kev-4b@v1.0 sbatch hpc/parallel.sbatch small
#   SEEDS=3 sbatch hpc/parallel.sbatch full                # the third run alone
#   sbatch hpc/parallel.sbatch together-small              # streams and side heads together (--together 1): 64 sampled
#                                                          # requests, 1, 2, 4 and 8 at a time, two passes. Do this first: it
#                                                          # says whether 8 workers' graphs fit the GPU
#   sbatch hpc/parallel.sbatch together                    # the same on every request, three runs; writes exit_timing_parallel_together_*
#   sbatch hpc/parallel.sbatch merged-small                # the stream rows with the merged exit head (--merged-head 1 --side 0):
#                                                          # 64 sampled requests, 1, 2 and 4 at a time, two passes
#   sbatch hpc/parallel.sbatch merged                      # the same on every request, three runs; writes exit_timing_parallel_merged_*
#   sbatch hpc/parallel.sbatch procs-small                 # K processes on the GPU, one request in flight each (exit_timing_procs.py):
#                                                          # 64 sampled requests, K = 1, 2, 4 and 8 as far as they fit, two passes;
#                                                          # without MPS, then under CUDA MPS if the node has nvidia-cuda-mps-control
#   sbatch hpc/parallel.sbatch procs                       # the same on every request, three runs; writes exit_timing_procs_r* and
#                                                          # exit_timing_procs_mps_r*
#   SPLIT_NAME=test_new SPLIT_FILE=ext/kev/evals/v4/transfer-v4/test.jsonl sbatch hpc/parallel.sbatch split-small
#   SPLIT_NAME=test_new SPLIT_FILE=ext/kev/evals/v4/transfer-v4/test.jsonl sbatch hpc/parallel.sbatch split
#                                                          # `small` and `full` on another scored split (exit_heads.py --score
#                                                          # NAME FILE); writes exit_timing_parallel_NAME_*. A test_* name passes
#                                                          # hpc/freeze_guard.sh first. Report its speeds and depth, not its counts.
# Arguments after the mode go to every run of the job, e.g. --side 0 for the stream rows only (procs modes: exit_timing_procs.py's).
# The job asks for all 12 cores of its node: a worker that waits for the GPU spins on a core.
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80GB
#SBATCH --time=04:00:00
#SBATCH --job-name=kev-parallel
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
what=${1:-small}
extra=("${@:2}")
MODEL=${MODEL:-}
TAG=$(basename "${MODEL%@*}"); TAG=${TAG:-kev-0.8b}
EXIT_COMMIT=$(git rev-parse HEAD)
export EXIT_COMMIT EXIT_MODEL="$MODEL" EXIT_OUT="${EXIT_OUT:-results/a100/$TAG}"

case " ${extra[*]-} " in *" --split-file"*) echo "another split goes through split-small or split, which pass hpc/freeze_guard.sh first"; exit 1 ;; esac
run_it() {   # run_it NAME ARGS...: one run, its log beside its output
  local name=$1; shift
  hpc/run.sh python exit_timing_parallel.py "$@" ${extra[@]+"${extra[@]}"} --out "$name.json" 2>&1 | tee "$EXIT_OUT/$name.log"
}
run_procs() {   # run_procs NAME ARGS...: exit_timing_procs.py, its log beside its output
  local name=$1; shift
  hpc/run.sh python exit_timing_procs.py "$@" ${extra[@]+"${extra[@]}"} --out "$name.json" 2>&1 | tee "$EXIT_OUT/$name.log"
}
procs_args() { if [ "$1" = small ]; then echo --n 64 --sample --passes 2; else echo --seed "${1#r}"; fi; }
case $what in
  small) run_it exit_timing_parallel_small --n 64 --sample --passes 2 --streams 1,2,4 ;;
  full)  for i in ${SEEDS:-1 2 3}; do run_it "exit_timing_parallel_r$i" --seed "$i"; sleep 30; done ;;
  together-small) run_it exit_timing_parallel_together_small --together 1 --n 64 --sample --passes 2 ;;
  together)       for i in ${SEEDS:-1 2 3}; do run_it "exit_timing_parallel_together_r$i" --together 1 --seed "$i"; sleep 30; done ;;
  merged-small) run_it exit_timing_parallel_merged_small --merged-head 1 --side 0 --n 64 --sample --passes 2 --streams 1,2,4 ;;
  merged)       for i in ${SEEDS:-1 2 3}; do run_it "exit_timing_parallel_merged_r$i" --merged-head 1 --side 0 --seed "$i"; sleep 30; done ;;
  procs-small|procs)   # every run without MPS first, then every run under MPS: the daemon is up only for those
         if [ "$what" = procs-small ]; then tags=(small); else tags=(); for i in ${SEEDS:-1 2 3}; do tags+=("r$i"); done; fi
         # shellcheck disable=SC2046  # procs_args's words are separate arguments
         for t in "${tags[@]}"; do run_procs "exit_timing_procs_$t" --mps 0 $(procs_args "$t"); sleep 30; done
         if command -v nvidia-cuda-mps-control >/dev/null; then
           MPS_DIR=${TMPDIR:-/tmp}/kev-mps-${SLURM_JOB_ID:-$$}
           export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
           export SINGULARITY_BIND="${SINGULARITY_BIND:+$SINGULARITY_BIND,}$MPS_DIR" APPTAINER_BIND="${APPTAINER_BIND:+$APPTAINER_BIND,}$MPS_DIR"   # the pipe, inside the container too
           mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
           trap 'echo quit | nvidia-cuda-mps-control || true' EXIT
           if nvidia-cuda-mps-control -d; then
             echo "MPS control daemon started, pipe $CUDA_MPS_PIPE_DIRECTORY"
             for t in "${tags[@]}"; do run_procs "exit_timing_procs_mps_$t" --mps 1 $(procs_args "$t"); sleep 30; done
             echo quit | nvidia-cuda-mps-control; trap - EXIT
           else echo "nvidia-cuda-mps-control -d failed: the processes ran without MPS only"; trap - EXIT; fi
         else echo "nvidia-cuda-mps-control is not on this node: the processes ran without MPS only"; fi ;;
  split-small|split)
         : "${SPLIT_NAME:?name the split, e.g. SPLIT_NAME=test_new}" "${SPLIT_FILE:?and its file, e.g. SPLIT_FILE=ext/kev/evals/v4/transfer-v4/test.jsonl}"
         case " ${extra[*]-} " in *" --together"*) echo "split-small and split write the stream and side-head rows only: no --together"; exit 1 ;; esac
         hpc/freeze_guard.sh use "$SPLIT_NAME" "$TAG"            # a test split is read only from a commit tagged freeze-*, after it was scored
         extra=(--split-file "$SPLIT_NAME=$SPLIT_FILE" ${extra[@]+"${extra[@]}"})
         if [ "$what" = split-small ]; then run_it "exit_timing_parallel_${SPLIT_NAME}_small" --n 64 --sample --passes 2 --streams 1,2,4
         else for i in ${SEEDS:-1 2 3}; do run_it "exit_timing_parallel_${SPLIT_NAME}_r$i" --seed "$i"; sleep 30; done; fi ;;
  *) echo "usage: sbatch hpc/parallel.sbatch small|full|together-small|together|merged-small|merged|procs-small|procs|split-small|split"; exit 1 ;;
esac
echo "parallel timing done: $what -> $EXIT_OUT"
