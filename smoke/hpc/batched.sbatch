#!/bin/bash
# Early exit in a batch (#45) for one model: exit_timing_batched.py on the new tasks, at batch sizes 4, 16 and 64, each
# rule exiting by waiting for the whole batch and by dropping the rows that exit, as the eager loop and as CUDA graphs.
# It reads the model's folder results/a100/<model>/ as hpc/timing.sbatch does and writes exit_timing_batched_*.json and
# .log there.
#
# Submit from smoke/:
#   sbatch hpc/batched.sbatch small      # do this first: 64 requests at batch sizes 4 and 16
#   sbatch hpc/batched.sbatch full       # every request, batch sizes 4, 16 and 64, three runs with seeds 1 to 3 with batches
#                                        # of like length, then one run with lengths mixed
#   MODEL=jaredpalmer/kev-4b@v1.0 sbatch hpc/batched.sbatch small
#   BATCH=8 sbatch hpc/batched.sbatch one                  # one more batch size, three runs, in files of their own
#                                                          # (exit_timing_batched_b8_r1.json ...): batches of 8, to set beside
#                                                          # 8 requests on 8 streams (hpc/parallel.sbatch, #58)
#   SPLIT_NAME=test_new SPLIT_FILE=ext/kev/evals/v4/transfer-v4/test.jsonl GATE_ZERO=0.9915 sbatch hpc/batched.sbatch rules
#                                        # #71: the full pass, the every-head gate at GATE_ZERO (0.9915, 0.986, 0.985), the sparse gate
#                                        # (UNSEEN=1 adds the gate tuned with tasks left out, Kev-9B's pick), the threshold with few
#                                        # layers, then entropy at the gate's layers in a run of its own; batches of 8 and 64 with
#                                        # finished requests leaving, graphs, capture time, memory and energy; three seeds
#   SUFFIX=_trial SEEDS=1 SPLIT_NAME=... sbatch hpc/batched.sbatch rules --n 64   # a short trial first, in files of its own
#   SUFFIX=_zero sbatch hpc/batched.sbatch full --rules full,learned --gate-settings 0.9915
#                                        # the every-head gate at the sparse gate's setting too (0.9915, 0.986 and 0.985 for
#                                        # the three sizes); SUFFIX keeps the earlier runs' files
#   SUFFIX=_matched sbatch hpc/batched.sbatch full --rules "full,full + checks,learned" --gate-settings 0.9915,0.9893 --batch-sizes 2,4,8,16,32,64
#                                        # a layer and a check at each batch size (the full pass with and without a check after
#                                        # every layer), and the every-head gate also at the setting that matches the sparse gate's
#                                        # agreement (sims/break_even.py prints it per size)
# Arguments after the mode go to every run of the job.
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80GB
#SBATCH --time=04:00:00
#SBATCH --job-name=kev-batched
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
what=${1:-small}
extra=("${@:2}")
MODEL=${MODEL:-}
TAG=$(basename "${MODEL%@*}"); TAG=${TAG:-kev-0.8b}
EXIT_COMMIT=$(git rev-parse HEAD)
export EXIT_COMMIT EXIT_MODEL="$MODEL" EXIT_OUT="${EXIT_OUT:-results/a100/$TAG}"

run_it() {   # run_it NAME ARGS...: one run, its log beside its output
  local name=$1; shift
  hpc/run.sh python exit_timing_batched.py "$@" ${extra[@]+"${extra[@]}"} --out "$name.json" 2>&1 | tee "$EXIT_OUT/$name.log"
}
S=${SUFFIX:-}
case $what in
  small) run_it "exit_timing_batched${S}_small" --n 64 --batch-sizes 4,16 ;;
  full)  for i in 1 2 3; do run_it "exit_timing_batched${S}_r$i" --seed "$i"; sleep 30; done
         run_it "exit_timing_batched${S}_mixed_r1" --seed 1 --group mixed ;;
  one)   for i in ${SEEDS:-1 2 3}; do run_it "exit_timing_batched${S}_b${BATCH:?set BATCH}_r$i" --seed "$i" --batch-sizes "$BATCH"; sleep 30; done ;;
  rules) : "${SPLIT_NAME:?name the split, e.g. SPLIT_NAME=test_new}" "${SPLIT_FILE:?and its file}" "${GATE_ZERO:?the every-head gate setting with no familiar disagreement, e.g. GATE_ZERO=0.9915}"
         hpc/freeze_guard.sh use "$SPLIT_NAME" "$TAG"        # #71: every rule of Table 3 in batches of 8 and 64, finished requests leaving,
         split=(--split "$SPLIT_NAME" --split-file "$SPLIT_NAME=$SPLIT_FILE" --batch-sizes "${BATCHES:-8,64}" --ways drop --eager 0 --kev-serving 0 --energy-seconds "${ENERGY_S:-5}")
         for i in ${SEEDS:-1 2 3}; do                         # with each rule's graphs, capture time and memory, and energy per request
           run_it "exit_timing_batched${S}_${SPLIT_NAME}_rules_r$i" "${split[@]}" --seed "$i" --rules full,learned --gate-settings "$GATE_ZERO" \
             --few-threshold "threshold, own heads" ${UNSEEN:+--unseen 1} --rule-memory 1; sleep 30
           run_it "exit_timing_batched${S}_${SPLIT_NAME}_entropy_r$i" "${split[@]}" --seed "$i" --rules full --sparse-gate 0 \
             --few-entropy "entropy, gate's heads"; sleep 30
         done ;;
  *) echo "usage: sbatch hpc/batched.sbatch small|full|one|rules"; exit 1 ;;
esac
echo "batched timing done: $what -> $EXIT_OUT"
