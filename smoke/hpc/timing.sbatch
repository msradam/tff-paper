#!/bin/bash
# The A100 timing (#8) for one model: exit_timing_torch.py on both development splits, every rule as the eager loop and
# as CUDA graphs, with blocking checks and with checks copied asynchronously to pinned memory. It reads the model's
# folder results/a100/<model>/ (exit_heads.pt, exit_heads_preds.npz, gate_rules.json: run hpc/exit_heads.sbatch and
# hpc/analyze.sbatch for the same MODEL first) and writes exit_timing_a100_*.json, .npz and .log and machine_timing.txt
# there.
#
# Submit from smoke/:
#   sbatch hpc/timing.sbatch small       # do this first: 30 sampled questions per split through every path (the eager
#                                        # loop against the model, every CUDA graph against the eager loop, every exit
#                                        # against the offline simulation), then the profile on 10 questions
#   sbatch hpc/timing.sbatch profile     # where one eager pass's time goes, on 30 questions: kernel launches or GPU compute?
#   sbatch hpc/timing.sbatch full        # every question of both splits, three runs with seeds 1 to 3
#   sbatch hpc/timing.sbatch entropy     # the entropy rules with few checks against the full pass, on the new tasks: 30 sampled
#                                        # questions first, then three runs; writes exit_timing_a100_entropy_*
#   sbatch hpc/timing.sbatch nohead --gate-settings 0.9915   # the floor of a check: the full pass with a check after every layer, the every-head
#                                        # gate (here also at the sparse gate's setting) and the sparse gate, each with its exit head
#                                        # and with the head left out of its graphs; writes exit_timing_a100_nohead_*
#   SPLIT_NAME=devcheck SPLIT_FILE=ext/kev/evals/v4/transfer-v4/development.jsonl sbatch hpc/timing.sbatch split
#                                        # another scored split (exit_heads.py --score NAME FILE), CUDA graph rows only, every rule with
#                                        # few checks included: 30 sampled questions, then three runs; writes exit_timing_a100_NAME_*.
#                                        # A test_* name passes hpc/freeze_guard.sh first. Report its speeds and depth, not its counts.
#   GATE_ZERO=0.9915 SPLIT_NAME=test_new SPLIT_FILE=ext/kev/evals/v4/transfer-v4/test.jsonl sbatch hpc/timing.sbatch merged
#                                        # the every-layer gate (at 0.98 and at GATE_ZERO, its 0% setting) and the few-check gate with the
#                                        # exit head as it is and merged into fewer kernels, three runs each; writes
#                                        # exit_timing_a100_NAME_plain_* and exit_timing_a100_NAME_merged_*
#   sbatch hpc/timing.sbatch reference   # the small sample on transformers' own layers: no fused kernels, no graphs
#   MODEL=jaredpalmer/kev-4b@v1.0 sbatch hpc/timing.sbatch small     # the same for Kev-4B; MODEL as for exit_heads.sbatch
#   EXIT_OUT=results sbatch hpc/timing.sbatch small                  # Kev-0.8B with the pilot heads in git: the only
#                                                                    # folder whose exits compare with the M5 Pro's (=m5pro)
# Arguments after the mode go to every exit_timing_torch.py run of the job, e.g. if the graph check stops a run:
#   sbatch hpc/timing.sbatch full --graphs 0            # no CUDA graph rows
#   sbatch hpc/timing.sbatch full --padding-flips 3     # accept 3 decisions that padding to a bucket changes
# On a slow host the three runs of `full` may not fit the time limit; SEEDS picks which to run:
#   SEEDS=3 MODEL=jaredpalmer/kev-4b@v1.0 sbatch hpc/timing.sbatch full     # the third run alone
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80GB
#SBATCH --time=04:00:00
#SBATCH --job-name=kev-timing
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
what=${1:-small}
extra=("${@:2}")
MODEL=${MODEL:-}
TAG=$(basename "${MODEL%@*}"); TAG=${TAG:-kev-0.8b}
EXIT_COMMIT=$(git rev-parse HEAD)
export EXIT_COMMIT EXIT_MODEL="$MODEL" EXIT_OUT="${EXIT_OUT:-results/a100/$TAG}"
mkdir -p "$EXIT_OUT"

{ date; echo "commit $EXIT_COMMIT"; echo "model ${MODEL:-default (Kev-0.8B, pilot revision)}"; hpc/run.sh nvidia-smi; lscpu | grep -E "Model name|^CPU\(s\)"
  hpc/run.sh python -c "import sys, torch, transformers, fla, triton; print(sys.version.split()[0], 'torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0), 'transformers', transformers.__version__, 'fla', fla.__version__, 'triton', triton.__version__)"
} > "$EXIT_OUT/machine_timing.txt"
cat "$EXIT_OUT/machine_timing.txt"

time_it() {   # time_it NAME ARGS...: one run, its log beside its output
  local name=$1; shift
  hpc/run.sh python exit_timing_torch.py "$@" ${extra[@]+"${extra[@]}"} --out "$name.json" 2>&1 | tee "$EXIT_OUT/$name.log"
}
case $what in
  small)     time_it exit_timing_a100_small --n 30 --sample
             time_it exit_timing_a100_profile_small --profile --n 10 ;;
  profile)   time_it exit_timing_a100_profile --profile ;;
  gap)       time_it exit_timing_a100_logit_gap --logit-gap 200 --n 200 --sample --splits heldout ;;   # which part of the head makes the graph loop's logits differ (#46)
  nudge)     time_it exit_timing_a100_logit_nudge --logit-gap 764 --logit-nudge 20 --splits heldout --sparse-gate 1 --few-threshold 1 ;;   # can a difference that small move a rule across 99% (#46)
  reference) time_it exit_timing_a100_small_reference --n 30 --sample --fused 0 ;;
  entropy)   extra=(--rules full --eager full --few-entropy 1 --kev-serving 0 --splits heldout --modes blocking --padding-flips 300 ${extra[@]+"${extra[@]}"})
             time_it exit_timing_a100_entropy_small --n 30 --sample
             for i in 1 2 3; do time_it "exit_timing_a100_entropy_r$i" --seed "$i"; sleep 15; done ;;
  nohead)    extra=(--rules "full,full + checks,learned" --eager full --sparse-gate 1 --no-head 1 --kev-serving 0 --splits heldout ${extra[@]+"${extra[@]}"})
             time_it exit_timing_a100_nohead_small --n 30 --sample
             for i in ${SEEDS:-1 2 3}; do time_it "exit_timing_a100_nohead_r$i" --seed "$i"; sleep 15; done ;;
  full)      for i in ${SEEDS:-1 2 3}; do
               time_it "exit_timing_a100_r$i" --seed "$i"
               sleep 60
             done ;;
  split)     : "${SPLIT_NAME:?name the split, e.g. SPLIT_NAME=test_new}" "${SPLIT_FILE:?and its file, e.g. SPLIT_FILE=ext/kev/evals/v4/transfer-v4/test.jsonl}"
             hpc/freeze_guard.sh use "$SPLIT_NAME" "$TAG"        # a test split is read only from a commit tagged freeze-*, after it was scored
             extra=(--split-file "$SPLIT_NAME=$SPLIT_FILE" --splits "$SPLIT_NAME" --eager full --sparse-gate 1 --few-threshold 1 --unseen 1 --padding-flips 300 ${extra[@]+"${extra[@]}"})
             time_it "exit_timing_a100_${SPLIT_NAME}_small" --n 30 --sample
             for i in ${SEEDS:-1 2 3}; do time_it "exit_timing_a100_${SPLIT_NAME}_r$i" --seed "$i"; sleep 15; done ;;
  split_entropy) : "${SPLIT_NAME:?name the split, e.g. SPLIT_NAME=test_new}" "${SPLIT_FILE:?and its file}"
             hpc/freeze_guard.sh use "$SPLIT_NAME" "$TAG"
             extra=(--split-file "$SPLIT_NAME=$SPLIT_FILE" --splits "$SPLIT_NAME" --rules full --eager full --few-entropy 1 --kev-serving 0 --modes blocking --padding-flips 300 ${extra[@]+"${extra[@]}"})
             time_it "exit_timing_a100_${SPLIT_NAME}_entropy_small" --n 30 --sample
             for i in ${SEEDS:-1 2 3}; do time_it "exit_timing_a100_${SPLIT_NAME}_entropy_r$i" --seed "$i"; sleep 15; done ;;
  merged)    : "${SPLIT_NAME:?name the split, e.g. SPLIT_NAME=test_new}" "${SPLIT_FILE:?and its file}" "${GATE_ZERO:?the 0% setting of the every-layer gate, e.g. GATE_ZERO=0.9915}"
             hpc/freeze_guard.sh use "$SPLIT_NAME" "$TAG"
             extra=(--split-file "$SPLIT_NAME=$SPLIT_FILE" --splits "$SPLIT_NAME" --rules full,learned --eager full --gate-settings "$GATE_ZERO" --sparse-gate 1 --kev-serving 0 --padding-flips 300 ${extra[@]+"${extra[@]}"})
             time_it "exit_timing_a100_${SPLIT_NAME}_merged_small" --n 30 --sample --merged-head 1
             for i in ${SEEDS:-1 2 3}; do      # the head as it is, then merged (--merged-head), back to back with the same seed
               time_it "exit_timing_a100_${SPLIT_NAME}_plain_r$i" --seed "$i"; sleep 15
               time_it "exit_timing_a100_${SPLIT_NAME}_merged_r$i" --seed "$i" --merged-head 1; sleep 15
             done ;;
  min_layer) : "${SPLIT_NAME:?name the split, e.g. SPLIT_NAME=test_new}" "${SPLIT_FILE:?and its file}" "${GATE_ZERO:?the 0% setting of the every-layer gate, e.g. GATE_ZERO=0.9915}"
             hpc/freeze_guard.sh use "$SPLIT_NAME" "$TAG"      # #65: the every-head gate from a minimum layer beside the every-head gate and the sparse gate
             extra=(--split-file "$SPLIT_NAME=$SPLIT_FILE" --splits "$SPLIT_NAME" --rules full,learned --eager full --gate-settings "$GATE_ZERO" --sparse-gate 1 --min-layer-gate 1 --kev-serving 0 --padding-flips 300 ${extra[@]+"${extra[@]}"})
             time_it "exit_timing_a100_${SPLIT_NAME}_min_layer_small" --n 30 --sample
             for i in ${SEEDS:-1 2 3}; do time_it "exit_timing_a100_${SPLIT_NAME}_min_layer_r$i" --seed "$i"; sleep 15; done ;;
  *) echo "usage: sbatch hpc/timing.sbatch small|profile|entropy|nohead|full|reference|gap|nudge|split|split_entropy|merged|min_layer"; exit 1 ;;
esac
echo "timing done: $what -> $EXIT_OUT"
