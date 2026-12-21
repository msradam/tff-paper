#!/bin/bash
# Adaptation to a new task for one model (the paper's Section 6.2), after hpc/exit_heads.sbatch and hpc/analyze.sbatch:
# the quick fix on all four rules, the gate refit, head retraining with its pooled, temperature and left-out controls,
# the intervals, then the label budgets on the six largest tasks. Outputs go beside the model's results, in
# results/a100/<model>/: h3/, h4/, retune_deepen.*, matched.out and dev_intervals.*.
#
# One GPU job. Only the three h4 scripts use the GPU (H4_DEVICE): they retrain every exit head thousands of times, which
# is nearly all of the run. The other scripts are CPU work on the job's cores and take minutes.
#
# Submit from smoke/:
#   SMALL=1 sbatch hpc/adapt.sbatch                              # the test: every script on 30 draws, into results/adapt_check/<model>/
#   sbatch hpc/adapt.sbatch                                      # Kev-0.8B at the paper's settings: 20 labels, 200 draws
#   MODEL=jaredpalmer/kev-4b@v1.0 sbatch hpc/adapt.sbatch
# SPLIT=test_new FILE=ext/kev/evals/v4/transfer-v4/test.jsonl scores the test split's adaptation instead, once it has been scored
# (hpc/score.sbatch) at the freeze; SPLIT=devcheck FILE=...development.jsonl is the dry run. Result files then carry _{SPLIT}.
# DRAWS sets another number of draws. On a machine with no Slurm (hpc/setup_pod.sh): SLURM_SUBMIT_DIR=$PWD bash hpc/adapt.sbatch
# To test this file on a laptop with made-up results: hpc/adapt_dryrun.py.
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80GB
#SBATCH --time=12:00:00
#SBATCH --job-name=kev-adapt
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
MODEL=${MODEL:-}
TAG=$(basename "${MODEL%@*}"); TAG=${TAG:-kev-0.8b}
RUN=results/a100/$TAG
py() { ${RUNNER-hpc/run.sh} python "$@"; }                      # RUNNER= runs outside the container (the dry run on a laptop)

for f in exit_heads_preds.npz exit_heads.pt gate_rules.json; do
  [ -f "$RUN/$f" ] || { echo "$RUN/$f is missing: run hpc/exit_heads.sbatch, then hpc/analyze.sbatch, with this MODEL first"; exit 1; }
done
SPLIT=${SPLIT:-heldout}                                          # the new-task split: development by default (gate_rules.py)
if [ "$SPLIT" != heldout ]; then
  : "${FILE:?set FILE to the jsonl file of this split}"
  hpc/freeze_guard.sh use "$SPLIT" "$TAG"
  [ -f "$RUN/exit_heads_$SPLIT.npz" ] || { echo "$RUN/exit_heads_$SPLIT.npz is missing: score $SPLIT first (hpc/score.sbatch)"; exit 1; }
fi
# The hidden states the h4 scripts retrain on. exit_heads.sbatch writes them; this rebuilds them if /scratch lost them.
if [ ! -f "$RUN/cache/$SPLIT.npz" ]; then
  if [ "$SPLIT" = heldout ]; then CACHE_ARGS=(heldout); else CACHE_ARGS=("$SPLIT" "$FILE"); fi
  EXIT_OUT=$RUN EXIT_MODEL="$MODEL" EXIT_BACKEND=torch EXIT_DEVICE=cuda EXIT_LIMIT='' py exit_heads.py --cache "${CACHE_ARGS[@]}"
fi

if [ -n "${SMALL:-}" ]; then
  # The scripts name their outputs by label count, not by draws, so the test works in its own folder with links to the
  # run's inputs: it can never leave a 30-draw file where a 200-draw result goes. Why 30 and not 3: with few draws
  # some question is labeled in every one of them and never scored, and dev_intervals.py stops on that.
  export EXIT_OUT=results/adapt_check/$TAG; D=${DRAWS:-30}
  mkdir -p "$EXIT_OUT"
  EXTRA=(); [ "$SPLIT" = heldout ] || EXTRA=("exit_heads_$SPLIT.npz")      # another split's scored answers
  for f in exit_heads_preds.npz exit_heads.pt gate_rules.json sparse_gate.json cache ${EXTRA[@]+"${EXTRA[@]}"}; do ln -sfn "$PWD/$RUN/$f" "$EXIT_OUT/$f"; done
else
  export EXIT_OUT=$RUN; D=${DRAWS:-200}
fi
O=$EXIT_OUT
mkdir -p "$O/h3" "$O/h4"
export H4_DEVICE=${H4_DEVICE:-cuda}                              # read by the h4 scripts only
[ -z "${SLURM_CPUS_PER_TASK:-}" ] || export JOBS=$SLURM_CPUS_PER_TASK   # h3_refit.py's worker processes; with no Slurm, every core
export SPLIT                                                     # the sims and dev_intervals.py score this new-task split

# Each script reads what the ones above it wrote.
py sims/retune_deepen.py            > "$O/retune_deepen.out"
py sims/matched.py                  > "$O/matched.out"
py sims/h3_quickfix_all.py 20 "$D"  > "$O/h3/quickfix_all_n20.out"
py sims/h3_hindsight.py             > "$O/h3/hindsight.out"
py sims/h3_refit.py 20 "$D"         > "$O/h3/refit_n20_w3-10-30.out"
py sims/h4_head_adapt.py 20 "$D"    > "$O/h4/head_adapt_n20.out"
py sims/h4_baselines.py 20 "$D"     > "$O/h4/baselines_n20.out"
py sims/h4_pooled_leftout.py 20 "$D" > "$O/h4/pooled_leftout_n20.out"
py sims/dev_intervals.py            > "$O/dev_intervals.out"
for n in 10 20 50; do                                            # the label budget, on the six tasks with 80 questions or more
  py sims/h3_refit.py "$n" "$D" six      > "$O/h3/refit_n${n}_six_w3-10-30.out"
  py sims/h4_head_adapt.py "$n" "$D" six > "$O/h4/head_adapt_n${n}_six.out"
done
echo "done: $O"
