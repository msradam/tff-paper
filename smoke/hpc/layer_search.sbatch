#!/bin/bash
# The layer search (sims/sparse_gate.py) at four costs of a check for one size: the third machine's original head, its
# merged head, 0.02 ms (about the read alone) and a check that costs nothing. Development splits and timings only.
#   M=kev-4b sbatch hpc/layer_search.sbatch
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --job-name=lsearch
#SBATCH --output=hpc/%x-%j.out
set -euo pipefail
cd /scratch/$USER/final-project/smoke
export EXIT_OUT=results/a100/$M
T="results/a100/$M/exit_timing_a100_devcheck"
run() { hpc/run.sh python sims/sparse_gate.py "$@"; }
run --timing "${T}_plain_r[0-9].json"  --split devcheck --out sparse_gate_plain_check.json > "$EXIT_OUT/sparse_gate_plain_check.out"; echo "plain done $(date -u +%H:%M)"
run --timing "${T}_merged_r[0-9].json" --split devcheck --out sparse_gate_merged.json      > "$EXIT_OUT/sparse_gate_merged.out";      echo "merged done $(date -u +%H:%M)"
run --timing "${T}_merged_r[0-9].json" --split devcheck --check-ms 0.02 --out sparse_gate_read_only.json > "$EXIT_OUT/sparse_gate_read_only.out"; echo "read-only done $(date -u +%H:%M)"
run --timing "${T}_merged_r[0-9].json" --split devcheck --check-ms 0 --out sparse_gate_free.json > "$EXIT_OUT/sparse_gate_free.out"; echo "free done $(date -u +%H:%M)"
