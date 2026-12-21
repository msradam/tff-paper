#!/bin/bash
# The freeze's two rules, enforced where the test splits are used (hpc/score.sbatch and hpc/adapt.sbatch call it):
# a test split (a NAME that starts with test_) is scored and read only from a commit tagged freeze-*, and it is scored once.
#   hpc/freeze_guard.sh score NAME MODELTAG    # before scoring: needs the tag, and refuses if the scored file is already there
#   hpc/freeze_guard.sh use NAME MODELTAG      # before reading a scored file: needs the tag and the file
# Any other NAME (the development split, devcheck, dryrun) passes. A machine with no git, or with no tag, fails for test splits.
set -euo pipefail
mode=$1; name=$2; tag=$3
case "$name" in test_*) ;; *) exit 0 ;; esac
git describe --exact-match --tags HEAD 2>/dev/null | grep -q '^freeze-' || { echo "$name is a test split: it is scored and read only from a commit tagged freeze-* (git fetch --tags, then check that commit out)" >&2; exit 1; }
f=results/a100/$tag/exit_heads_$name.npz
if [ "$mode" = score ] && [ -e "$f" ]; then echo "$f exists: a test split is scored once" >&2; exit 1; fi
if [ "$mode" = use ] && [ ! -e "$f" ]; then echo "$f is missing: score $name first (hpc/score.sbatch)" >&2; exit 1; fi
