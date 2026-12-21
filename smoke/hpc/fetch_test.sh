#!/bin/bash
# Puts the two test files on this machine, once, for the scoring job (hpc/score.sbatch). Setup keeps every test file off the
# machine until the freeze; this is the one step that brings them. Run from smoke/, on the commit tagged freeze-*, in the clone
# whose Kev checkout excludes test files (step 1 of "On NYU HPC" in docs/running-the-code.md).
set -euo pipefail
git describe --exact-match --tags HEAD 2>/dev/null | grep -q '^freeze-' || { echo "test files come only to a commit tagged freeze-*" >&2; exit 1; }
git -C ext/kev sparse-checkout set --no-cone '/*' '!**/test*' '/evals/v7/decision-v7/test.jsonl' '/evals/v4/transfer-v4/test.jsonl'
git -C ext/kev checkout "$(git ls-tree HEAD ext/kev | awk '{print $3}')"
echo "test files on this machine:"
find ext/kev -name 'test*' -type f | sort                      # exactly the two
