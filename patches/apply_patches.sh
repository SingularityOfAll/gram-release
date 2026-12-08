#!/bin/bash
# Run from the repo root (the gram-release folder) at the commit the patches were made against.
set -e
P="patches/a1_a4_gram_losses.patch patches/a1_trm_eval.patch patches/save_majority_preds.patch"
for p in $P; do git apply --check $p; done
for p in $P; do git apply $p; done
python -m py_compile models/recursive_reasoning/gram.py models/losses.py eval_pass_at_k.py evaluators/nqueens.py evaluators/sudoku.py
python tools/selftest_tools.py
git status --short
