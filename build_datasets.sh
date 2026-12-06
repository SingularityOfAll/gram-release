#!/bin/bash
# Dec 6-9 setup: build the three Claim 1/2 datasets with the exact commands used by the project.
# Run from the root of the gram-release clone, with internet on (graph coloring and Sudoku
# generation download from the Hugging Face Hub). Put check_datasets.py next to pretrain.py.
#
# N-Queens 8x8: --remove-counts 5 6 7 (the README setting) gives 7,224 train / 1,240 test, the
# sizes in the paper (Appendix C.2). The builder's own docstring example (3 4 5) gives
# 14,244 / 2,500 and is NOT the paper's dataset.
set -euo pipefail
DATA=${DATA:-data}
mkdir -p "$DATA"

python dataset/build_nqueens_dataset.py --n 8 --remove-counts 5 6 7 --output-dir "$DATA/nqueens-8"
python dataset/build_graph_coloring_dataset.py --config-name graph-coloring-8 --output-dir "$DATA/graph-coloring-8"
python dataset/build_sudoku_generation_dataset.py --output-dir "$DATA/sudoku-generation-50k" --train-size 50000 --test-size 10000

# Sudoku-Extreme (already built on Kaggle; rebuild only if needed). This builder has no seed
# argument, so every build draws a different 1,000-puzzle subset and different augmentations:
# archive the built folder and record its hash from check_datasets.py.
# python dataset/build_sudoku_dataset.py --output-dir "$DATA/sudoku-extreme-1k-aug-1000" --subsample-size 1000 --num-aug 1000

# Record what produced the data
{
  echo "built: $(date -u +%FT%TZ)"
  echo "gram-release commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  python --version
  python -c "import numpy; print('numpy', numpy.__version__)"
} > "$DATA/BUILD_INFO.txt"

python check_datasets.py --root "$DATA"
