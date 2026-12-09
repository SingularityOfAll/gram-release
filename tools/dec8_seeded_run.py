#!/usr/bin/env python3
"""Run a dataset builder with the python and numpy RNGs seeded, so the build is reproducible.
usage: python tools/dec8_seeded_run.py SEED dataset/build_sudoku_dataset.py [builder args...]
The builder is executed unchanged (runpy); only the RNG state at start differs from a plain run."""
import os
import random
import runpy
import sys

import numpy as np

if len(sys.argv) < 3:
    sys.exit(__doc__)
seed, script = int(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.argv = [script] + sys.argv[3:]
random.seed(seed)
np.random.seed(seed)
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
