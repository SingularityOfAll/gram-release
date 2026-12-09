#!/usr/bin/env python3
"""Fixed, seeded random subset of a Sudoku-Extreme test split (for data_paths_test).

Writes <dst>/test/ in exactly the format dataset/build_sudoku_dataset.py writes (the test split has no
augmentation: one puzzle per group, one example per puzzle), plus identifiers.json and the chosen indices.

    python tools/make_sudoku_test_subset.py --src data/sudoku-extreme-1k-aug-1000 \
        --dst data/sudoku-extreme-1k-aug-1000-test1k --n 1000 --seed 42

Use it as   data_paths_test="[data/sudoku-extreme-1k-aug-1000-test1k]"   in pretrain.py and
as          --data_paths "['data/sudoku-extreme-1k-aug-1000-test1k']"   in eval_pass_at_k.py.
"""
import argparse
import json
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/sudoku-extreme-1k-aug-1000")
    ap.add_argument("--dst", default="data/sudoku-extreme-1k-aug-1000-test1k")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    # NOTE: keep 'sudoku' in the dst name, eval_pass_at_k.py and the loss head detect the task from the path.
    assert "sudoku" in args.dst.lower(), "dst must contain 'sudoku'"

    src = os.path.join(args.src, "test")
    load = lambda k: np.load(os.path.join(src, f"all__{k}.npy"))
    inputs, labels = load("inputs"), load("labels")
    groups, puzzles, ids = load("group_indices"), load("puzzle_indices"), load("puzzle_identifiers")
    m = len(inputs)
    # the test split must be one puzzle per group and one example per puzzle, or slicing by row would be wrong
    assert len(groups) == m + 1 and (np.diff(groups) == 1).all(), "test groups are not one puzzle each"
    assert len(puzzles) == m + 1 and (np.diff(puzzles) == 1).all(), "test puzzles are not one example each"
    assert args.n <= m, f"only {m} test puzzles available"

    idx = np.sort(np.random.default_rng(args.seed).choice(m, size=args.n, replace=False))
    out = os.path.join(args.dst, "test")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "all__inputs.npy"), inputs[idx])
    np.save(os.path.join(out, "all__labels.npy"), labels[idx])
    np.save(os.path.join(out, "all__group_indices.npy"), np.arange(args.n + 1, dtype=groups.dtype))
    np.save(os.path.join(out, "all__puzzle_indices.npy"), np.arange(args.n + 1, dtype=puzzles.dtype))
    np.save(os.path.join(out, "all__puzzle_identifiers.npy"), ids[idx])

    meta = json.load(open(os.path.join(src, "dataset.json")))
    meta["total_groups"] = args.n
    meta["total_puzzles"] = args.n
    json.dump(meta, open(os.path.join(out, "dataset.json"), "w"))
    if os.path.exists(os.path.join(args.src, "identifiers.json")):
        shutil.copy(os.path.join(args.src, "identifiers.json"), os.path.join(args.dst, "identifiers.json"))
    json.dump({"seed": args.seed, "src": args.src, "indices": idx.tolist()},
              open(os.path.join(args.dst, "subset_indices.json"), "w"))
    print(f"wrote {args.n} of {m} test puzzles to {args.dst}/test (seed {args.seed})")


if __name__ == "__main__":
    main()
