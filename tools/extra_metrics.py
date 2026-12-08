#!/usr/bin/env python3
"""Metrics the released evaluators do not report. Both work on saved .npy arrays of token ids.

N-Queens (tokens: 0 pad, 1 empty, 2 queen; arrays of shape (M, n*n)):
    python tools/extra_metrics.py nqueens --inputs test_inputs.npy --preds preds.npy
  valid           = exactly n queens, none attacking (what NQueens/majority_exact checks)
  clue-consistent = valid AND every queen given in the input is still on the board
  95% CI: bootstrap over UNIQUE inputs (an input with k solutions appears k times in the test set).

Sudoku generation (tokens are digit + 1, as in build_sudoku_dataset.py; pass --offset 0 for plain digits):
    python tools/extra_metrics.py sudoku-gen --boards generated.npy
  validity  : every row, column and 3x3 box holds 1..9 once (pass line: >= 89.1 %)
  uniqueness: fraction of VALID boards that are distinct (pass line: >= 99 %)
"""
import argparse
import sys

import numpy as np


def nqueens_valid(preds, n):
    q = preds.reshape(-1, n, n) == 2
    ok = (q.sum(axis=(1, 2)) == n) & (q.sum(axis=2) == 1).all(axis=1) & (q.sum(axis=1) == 1).all(axis=1)
    r, c = np.indices((n, n))
    for diff in (r - c, r + c):
        for k in np.unique(diff):
            ok &= q[:, diff == k].sum(axis=1) <= 1
    return ok


def bootstrap_ci(success, group_ids, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    n_groups = group_ids.max() + 1
    s = np.bincount(group_ids, weights=success.astype(float), minlength=n_groups)
    cnt = np.bincount(group_ids, minlength=n_groups).astype(float)
    accs = []
    for _ in range(reps):
        pick = rng.integers(0, n_groups, n_groups)
        accs.append(s[pick].sum() / cnt[pick].sum())
    return np.percentile(accs, [2.5, 97.5])


def run_nqueens(args):
    inputs, preds = np.load(args.inputs), np.load(args.preds)
    assert inputs.shape == preds.shape, f"shape mismatch {inputs.shape} vs {preds.shape}"
    n = int(round(inputs.shape[1] ** 0.5))
    valid = nqueens_valid(preds, n)
    kept = ((inputs == 2) <= (preds == 2)).all(axis=1)
    clue = valid & kept
    _, gid = np.unique(inputs, axis=0, return_inverse=True)
    gid = gid.reshape(-1)
    print(f"{len(inputs)} instances, {gid.max() + 1} unique inputs")
    for name, arr in (("valid", valid), ("clue-consistent", clue)):
        lo, hi = bootstrap_ci(arr, gid, seed=args.seed)
        print(f"{name:16s}: {100 * arr.mean():6.2f} %   95% CI [{100 * lo:.2f}, {100 * hi:.2f}]")
    print(f"valid but a given queen was moved: {int((valid & ~kept).sum())} instances")


def sudoku_valid(digits):
    b = digits.reshape(-1, 9, 9)
    want = np.arange(1, 10)
    boxes = b.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 9, 9)
    ok = (b >= 1).all(axis=(1, 2)) & (b <= 9).all(axis=(1, 2))
    for view in (b, b.transpose(0, 2, 1), boxes):
        ok &= (np.sort(view, axis=2) == want).all(axis=(1, 2))
    return ok


def run_sudoku_gen(args):
    boards = np.load(args.boards).astype(np.int64) - args.offset
    assert boards.ndim == 2 and boards.shape[1] == 81, f"expected (M, 81), got {boards.shape}"
    valid = sudoku_valid(boards)
    nv = int(valid.sum())
    uniq = len(np.unique(boards[valid], axis=0)) if nv else 0
    print(f"{len(boards)} boards")
    print(f"valid  : {nv} = {100 * nv / len(boards):.2f} %   (pass: >= 89.1 %)")
    frac = uniq / nv if nv else 0.0
    print(f"unique : {uniq} of {nv} valid = {100 * frac:.2f} %   (pass: >= 99 %)")
    sys.exit(0 if (100 * nv / len(boards) >= 89.1 and frac >= 0.99) else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("nqueens")
    a.add_argument("--inputs", required=True)
    a.add_argument("--preds", required=True)
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("sudoku-gen")
    b.add_argument("--boards", required=True)
    b.add_argument("--offset", type=int, default=1)
    args = ap.parse_args()
    run_nqueens(args) if args.cmd == "nqueens" else run_sudoku_gen(args)


if __name__ == "__main__":
    main()
