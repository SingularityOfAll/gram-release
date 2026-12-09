#!/usr/bin/env python3
"""A3 (N-Queens, single-target labels): one fixed label per training input.

  python tools/dec8_a3_single_label.py build  --src data/nqueens-8 --dst data/nqueens-8-single
  python tools/dec8_a3_single_label.py verify --src data/nqueens-8 --dst data/nqueens-8-single [--expect-train 4376 --expect-test 1240]

Canonical order: the order in which the dataset builder's backtracking search finds the solutions, i.e. the
queen-column-per-row tuple in lexicographic order. For every unique training input the kept label is the first
valid solution in that order. The kept rows are a subset of the core training rows, in their original order.
The test split is copied unchanged. The directory name keeps 'nqueens' because the loss head picks the task from the path.
"""
import argparse
import json
import os
import shutil
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dec8_lib as L  # noqa: E402

N = 8


def build(src, dst):
    meta, a = L.load_split(os.path.join(src, "train"))
    x, y = np.asarray(a["inputs"]), np.asarray(a["labels"])
    best = {}  # input bytes -> (cols tuple, row)
    for i in range(len(x)):
        cols = L.board_to_cols(y[i], N)
        if cols is None:
            raise SystemExit(f"row {i}: label is not one queen per row")
        key = x[i].tobytes()
        if key not in best or cols < best[key][0]:
            best[key] = (cols, i)
    rows = np.array(sorted(r for _, r in best.values()))
    L.write_split(os.path.join(dst, "train"), x[rows], y[rows], meta)
    nsol_path = os.path.join(src, "train", "all__num_solutions.npy")
    if os.path.exists(nsol_path):
        np.save(os.path.join(dst, "train", "all__num_solutions.npy"), np.load(nsol_path)[rows])
    test_dst = os.path.join(dst, "test")
    if os.path.exists(test_dst):
        shutil.rmtree(test_dst)
    shutil.copytree(os.path.join(src, "test"), test_dst)
    shutil.copy(os.path.join(src, "identifiers.json"), os.path.join(dst, "identifiers.json"))
    print(f"train: {len(x)} examples, {len(best)} unique inputs -> kept {len(rows)} (one label per input)")
    print(f"test : copied unchanged ({len(np.load(os.path.join(test_dst, 'all__inputs.npy'), mmap_mode='r'))} examples)")
    print(f"dropped {len(x) - len(rows)} rows")


def verify(src, dst, expect_train=None, expect_test=None):
    fails = 0

    def check(ok, msg):
        nonlocal fails
        print(("  PASS  " if ok else "  FAIL  ") + msg)
        fails += (not ok)

    ms, a = L.load_split(os.path.join(src, "train"))
    md, b = L.load_split(os.path.join(dst, "train"))
    xs, ys = np.asarray(a["inputs"]), np.asarray(a["labels"])
    xd, yd = np.asarray(b["inputs"]), np.asarray(b["labels"])
    uniq_src = {r.tobytes() for r in xs}
    uniq_dst = [r.tobytes() for r in xd]
    check(len(set(uniq_dst)) == len(uniq_dst), "no input appears twice in the single-label train set")
    check(set(uniq_dst) == uniq_src, f"inputs are exactly the core train inputs ({len(uniq_src)} unique)")
    check(len(xd) == len(uniq_src), f"rows = unique inputs ({len(xd)} == {len(uniq_src)})")
    if expect_train is not None:
        check(len(xd) == expect_train, f"train rows = {expect_train} (got {len(xd)})")
    check(md["total_groups"] == len(xd) and len(b["group_indices"]) == len(xd) + 1, "metadata and group_indices agree with the row count")
    sols = L.all_queens_solutions(N)
    sol_boards = {c: np.array([[2 if cc == col else 1 for col in range(N)] for cc in c]).reshape(-1) for c in sols}
    ok_valid = ok_sub = ok_canon = True
    for i in range(len(xd)):
        cols = L.board_to_cols(yd[i], N)
        ok_valid &= cols in sol_boards
        q_in = xd[i] == 2
        ok_sub &= bool(((yd[i] == 2) | ~q_in).all())
        compat = [c for c in sols if (sol_boards[c][q_in] == 2).all()]
        ok_canon &= (cols == min(compat))
    check(bool(ok_valid), "every label is a valid 8-queens solution")
    check(bool(ok_sub), "every input queen is kept in the label")
    check(bool(ok_canon), "every label is the first valid solution (canonical order) among ALL solutions compatible with its input")
    mt, ta = L.load_split(os.path.join(src, "test"))
    mt2, tb = L.load_split(os.path.join(dst, "test"))
    same = all(np.array_equal(ta[k], tb[k]) for k in L.KEYS) and mt == mt2
    check(same, "test split is identical to the core test split")
    if expect_test is not None:
        check(len(tb["inputs"]) == expect_test, f"test rows = {expect_test} (got {len(tb['inputs'])})")
    ns = Counter()
    for i in range(len(xd)):
        q_in = xd[i] == 2
        ns[sum(1 for c in sols if (sol_boards[c][q_in] == 2).all())] += 1
    print("      info: solutions per kept input ->", dict(sorted(ns.items())))
    print("\nA3 VERIFY: " + ("ALL PASSED" if not fails else f"{fails} CHECK(S) FAILED"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "verify"])
    ap.add_argument("--src", default="data/nqueens-8")
    ap.add_argument("--dst", default="data/nqueens-8-single")
    ap.add_argument("--expect-train", type=int, default=None)
    ap.add_argument("--expect-test", type=int, default=None)
    args = ap.parse_args()
    build(args.src, args.dst) if args.mode == "build" else verify(args.src, args.dst, args.expect_train, args.expect_test)
