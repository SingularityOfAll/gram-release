#!/usr/bin/env python3
"""Self-test for build_nqueens_single_label.py, make_sudoku_test_subset.py and extra_metrics.py.
Needs only numpy.   python tools/selftest_tools.py   (run from the repo root or from tools/)"""
import itertools
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extra_metrics as em  # noqa: E402


def solutions(n):  # backtracking order, as in build_nqueens_dataset.py
    out = []

    def rec(board):
        if len(board) == n:
            out.append(tuple(board))
            return
        for c in range(n):
            if all(c != b and abs(c - b) != len(board) - r for r, b in enumerate(board)):
                rec(board + [c])

    rec([])
    return out


def to_board(cols, n):
    b = np.ones((n, n), dtype=np.uint8)  # empty = token 1
    for r, c in enumerate(cols):
        b[r, c] = 2  # queen = token 2
    return b.reshape(-1)


def test_single_label(tmp):
    n, sols = 8, solutions(8)
    S = np.array(sols)
    items = []
    for s in sols:
        for rm in itertools.combinations(range(n), 5):  # keep 3 queens, so many inputs have several solutions
            inp = to_board(s, n).copy().reshape(n, n)
            for r in rm:
                inp[r, :] = 1
            inp = inp.reshape(-1)
            qs = np.argwhere(inp.reshape(n, n) == 2)
            k = int(np.all([S[:, r] == c for r, c in qs], axis=0).sum())
            items.append((inp, to_board(s, n), k))
    rng = np.random.default_rng(0)
    rng.shuffle(items)
    m = len(items)
    src, dst = os.path.join(tmp, "nqueens-8"), os.path.join(tmp, "nqueens-8-single")
    for split in ("train", "test"):
        d = os.path.join(src, split)
        os.makedirs(d)
        np.save(f"{d}/all__inputs.npy", np.stack([i[0] for i in items]))
        np.save(f"{d}/all__labels.npy", np.stack([i[1] for i in items]))
        np.save(f"{d}/all__num_solutions.npy", np.array([i[2] for i in items], dtype=np.int32))
        np.save(f"{d}/all__group_indices.npy", np.arange(m + 1, dtype=np.int32))
        np.save(f"{d}/all__puzzle_indices.npy", np.arange(m + 1, dtype=np.int32))
        np.save(f"{d}/all__puzzle_identifiers.npy", np.zeros(m, dtype=np.int32))
        json.dump({"seq_len": 64, "vocab_size": 3, "total_groups": m, "total_puzzles": m,
                   "mean_puzzle_examples": 1, "sets": ["all"]}, open(f"{d}/dataset.json", "w"))
    subprocess.run([sys.executable, os.path.join(HERE, "build_nqueens_single_label.py"), "--src", src, "--dst", dst],
                   check=True, capture_output=True)
    ld = lambda k: np.load(f"{dst}/train/all__{k}.npy")
    inp, lab = ld("inputs"), ld("labels")
    assert len(np.unique(inp, axis=0)) == len(inp), "inputs must be unique"
    assert len(inp) == len(np.unique(np.stack([i[0] for i in items]), axis=0))
    for a, b in zip(inp, lab):  # label must be the FIRST compatible solution in backtracking order
        first = next(t for t in sols if all(a.reshape(n, n)[r, c] != 2 or t[r] == c for r in range(n) for c in range(n)))
        assert (b == to_board(first, n)).all()
    k = len(inp)
    assert k < m, "test data must contain duplicated inputs"
    assert max(i[2] for i in items) > 1
    assert ld("group_indices").dtype == np.int32 and len(ld("group_indices")) == k + 1
    assert json.load(open(f"{dst}/train/dataset.json"))["total_groups"] == k
    assert os.path.exists(f"{dst}/test/all__inputs.npy")
    print(f"single-label builder OK ({m} -> {k} examples)")


def test_subset(tmp):
    m = 60
    rng = np.random.default_rng(1)
    src = os.path.join(tmp, "sudoku-x")
    d = os.path.join(src, "test")
    os.makedirs(d)
    inp = rng.integers(1, 11, (m, 81)).astype(np.uint8)
    np.save(f"{d}/all__inputs.npy", inp)
    np.save(f"{d}/all__labels.npy", rng.integers(1, 11, (m, 81)).astype(np.uint8))
    np.save(f"{d}/all__group_indices.npy", np.arange(m + 1, dtype=np.int32))
    np.save(f"{d}/all__puzzle_indices.npy", np.arange(m + 1, dtype=np.int32))
    np.save(f"{d}/all__puzzle_identifiers.npy", np.zeros(m, dtype=np.int32))
    json.dump({"seq_len": 81, "total_groups": m, "total_puzzles": m, "mean_puzzle_examples": 1, "sets": ["all"]},
              open(f"{d}/dataset.json", "w"))
    outs = []
    for tag in ("a", "b"):
        dst = os.path.join(tmp, f"sudoku-x-sub-{tag}")
        subprocess.run([sys.executable, os.path.join(HERE, "make_sudoku_test_subset.py"), "--src", src, "--dst", dst,
                        "--n", "10", "--seed", "42"], check=True, capture_output=True)
        outs.append(dst)
    idx = json.load(open(f"{outs[0]}/subset_indices.json"))["indices"]
    assert idx == sorted(set(idx)) and len(idx) == 10
    assert idx == json.load(open(f"{outs[1]}/subset_indices.json"))["indices"], "subset must be reproducible"
    o = np.load(f"{outs[0]}/test/all__inputs.npy")
    assert o.dtype == inp.dtype and (o == inp[idx]).all()
    assert json.load(open(f"{outs[0]}/test/dataset.json"))["total_groups"] == 10
    assert (np.load(f"{outs[0]}/test/all__group_indices.npy") == np.arange(11)).all()
    print("sudoku subset builder OK")


def test_metrics():
    n, sols = 8, solutions(8)
    assert len(sols) == 92
    given = to_board(sols[0], n).reshape(n, n).copy()
    given[0, :], given[3, :], given[5, :] = 1, 1, 1  # three queens removed
    given = given.reshape(-1)
    other = next(s for s in sols if to_board(s, n)[given == 2].tolist() != [2] * int((given == 2).sum()))  # drops a clue
    bad = to_board(sols[0], n).copy()
    bad[to_board(sols[0], n) == 2] = 1
    bad[:8] = 2  # a whole row of queens
    preds = np.stack([to_board(sols[0], n), to_board(other, n), bad])
    inputs = np.stack([given] * 3)
    valid = em.nqueens_valid(preds, n)
    kept = ((inputs == 2) <= (preds == 2)).all(axis=1)
    assert valid.tolist() == [True, True, False] and kept.tolist() == [True, False, False]
    b = np.zeros((3, 9, 9), dtype=np.int64)
    base = (np.arange(9)[:, None] * 3 + np.arange(9)[:, None] // 3 + np.arange(9)[None, :]) % 9 + 1
    b[0], b[1] = base, base[:, ::-1]
    b[2] = base
    b[2, 0, 0] = b[2, 0, 1]  # duplicate in a row
    assert em.sudoku_valid(b.reshape(3, 81)).tolist() == [True, True, False]
    print("metric functions OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_single_label(tmp)
        test_subset(tmp)
    test_metrics()
    print("ALL OK")
