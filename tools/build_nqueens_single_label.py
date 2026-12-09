#!/usr/bin/env python3
"""A3: N-Queens training set with ONE fixed label per input.

Reads a dataset built by dataset/build_nqueens_dataset.py (the train split lists an input k times,
once per valid solution) and keeps, for every unique input, the label that comes first in
backtracking order (smallest queen-column sequence, row 0 first). The test split is copied unchanged.

    python tools/build_nqueens_single_label.py --src data/nqueens-8 --dst data/nqueens-8-single

The last lines print the epochs that give the same number of optimizer steps as the core run:
    steps = int(epochs * total_groups * mean_puzzle_examples / global_batch_size)   (pretrain.py)
"""
import argparse
import json
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/nqueens-8")
    ap.add_argument("--dst", default="data/nqueens-8-single")
    ap.add_argument("--core-epochs", type=int, default=450, help="epochs of the core run to match")
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--eval-interval", type=int, default=50)
    args = ap.parse_args()
    # NOTE: the dst path must contain 'nqueens': the loss head ('nqueen') and sampling_strategies.py ('nqueens')
    # pick the N-Queens verifier from the path, and without it labels would be compared one-to-one.
    assert "nqueens" in args.dst.lower(), "dst must contain 'nqueens' (the verifier is chosen from the path)"

    tr = os.path.join(args.src, "train")
    load = lambda k: np.load(os.path.join(tr, f"all__{k}.npy"))
    inputs, labels, nsol = load("inputs"), load("labels"), load("num_solutions")
    m = len(inputs)
    n = int(round(inputs.shape[1] ** 0.5))
    assert n * n == inputs.shape[1]

    # canonical order: queen column of every row, compared row 0 first (= backtracking order)
    cols = (labels.reshape(m, n, n) == 2).argmax(axis=2)
    assert ((labels.reshape(m, n, n) == 2).sum(axis=2) == 1).all(), "every label row must hold one queen"
    order = np.lexsort(cols.T[::-1])  # last key is primary, so pass columns n-1 ... 0
    rank = np.empty(m, dtype=np.int64)
    rank[order] = np.arange(m)

    _, inv = np.unique(inputs, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    best = np.full(inv.max() + 1, m, dtype=np.int64)
    np.minimum.at(best, inv, rank)
    sel = np.flatnonzero(rank == best[inv])  # ascending = original (shuffled) order
    k = len(sel)
    assert k == inv.max() + 1, "exactly one row per unique input expected"

    out_tr = os.path.join(args.dst, "train")
    os.makedirs(out_tr, exist_ok=True)
    np.save(os.path.join(out_tr, "all__inputs.npy"), inputs[sel])
    np.save(os.path.join(out_tr, "all__labels.npy"), labels[sel])
    np.save(os.path.join(out_tr, "all__num_solutions.npy"), nsol[sel])
    np.save(os.path.join(out_tr, "all__group_indices.npy"), np.arange(k + 1, dtype=np.int32))
    np.save(os.path.join(out_tr, "all__puzzle_indices.npy"), np.arange(k + 1, dtype=np.int32))
    np.save(os.path.join(out_tr, "all__puzzle_identifiers.npy"), np.zeros(k, dtype=np.int32))
    meta = json.load(open(os.path.join(tr, "dataset.json")))
    meta["total_groups"] = k
    meta["total_puzzles"] = k
    json.dump(meta, open(os.path.join(out_tr, "dataset.json"), "w"))

    # test split and identifiers unchanged
    if os.path.exists(os.path.join(args.dst, "test")):
        shutil.rmtree(os.path.join(args.dst, "test"))
    shutil.copytree(os.path.join(args.src, "test"), os.path.join(args.dst, "test"))
    if os.path.exists(os.path.join(args.src, "identifiers.json")):
        shutil.copy(os.path.join(args.src, "identifiers.json"), os.path.join(args.dst, "identifiers.json"))

    print(f"train examples: {m} -> {k} (one label per unique input)")
    print(f"solutions per input in the full train set: mean {m / k:.3f}, max {int(nsol.max())}")
    core_steps = int(args.core_epochs * m / args.batch)
    ep = args.core_epochs * m / k
    ep = max(args.eval_interval, int(round(ep / args.eval_interval)) * args.eval_interval)
    print(f"core run: {args.core_epochs} epochs = {core_steps} steps at batch {args.batch}")
    print(f"A3 run  : epochs={ep} eval_interval={args.eval_interval} -> {int(ep * k / args.batch)} steps")


if __name__ == "__main__":
    main()
