#!/usr/bin/env python3
"""Check built GRAM datasets against the sizes and structure expected by the proposal.

numpy only. Examples:
  python check_datasets.py --root data
  python check_datasets.py --root data --only nqueens-8
  python check_datasets.py --root data --no-size-check     # structure only
Exit code is 1 if any check fails. The printed hashes are for the record: build the seeded
datasets (N-Queens, Sudoku generation, graph coloring) on both platforms and compare them.
"""
import argparse, hashlib, json, os, sys
import numpy as np

# Expected sizes: train/test rows (examples); groups = total_groups in the train metadata.
EXPECTED = {
    "nqueens-8": dict(train=7224, test=1240),
    "graph-coloring-8": dict(train=7002, test=255),
    "sudoku-generation-50k": dict(train=50000, test=10000),
    "sudoku-extreme-1k-aug-1000": dict(train=1_001_000, groups=1000),
}
KEYS = ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]


def load(split_dir):
    with open(os.path.join(split_dir, "dataset.json")) as f:
        meta = json.load(f)
    arr = {k: np.load(os.path.join(split_dir, f"all__{k}.npy"), mmap_mode="r") for k in KEYS}
    return meta, arr


def generic(meta, a):
    n, out = len(a["inputs"]), []
    out.append((a["inputs"].shape == a["labels"].shape == (n, meta["seq_len"]), "inputs/labels shape (n, seq_len)"))
    out.append((meta["vocab_size"] > int(a["inputs"].max()) and int(a["inputs"].min()) >= 0
                and int(a["labels"].max()) < meta["vocab_size"], "token ids inside vocab"))
    pi, gi = a["puzzle_indices"], a["group_indices"]
    out.append((pi[0] == 0 and pi[-1] == n and len(pi) == len(a["puzzle_identifiers"]) + 1, "puzzle_indices consistent"))
    out.append((gi[0] == 0 and len(gi) == meta["total_groups"] + 1 and gi[-1] == len(a["puzzle_identifiers"]),
                "group_indices consistent with total_groups"))
    return out


def valid_sudoku(digits):  # digits: (m, 81) values 1..9
    b = np.asarray(digits).reshape(-1, 9, 9)
    want = np.arange(1, 10)
    rows = (np.sort(b, axis=2) == want).all(axis=(1, 2))
    cols = (np.sort(b, axis=1) == want[None, :, None]).all(axis=(1, 2))
    boxes = b.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 9, 9)
    boxes = (np.sort(boxes, axis=2) == want).all(axis=(1, 2))
    return rows & cols & boxes


def task_nqueens(name, splits, root):
    out = []
    for sp, (meta, a) in splits.items():
        x, y = np.asarray(a["inputs"]), np.asarray(a["labels"])
        out.append((set(np.unique(y)) <= {1, 2} and set(np.unique(x)) <= {1, 2}, f"{sp}: tokens are empty=1/queen=2"))
        q = (y == 2).reshape(-1, 8, 8)
        cols = q.argmax(axis=2)
        ok = (q.sum(axis=2) == 1).all(axis=1) & (np.sort(cols, axis=1) == np.arange(8)).all(axis=1)
        r = np.arange(8)
        ok &= np.array([len(set(c + r)) == 8 and len(set(c - r)) == 8 for c in cols])
        out.append((bool(ok.all()), f"{sp}: every label is a valid 8-queens solution"))
        out.append((bool(((x == 2) <= (y == 2)).all()), f"{sp}: input queens are a subset of the label queens"))
        out.append((set(np.unique((x == 2).sum(axis=1))) <= {1, 2, 3}, f"{sp}: inputs keep 1-3 queens (5-7 removed)"))
        ns = os.path.join(root, name, sp, "all__num_solutions.npy")
        if os.path.exists(ns):
            k = np.load(ns)
            print(f"      info {sp}: mean valid solutions per unique input = {len(k) / (1.0 / k).sum():.3f}"
                  f" (paper: 1.65 on average, Appendix C.2)")
    tr = {bytes(r) for r in np.asarray(splits["train"][1]["inputs"])}
    te = {bytes(r) for r in np.asarray(splits["test"][1]["inputs"])}
    out.append((not (tr & te), "no input appears in both train and test"))
    return out


def task_graph(name, splits, root):
    out, n = [], 8
    idx = [(i, j) for i in range(n) for j in range(i, n)]
    for sp, (meta, a) in splits.items():
        x, y = np.asarray(a["inputs"]), np.asarray(a["labels"])
        diag = [p for p, (i, j) in enumerate(idx) if i == j]
        off = [p for p, (i, j) in enumerate(idx) if i != j]
        out.append(((x[:, diag] == 0).all() and set(np.unique(x[:, off])) <= {1, 2}, f"{sp}: diagonal=0, off-diagonal 1/2"))
        out.append((set(np.unique(y[:, :n])) <= {3, 4, 5} and (y[:, n:] == 0).all(), f"{sp}: first 8 label tokens are colours 3-5, rest 0"))
        bad = 0
        for p in off:
            i, j = idx[p]
            bad += int(((x[:, p] == 2) & (y[:, i] == y[:, j])).sum())
        out.append((bad == 0, f"{sp}: every label is a proper colouring ({bad} conflicting edges)"))
    return out


def task_sudoku_gen(name, splits, root):
    out = []
    for sp, (meta, a) in splits.items():
        x, y = np.asarray(a["inputs"]), np.asarray(a["labels"])
        out.append((bool((x == 1).all()), f"{sp}: inputs are blank boards"))
        out.append((int(y.min()) >= 2 and int(y.max()) <= 10 and bool(valid_sudoku(y - 1).all()), f"{sp}: every label is a valid Sudoku grid"))
        out.append((len(np.unique(y, axis=0)) == len(y), f"{sp}: boards are unique"))
    ov = len({bytes(r) for r in np.asarray(splits["train"][1]["labels"])} &
             {bytes(r) for r in np.asarray(splits["test"][1]["labels"])})
    print(f"      info train/test board overlap = {ov}")
    return out


def task_sudoku_extreme(name, splits, root):
    out = []
    rng = np.random.default_rng(0)
    for sp, (meta, a) in splits.items():
        m = min(20000, len(a["inputs"]))
        rows = np.sort(rng.choice(len(a["inputs"]), size=m, replace=False))
        x, y = np.asarray(a["inputs"][rows]), np.asarray(a["labels"][rows])
        out.append((bool(valid_sudoku(y - 1).all()), f"{sp}: labels valid ({m} sampled rows)"))
        out.append((bool(((x == 1) | (x == y)).all()), f"{sp}: given clues are preserved in the label ({m} sampled rows)"))
    return out


TASKS = dict(zip(EXPECTED, [task_nqueens, task_graph, task_sudoku_gen, task_sudoku_extreme]))


def digest(splits):
    h = hashlib.sha256()
    for sp in sorted(splits):
        for k in ("inputs", "labels"):
            h.update(np.ascontiguousarray(splits[sp][1][k]).tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-size-check", action="store_true")
    args = ap.parse_args()
    failed, checked = 0, 0
    for name, fn in TASKS.items():
        if args.only and name not in args.only:
            continue
        d = os.path.join(args.root, name)
        if not os.path.isdir(d):
            print(f"SKIP {name}: {d} not found")
            continue
        checked += 1
        print(f"== {name}")
        splits = {sp: load(os.path.join(d, sp)) for sp in ("train", "test") if os.path.isdir(os.path.join(d, sp))}
        res = []
        for sp, (meta, a) in splits.items():
            res += [(ok, f"{sp}: {msg}") for ok, msg in generic(meta, a)]
            print(f"      info {sp}: rows={len(a['inputs'])} groups={meta['total_groups']} seq_len={meta['seq_len']} vocab={meta['vocab_size']}")
        if not args.no_size_check:
            exp = EXPECTED[name]
            for sp in ("train", "test"):
                if exp.get(sp) is not None and sp in splits:
                    got = len(splits[sp][1]["inputs"])
                    res.append((got == exp[sp], f"{sp} rows = {exp[sp]} (got {got})"))
            if "groups" in exp:
                res.append((splits["train"][0]["total_groups"] == exp["groups"], f"train groups = {exp['groups']}"))
        res += fn(name, splits, args.root)
        for ok, msg in res:
            print(("  PASS  " if ok else "  FAIL  ") + msg)
            failed += (not ok)
        print(f"      sha256[:16] of inputs+labels = {digest(splits)}")
    if checked == 0:
        print("nothing checked: no dataset folder found under", args.root)
        sys.exit(1)
    print("\nALL PASSED" if failed == 0 else f"\n{failed} CHECK(S) FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
