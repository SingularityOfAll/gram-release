"""Shared helpers for the Dec 8 completion notebook (numpy only; wandb is optional)."""
import hashlib
import json
import os
import re

import numpy as np

KEYS = ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]


# ----------------------------------------------------------------------------- datasets
def load_split(d):
    with open(os.path.join(d, "dataset.json")) as f:
        meta = json.load(f)
    arr = {k: np.load(os.path.join(d, f"all__{k}.npy"), mmap_mode="r") for k in KEYS}
    return meta, arr


def write_split(d, inputs, labels, meta):
    """Write a split in which every example is its own puzzle and its own group."""
    n = len(inputs)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "all__inputs.npy"), np.ascontiguousarray(inputs))
    np.save(os.path.join(d, "all__labels.npy"), np.ascontiguousarray(labels))
    np.save(os.path.join(d, "all__puzzle_identifiers.npy"), np.zeros(n, np.int32))
    np.save(os.path.join(d, "all__puzzle_indices.npy"), np.arange(n + 1, dtype=np.int32))
    np.save(os.path.join(d, "all__group_indices.npy"), np.arange(n + 1, dtype=np.int32))
    meta = dict(meta)
    meta.update(total_groups=n, total_puzzles=n, mean_puzzle_examples=1)
    with open(os.path.join(d, "dataset.json"), "w") as f:
        json.dump(meta, f)


def make_tiny(src, dst, train_n, test_n, test_src=None, test_rows=None):
    """src/{train,test} -> dst/{train,test}, first n rows of each (test rows can be chosen), one group per row.
    test_src: take the test split from another dataset folder (e.g. the 1,000-puzzle Sudoku test subset)."""
    for split, n in (("train", train_n), ("test", test_n)):
        base = test_src if (split == "test" and test_src) else src
        meta, a = load_split(os.path.join(base, split))
        rows = np.arange(n) if (split != "test" or test_rows is None) else np.asarray(test_rows)[:n]
        write_split(os.path.join(dst, split), np.asarray(a["inputs"][rows]), np.asarray(a["labels"][rows]), meta)
    with open(os.path.join(dst, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)
    return dst


def content_hash(d, order_insensitive=False):
    """sha256[:16] over inputs+labels of train and test. order_insensitive sorts the (input, label) rows first."""
    h = hashlib.sha256()
    for sp in ("train", "test"):
        p = os.path.join(d, sp)
        if not os.path.isdir(p):
            continue
        _, a = load_split(p)
        x, y = np.asarray(a["inputs"]), np.asarray(a["labels"])
        if order_insensitive:
            rows = sorted(x[i].tobytes() + y[i].tobytes() for i in range(len(x)))
            for r in rows:
                h.update(r)
        else:
            h.update(np.ascontiguousarray(x).tobytes())
            h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()[:16]


def valid_sudoku(digits):
    """digits: (m, 81) with values 1..9 -> (m,) bool"""
    b = np.asarray(digits).reshape(-1, 9, 9)
    want = np.arange(1, 10)
    rows = (np.sort(b, axis=2) == want).all(axis=(1, 2))
    cols = (np.sort(b, axis=1) == want[None, :, None]).all(axis=(1, 2))
    boxes = b.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 9, 9)
    boxes = (np.sort(boxes, axis=2) == want).all(axis=(1, 2))
    return rows & cols & boxes


# ----------------------------------------------------------------------------- N-Queens
def all_queens_solutions(n=8):
    """All n-queens solutions as column-per-row tuples, in backtracking (lexicographic) order."""
    sols = []

    def rec(cols):
        r = len(cols)
        if r == n:
            sols.append(tuple(cols))
            return
        for c in range(n):
            if all(c != cc and abs(c - cc) != r - rr for rr, cc in enumerate(cols)):
                rec(cols + [c])

    rec([])
    return sols


def board_to_cols(board_tokens, n=8):
    """tokens 1=empty, 2=queen, flattened (n*n,) -> tuple of queen column per row, or None if not one queen per row."""
    q = (np.asarray(board_tokens).reshape(n, n) == 2)
    if not (q.sum(axis=1) == 1).all():
        return None
    return tuple(int(c) for c in q.argmax(axis=1))


# ----------------------------------------------------------------------------- Weights & Biases (offline runs)
def wandb_runs(root="wandb"):
    import glob
    runs = [p for p in glob.glob(os.path.join(root, "offline-run-*")) if os.path.isdir(p)]
    return sorted(runs, key=os.path.getmtime)


def _wandb_file(run_dir):
    import glob
    fs = glob.glob(os.path.join(run_dir, "*.wandb"))
    return fs[0] if fs else None


def wandb_info(run_dir):
    """Read the metric names (and values when possible) of an offline W&B run.
    Returns dict(method, keys:set[str], series:{key:[(step,value)]}).
    Tries, in order: the W&B datastore reader (full history), wandb-summary.json (last values),
    and a plain scan of the .wandb file for key names."""
    f = _wandb_file(run_dir)
    # 1. full history through W&B's own reader
    if f:
        try:
            from wandb.proto import wandb_internal_pb2
            from wandb.sdk.internal import datastore

            ds = datastore.DataStore()
            ds.open_for_scan(f)
            series = {}
            while True:
                data = ds.scan_data()
                if data is None:
                    break
                pb = wandb_internal_pb2.Record()
                pb.ParseFromString(data)
                if pb.WhichOneof("record_type") != "history":
                    continue
                step = pb.history.step.num
                for it in pb.history.item:
                    key = it.key or "/".join(it.nested_key)
                    if not key or key.startswith("_"):
                        continue
                    try:
                        val = json.loads(it.value_json)
                    except Exception:
                        continue
                    series.setdefault(key, []).append((step, val))
            if series:
                return dict(method="datastore", keys=set(series), series=series)
        except Exception:
            pass
    # 2. summary file (last value of every logged key)
    for cand in (os.path.join(run_dir, "files", "wandb-summary.json"), os.path.join(run_dir, "wandb-summary.json")):
        if os.path.exists(cand):
            try:
                with open(cand) as fh:
                    summ = json.load(fh)
                keys = {k for k in summ if not k.startswith("_")}
                if keys:
                    return dict(method="summary", keys=keys, series={k: [(None, summ[k])] for k in keys})
            except Exception:
                pass
    # 3. raw scan of key names
    if f:
        with open(f, "rb") as fh:
            blob = fh.read()
        toks = {t.decode("ascii", "ignore") for t in re.findall(rb"[A-Za-z][A-Za-z0-9_./]{3,63}", blob)}
        return dict(method="strings", keys=toks, series={})
    return dict(method="none", keys=set(), series={})


def has_key(info, name):
    """True if a logged key equals name or ends with '/name' or is name's last path part (nested keys)."""
    last = name.split("/")[-1]
    for k in info["keys"]:
        if k == name or k.endswith("/" + name) or (info["method"] == "strings" and k == last):
            return True
    return False


# ----------------------------------------------------------------------------- A2 selectors (pure numpy)
def _auroc(score, label):
    """Rank-based AUROC with average ranks for ties; NaN when only one class is present."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    srt = score[order]
    _, inv, counts = np.unique(srt, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0  # 1-based average rank of each distinct value
    ranks = np.empty(len(score))
    ranks[order] = avg_rank[inv]
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def selector_table(exact, token, qhalt, preds, value, valid, ns, seed=0):
    """exact/token/qhalt/value: (K, P); preds: (K, P, L); valid: (K, P) or (P,). Only valid puzzles count
    (same rule as evaluators/sudoku.py). Returns {N: {...}}.
    majority_* replicates the evaluator: group identical predictions, sort groups by [count, mean q_halt] descending."""
    exact = np.asarray(exact, bool)
    token = np.asarray(token, float)
    qhalt = np.asarray(qhalt, float)
    valid = np.asarray(valid, bool)
    if valid.ndim == 2:
        valid = valid[0]
    keep = np.where(valid)[0]
    rng = np.random.default_rng(seed)
    out = {}
    for n in ns:
        if n > exact.shape[0]:
            continue
        maj_e = maj_t = 0.0
        for p in keep:
            groups = {}
            for k in range(n):
                g = groups.setdefault(preds[k, p].tobytes(), [0, 0.0, k])  # count, sum q, first sample index
                g[0] += 1
                g[1] += 1.0 / (1.0 + np.exp(-float(qhalt[k, p])))
            items = [(h, [g[0], g[1] / g[0]], g[2]) for h, g in groups.items()]
            items = sorted(items, key=lambda it: it[1], reverse=True)
            first = items[0][2]
            maj_e += float(exact[first, p])
            maj_t += float(token[first, p])
        P = len(keep)
        row = dict(
            puzzles=int(P),
            per_sample_exact=float(exact[:n][:, keep].mean()),
            random_pick_exact=float(exact[rng.integers(0, n, size=P), keep].mean()),
            majority_exact=maj_e / P,
            majority_token=maj_t / P,
            oracle_exact=float(exact[:n][:, keep].any(axis=0).mean()),
        )
        if value is not None:
            v = np.asarray(value, float)
            best = v[:n][:, keep].argmax(axis=0)
            row["value_best_exact"] = float(exact[best, keep].mean())
            row["value_best_token"] = float(token[best, keep].mean())
        out[n] = row
    if value is not None:
        v = np.asarray(value, float)[:, keep]
        e = exact[:, keep]
        out["value_head"] = dict(
            mean=float(v.mean()), std=float(v.std()), min=float(v.min()), max=float(v.max()),
            mean_when_correct=float(v[e].mean()) if e.any() else float("nan"),
            mean_when_wrong=float(v[~e].mean()) if (~e).any() else float("nan"),
            auroc_exact=_auroc(v.ravel(), e.ravel()),
            corr_with_token_acc=float(np.corrcoef(v.ravel(), token[:, keep].ravel())[0, 1]) if v.std() > 0 else float("nan"),
        )
    return out
