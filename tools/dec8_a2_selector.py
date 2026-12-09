#!/usr/bin/env python3
"""A2: majority vote vs value-head best-of-N vs random pick, computed offline from a captured evaluation.

  python tools/dec8_a2_selector.py --cap cap.npz --ns 5 10 20 --json out.json [--eval-log eval.log]

--eval-log cross-checks N = K against the repository's own Sudoku/majority_exact, Sudoku/best_of_n_exact,
Sudoku/exact_pass@1 and exact_pass@K lines, which proves that the capture and the selector code agree with the evaluator.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dec8_lib as L  # noqa: E402


def read_metrics(path):
    m = {}
    for line in open(path, errors="replace"):
        g = re.match(r"^\s*(\S+/\S+)\s*:\s*(-?\d+(?:\.\d+)?)\s*$", line)
        if g:
            m[g.group(1)] = float(g.group(2))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True)
    ap.add_argument("--ns", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--json", default=None)
    ap.add_argument("--eval-log", default=None)
    a = ap.parse_args()
    z = np.load(a.cap)
    K = z["preds"].shape[0]
    value = z["value"] if "value" in z.files else None
    tab = L.selector_table(z["exact"], z["token"], z["qhalt"], z["preds"], value, z["valid"], sorted(set(a.ns + [K])))
    print(f"K={K}  puzzles={tab[K]['puzzles']}  value head captured: {value is not None}")
    cols = ["per_sample_exact", "random_pick_exact", "majority_exact", "value_best_exact", "oracle_exact"]
    print(f"{'N':>4} " + " ".join(f"{c:>18}" for c in cols))
    for n in sorted(k for k in tab if isinstance(k, int)):
        print(f"{n:>4} " + " ".join(f"{tab[n].get(c, float('nan')):18.4f}" for c in cols))
    if value is not None:
        print("value head:", {k: round(v, 4) for k, v in tab["value_head"].items()})
    problems = []
    if value is not None:
        v = tab["value_head"]
        if not (0.0 <= v["min"] and v["max"] <= 1.0):
            problems.append("value_pred outside [0, 1]")
        if not v["std"] > 0:
            problems.append("value_pred is constant")
    if a.eval_log:
        m = read_metrics(a.eval_log)
        pairs = [("Sudoku/majority_exact", tab[K]["majority_exact"]),
                 ("Sudoku/exact_pass@1", float(np.asarray(z["exact"][0])[np.asarray(z["valid"][0])].mean())),
                 (f"Sudoku/exact_pass@{K}", tab[K]["oracle_exact"])]
        if value is not None:
            pairs.append(("Sudoku/best_of_n_exact", tab[K]["value_best_exact"]))
        for key, mine in pairs:
            if key not in m:
                # the evaluator omits best_of_n lines when both of its sums are 0
                if key == "Sudoku/best_of_n_exact" and mine == 0.0:
                    print(f"  OK   {key}: absent in the log because the value-selected exact accuracy is 0 (mine: 0.0000)")
                    continue
                problems.append(f"{key} missing from the evaluator log")
                continue
            ok = abs(m[key] - mine) < 5e-4  # the log prints 4 decimals
            print(f"  {'OK  ' if ok else 'DIFF'} {key}: evaluator {m[key]:.4f} vs offline {mine:.4f}")
            if not ok:
                problems.append(f"{key}: evaluator {m[key]:.4f} != offline {mine:.4f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({str(k): v for k, v in tab.items()}, f, indent=1)
    print("A2 SELECTOR CHECK:", "PASS" if not problems else "FAIL: " + "; ".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
