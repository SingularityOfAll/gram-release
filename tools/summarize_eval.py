#!/usr/bin/env python3
"""Table of the metrics A1/A2 need, read from eval_pass_at_k.py logs (the RESULTS block).
    python tools/summarize_eval.py a1_logs/gram_nq_alpha_*.log
    python tools/summarize_eval.py a2_logs/gram_sudoku_K*.log
N-Queens columns : N=1 = NQueens/exact_pass@1 (first sample), N=K = NQueens/majority_exact, oracle = exact_pass@K,
                   Cov@K = answer coverage averaged over test instances (sum count_k * answer_coverage_k / sum count_k).
Sudoku columns   : N=1, majority vote, best-of-N by the value head (needs --use_online_value_head), and
                   random pick = Sudoku/avg_correctness_ratio (the expected accuracy of picking one of the K samples at random).
Note: NQueens/pass@k is TOKEN accuracy; the exact one is NQueens/exact_pass@k.
"""
import os
import re
import sys


def natural(s):
    s = re.sub(r"\.log$", "", s)  # keep decimals such as alpha_0.5 together and in numeric order
    return [float(t) if re.fullmatch(r"\d+\.?\d*", t) else t for t in re.split(r"(\d+\.?\d*)", s)]


def parse(path):
    vals, on = {}, False
    for ln in open(path, errors="replace"):
        if ln.lstrip().startswith("RESULTS"):
            on = True
        m = re.match(r"^\s*(\S+/\S+)\s*:\s*(-?[0-9.]+(?:e[-+]?\d+)?|nan|inf)\s*$", ln)
        if on and m:
            vals[m.group(1)] = float(m.group(2))
    return vals


def pct(x):
    return f"{100 * x:6.2f}" if x is not None else "   n/a"


def main():
    files = sorted(sys.argv[1:], key=natural)
    if not files:
        sys.exit(__doc__)
    for f in files:
        v = parse(f)
        name = os.path.basename(f).replace(".log", "")
        if not v:
            print(f"{name:32s} no RESULTS block found")
            continue
        if any(k.startswith("NQueens/") for k in v):
            ks = [int(k.split("@")[1]) for k in v if k.startswith("NQueens/exact_pass@")]
            K = max(ks)
            cnt = {int(m.group(1)): v[k] for k in v if (m := re.match(r"NQueens/count_(\d+)sol$", k))}
            tot = sum(cnt.values())
            cov = sum(c * v.get(f"NQueens/answer_coverage_{n}sol", 0.0) for n, c in cnt.items()) / tot if tot else None
            print(f"{name:32s} N=1 {pct(v.get('NQueens/exact_pass@1'))}   N={K} vote {pct(v.get(f'NQueens/majority_exact'))}"
                  f"   oracle@{K} {pct(v.get(f'NQueens/exact_pass@{K}'))}   Cov@{K} {pct(cov)}"
                  f"   unique/puzzle {v.get('NQueens/avg_unique_samples', float('nan')):.2f}")
        elif any(k.startswith("Sudoku/") for k in v):
            ks = [int(k.split("@")[1]) for k in v if k.startswith("Sudoku/exact_pass@")]
            K = max(ks)
            print(f"{name:32s} N=1 {pct(v.get('Sudoku/exact_pass@1'))}   N={K} vote {pct(v.get('Sudoku/majority_exact'))}"
                  f"   value-head best-of-N {pct(v.get('Sudoku/best_of_n_exact'))}"
                  f"   random pick {pct(v.get('Sudoku/avg_correctness_ratio'))}   oracle@{K} {pct(v.get(f'Sudoku/exact_pass@{K}'))}")
        else:
            print(f"{name:32s} " + ", ".join(f"{k}={x:.4f}" for k, x in sorted(v.items())[:6]))


if __name__ == "__main__":
    main()
