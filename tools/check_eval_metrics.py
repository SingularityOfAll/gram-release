#!/usr/bin/env python3
"""Check that in-training evaluation logs exact_accuracy (the W&B check, Dec 6-9 timeline).

pretrain.py runs wandb.log(metrics) and then prints "EVAL_METRICS step=S {metrics}" with the same
dict, so a key that is in that printed line is in W&B. Reads a run log (plain stdout or a
queue_runner.py log).
    python check_eval_metrics.py logs/<name>.log [--key exact_accuracy]
Exit code 1 if the key never appears. For an offline W&B run, `wandb sync <run dir>` uploads it later.
"""
import argparse
import re
import sys

NUM = r"(?:np\.float\d+\()?(-?[0-9.]+(?:e[-+]?\d+)?|nan)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--key", default="exact_accuracy")
    args = ap.parse_args()

    found, keys_seen = [], set()
    for ln in open(args.log, errors="replace"):
        m = re.search(r"EVAL_METRICS step=(\d+) (.*)$", ln)
        if not m:
            continue
        step, body = int(m.group(1)), m.group(2)
        keys_seen.update(re.findall(r"'([^']+)':", body))
        # nested per-set metrics, e.g. {'all': {'exact_accuracy': 0.5, ...}, ...}
        for set_name, val in re.findall(r"'([^']+)':\s*\{[^{}]*?'" + re.escape(args.key) + r"':\s*" + NUM, body):
            found.append((step, f"{set_name}/{args.key}", float(val)))
        # flat evaluator metrics, e.g. 'NQueens/majority_exact': 0.5
        nested = any(st == step for st, _, _ in found)
        for name, val in re.findall(r"'([^']*" + re.escape(args.key) + r"[^']*)':\s*" + NUM, body):
            if name == args.key and nested:
                continue  # already listed above as <set>/<key>
            found.append((step, name, float(val)))

    if not keys_seen:
        print("no EVAL_METRICS lines found: no evaluation finished in this log yet")
        sys.exit(1)
    print(f"{len(keys_seen)} metric names in the evaluation dict:")
    print("  " + ", ".join(sorted(keys_seen)))
    if not found:
        print(f"\nFAIL: '{args.key}' never appears")
        sys.exit(1)
    print(f"\n{'step':>8}  {'metric':<40} value")
    for step, name, val in found:
        print(f"{step:>8}  {name:<40} {val:.4f}")
    print(f"\nOK: '{args.key}' is logged ({len(found)} values)")


if __name__ == "__main__":
    main()
