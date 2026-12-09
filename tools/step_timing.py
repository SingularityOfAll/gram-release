#!/usr/bin/env python3
"""Seconds per training step, read from a queue_runner.py log.

pretrain.py prints TRAIN at the start of each train/eval iteration, EVALUATE when training for that
iteration ends, and "ITER_DONE iter=N step=S ..." after the checkpoint is saved. So:
    train seconds = time(EVALUATE) - time(TRAIN),   steps = S - S of the previous ITER_DONE
    python step_timing.py logs/<name>.log [--total-steps 33900]
Iteration 1 includes warmup (dataloader start, torch.compile if enabled), so the summary skips it.
"""
import argparse
import re
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--total-steps", type=int, default=None,
                    help="progress-bar total at launch; prints the projected training hours")
    args = ap.parse_args()

    t_train = t_eval = None
    prev_step, rows = None, []
    for ln in open(args.log, errors="replace"):
        ts, _, text = ln.partition("\t")
        try:
            ts = float(ts)
        except ValueError:
            continue
        if re.search(r"\bTRAIN\b", text):
            t_train = ts
        elif re.search(r"\bEVALUATE\b", text):
            t_eval = ts
        m = re.search(r"ITER_DONE iter=(\d+) step=(\d+)", text)
        if m:
            it, step = int(m.group(1)), int(m.group(2))
            base = 0 if it == 1 else prev_step  # after a resume the first iteration has no known start step
            if t_train is not None and t_eval is not None and base is not None and step > base:
                rows.append((it, step - base, t_eval - t_train, ts - t_eval))
            prev_step, t_train, t_eval = step, None, None

    if not rows:
        print("no complete iterations found (need TRAIN, EVALUATE and ITER_DONE lines)")
        return
    print(f"{'iter':>5} {'steps':>7} {'train_s':>9} {'s/step':>8} {'eval+save_s':>12}")
    for it, n, tr, ev in rows:
        print(f"{it:>5} {n:>7} {tr:>9.1f} {tr / n:>8.3f} {ev:>12.1f}")

    use = [r for r in rows if r[0] != 1] or rows
    sps = statistics.median(r[2] / r[1] for r in use)
    ev = statistics.median(r[3] for r in use)
    print(f"\nmedian s/step (iteration 1 skipped): {sps:.3f}   median eval+save per interval: {ev:.1f} s")
    if args.total_steps:
        print(f"projected training time for {args.total_steps} steps: {sps * args.total_steps / 3600:.2f} h "
              f"(add eval+save time once per eval interval)")


if __name__ == "__main__":
    main()
