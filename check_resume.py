#!/usr/bin/env python3
"""Verify a stop-and-restart test from three training logs (pure Python, no torch).

  --ref          uninterrupted run
  --interrupted  same run, killed after a checkpoint
  --resumed      run restarted from that checkpoint with resume=True

pretrain.py (patched) prints one line per eval interval, after the checkpoint is saved:
  ITER_DONE iter=<i> step=<s> lr=<lr> opt_steps=<n|na> saved=<0|1>
and one line when it resumes:
  RESUME step=<s> iters_done=<i> total_iters=<T> seed_offset=<i> opt_steps=<n|na>
"""
import argparse, re, sys

ITER = re.compile(r"ITER_DONE iter=(\d+) step=(\d+) lr=(\S+) opt_steps=(\S+) saved=(\d)")
RESUME = re.compile(r"RESUME step=(\d+) iters_done=(\d+) total_iters=(\d+) seed_offset=(\d+) opt_steps=(\S+)")


def parse(path):
    iters, resumes = {}, []
    with open(path, errors="replace") as f:
        for line in f:
            m = ITER.search(line)
            if m:
                i, s, lr, o, sv = m.groups()
                iters[int(i)] = dict(step=int(s), lr=float(lr), opt=None if o == "na" else int(o), saved=int(sv))
            m = RESUME.search(line)
            if m:
                s, i, t, off, o = m.groups()
                resumes.append(dict(step=int(s), iters_done=int(i), total=int(t), offset=int(off), opt=None if o == "na" else int(o)))
    return iters, resumes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--interrupted", required=True)
    ap.add_argument("--resumed", required=True)
    a = ap.parse_args()
    ref, _ = parse(a.ref)
    intr, _ = parse(a.interrupted)
    res, resumes = parse(a.resumed)
    results = []

    def check(ok, msg):
        results.append(ok)
        print(("PASS  " if ok else "FAIL  ") + msg)

    check(bool(ref), "reference log has ITER_DONE lines")
    if not ref:
        sys.exit(1)
    total = max(ref)
    check(sorted(ref) == list(range(1, total + 1)), f"reference ran all {total} iterations")
    saved = [i for i, v in intr.items() if v["saved"]]
    check(bool(saved) and max(saved) < total, f"interrupted run saved checkpoints but did not finish (last saved iter {max(saved) if saved else None} of {total})")
    check(len(resumes) == 1, "resumed log has exactly one RESUME line")
    if not saved or len(resumes) != 1:
        sys.exit(1)
    r, last = resumes[0], max(saved)
    check(r["iters_done"] == last, f"resumed from the last saved iteration ({r['iters_done']} == {last})")
    check(r["total"] == total, f"total_iters agrees ({r['total']} == {total})")
    check(r["offset"] == r["iters_done"], f"data seed offset = iterations already done ({r['offset']})")
    check(r["step"] == intr[last]["step"], f"step counter restored ({r['step']} == step at checkpoint {intr[last]['step']})")
    if r["opt"] is not None and intr[last]["opt"] is not None:
        check(r["opt"] == intr[last]["opt"], f"optimizer state restored (step counter {r['opt']} == {intr[last]['opt']})")
    else:
        print("NOTE  optimizer step counter not found in the optimizer state: optimizer restore not verified by counter")
    check(sorted(res) == list(range(last + 1, total + 1)), f"resumed run did iterations {last + 1}..{total} only")
    for i in sorted(res):
        if i not in ref:
            continue
        check(res[i]["step"] == ref[i]["step"], f"iter {i}: step {res[i]['step']} == reference {ref[i]['step']}")
        lr_ok = abs(res[i]["lr"] - ref[i]["lr"]) <= 1e-9 * max(abs(ref[i]["lr"]), 1e-30)
        check(lr_ok, f"iter {i}: lr {res[i]['lr']:.6e} == reference {ref[i]['lr']:.6e} (warmup: wrong step would change it)")
        if res[i]["opt"] is not None and ref[i]["opt"] is not None:
            check(res[i]["opt"] == ref[i]["opt"], f"iter {i}: optimizer steps {res[i]['opt']} == reference {ref[i]['opt']}")
    print("\nALL PASSED" if all(results) else f"\n{results.count(False)} CHECK(S) FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
