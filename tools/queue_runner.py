#!/usr/bin/env python3
"""Run shell jobs one after another with timestamped logs. Start one queue per GPU.

jobs file: one job per line as `name | command` (blank lines and #comments are ignored).
    python queue_runner.py jobs.txt --gpu 0 [--logdir logs]

- Every output line is written to logs/<name>.log as "<unix time>\t<line>".
  step_timing.py and check_eval_metrics.py read these logs.
- A job that exits 0 gets logs/<name>.done and is skipped if the queue is started again.
- A failed job is appended to logs/failed.txt and the queue moves on to the next job.
- A session that dies mid-job leaves no .done file. Re-run that job from its last checkpoint
  with a separate job line that uses your resume command (resume=True +load_checkpoint=...).
"""
import argparse
import os
import subprocess
import time


def trim(s, n=300):
    # tqdm writes its whole progress history on one "line" (it uses \r), so keep head and tail only.
    return s if len(s) <= 2 * n + 20 else s[:n] + " [..trimmed..] " + s[-n:]


def run_job(name, cmd, logdir, gpu):
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    t0 = time.time()
    with open(os.path.join(logdir, name + ".log"), "a", buffering=1) as log:
        log.write(f"{t0:.3f}\t### START {name}: {cmd}\n")
        proc = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=env)
        for raw in proc.stdout:  # splits on \n only, so tqdm's \r updates do not create new lines
            line = raw.decode("utf-8", "replace").rstrip("\n").replace("\r", " ")
            log.write(f"{time.time():.3f}\t{trim(line)}\n")
        rc = proc.wait()
        log.write(f"{time.time():.3f}\t### END {name} rc={rc} after {(time.time() - t0) / 3600:.2f} h\n")
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--gpu", default=None, help="value for CUDA_VISIBLE_DEVICES, e.g. 0 or 1")
    ap.add_argument("--logdir", default="logs")
    args = ap.parse_args()

    jobs = []
    with open(args.jobs) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            name, sep, cmd = ln.partition("|")
            assert sep, f"bad line, need 'name | command': {ln}"
            jobs.append((name.strip(), cmd.strip()))
    assert len({n for n, _ in jobs}) == len(jobs), "job names must be unique"

    os.makedirs(args.logdir, exist_ok=True)
    for name, cmd in jobs:
        done = os.path.join(args.logdir, name + ".done")
        if os.path.exists(done):
            print(f"[queue] skip {name} (already done)", flush=True)
            continue
        print(f"[queue] start {name}", flush=True)
        rc = run_job(name, cmd, args.logdir, args.gpu)
        if rc == 0:
            open(done, "w").close()
        else:
            with open(os.path.join(args.logdir, "failed.txt"), "a") as f:
                f.write(f"{name} rc={rc}\n")
        print(f"[queue] {name} finished rc={rc}", flush=True)


if __name__ == "__main__":
    main()
