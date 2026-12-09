#!/usr/bin/env python3
"""Time a training command (seconds per optimizer step, eval+save time, peak GPU memory) from its own log.

  run   : python tools/dec8_timing.py run --name gram_nq --log logs/t_gram_nq.log --gpu 0 --epochs-per-iter 1 \
              [--env DISABLE_COMPILE=1] -- "python pretrain.py arch=gram ..."
          Writes every output line with an epoch-seconds prefix (same format as the queue runner) plus
          '### META', '### PEAK_MEM_MiB' and '### EXIT' lines, and prints the parsed summary.
  parse : python tools/dec8_timing.py parse --log logs/t_gram_nq.log [--skip 1] [--json out.json]

s/step of iteration i = (time of 'SWITCH TO EMA' - time of the iteration's first BATCH_HASH line) / (steps done in iteration i).
The first iterations carry start-up and torch.compile cost, so the median skips the first --skip iterations.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

STAMP = re.compile(r"^(\d+\.\d+)\t(.*)$")


def parse(log, skip=1):
    start, ema, done, meta, peak, rc = {}, {}, {}, {}, None, None
    cur = 0
    with open(log, errors="replace") as f:
        for line in f:
            m = STAMP.match(line.rstrip("\n"))
            if not m:
                continue
            t, txt = float(m.group(1)), m.group(2)
            if txt.startswith("### META "):
                meta = json.loads(txt[len("### META "):])
            elif txt.startswith("### PEAK_MEM_MiB"):
                peak = int(txt.split()[-1])
            elif txt.startswith("### EXIT"):
                rc = int(txt.split()[-1])
            g = re.search(r"BATCH_HASH iter=(\d+)", txt)
            if g:
                cur = int(g.group(1))
                start[cur] = t
            if "SWITCH TO EMA" in txt and cur and cur not in ema:
                ema[cur] = t
            g = re.search(r"ITER_DONE iter=(\d+) step=(\d+)", txt)
            if g:
                done[int(g.group(1))] = (int(g.group(2)), t)
    rows, prev_step = [], 0
    for i in sorted(done):
        step, t_done = done[i]
        if i in start and i in ema:
            n = step - prev_step
            rows.append(dict(iter=i, steps=n, train_s=round(ema[i] - start[i], 2),
                             s_per_step=round((ema[i] - start[i]) / n, 4) if n else None,
                             eval_save_s=round(t_done - ema[i], 2)))
        prev_step = step
    use = [r["s_per_step"] for r in rows[skip:] if r["s_per_step"]] or [r["s_per_step"] for r in rows if r["s_per_step"]]
    epi = meta.get("epochs_per_iter")
    steps_per_iter = statistics.median([r["steps"] for r in rows]) if rows else None
    return dict(name=meta.get("name"), compile=meta.get("compile"), exit=rc, peak_mem_mib=peak, iters=rows,
                median_s_per_step=round(statistics.median(use), 4) if use else None,
                first_iter_s_per_step=rows[0]["s_per_step"] if rows else None,
                median_eval_save_s=round(statistics.median([r["eval_save_s"] for r in rows[skip:]] or [0]), 1) if rows else None,
                steps_per_epoch=round(steps_per_iter / epi, 3) if (epi and steps_per_iter) else None)


def run(a):
    env = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=str(a.gpu))
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    if not any(kv.startswith("DISABLE_COMPILE=") for kv in a.env):
        env.pop("DISABLE_COMPILE", None)  # compile ON unless asked otherwise
    peak, stop = [0], threading.Event()

    def poll():
        while not stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                      "-i", str(a.gpu)], capture_output=True, text=True, timeout=10).stdout.split()
                peak[0] = max(peak[0], int(out[0]))
            except Exception:
                pass
            stop.wait(2.0)

    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    meta = dict(name=a.name, gpu=a.gpu, compile=("DISABLE_COMPILE" not in env), epochs_per_iter=a.epochs_per_iter, cmd=a.cmd)
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    with open(a.log, "w") as log:
        log.write(f"{time.time():.3f}\t### META {json.dumps(meta)}\n")
        p = subprocess.Popen(a.cmd, shell=True, executable="/bin/bash", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        for raw in iter(p.stdout.readline, b""):
            log.write(f"{time.time():.3f}\t{raw.decode(errors='replace').rstrip()}\n")
            log.flush()
        rc = p.wait()
        stop.set()
        th.join(timeout=5)
        log.write(f"{time.time():.3f}\t### PEAK_MEM_MiB {peak[0]}\n{time.time():.3f}\t### EXIT {rc}\n")
    res = parse(a.log, a.skip)
    print(json.dumps({k: v for k, v in res.items() if k != "iters"}))
    sys.exit(rc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--log", required=True)
    r.add_argument("--gpu", type=int, default=0)
    r.add_argument("--epochs-per-iter", type=int, default=1)
    r.add_argument("--skip", type=int, default=1)
    r.add_argument("--env", action="append", default=[])
    r.add_argument("cmd")
    q = sub.add_parser("parse")
    q.add_argument("--log", required=True)
    q.add_argument("--skip", type=int, default=1)
    q.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.mode == "run":
        run(args)
    else:
        res = parse(args.log, args.skip)
        print(json.dumps(res, indent=1))
        if args.json:
            json.dump(res, open(args.json, "w"), indent=1)
