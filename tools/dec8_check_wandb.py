#!/usr/bin/env python3
"""Check which metrics an offline W&B run logged. Exit code 0 only if every requirement holds.

  python tools/dec8_check_wandb.py --run wandb/offline-run-XXXX --has train/kl_loss train/prior_sigma
  python tools/dec8_check_wandb.py --run wandb/offline-run-YYYY --lacks train/kl_loss --has train/prior_sigma --positive train/prior_sigma

Train metrics (train/...) exist only in W&B, never in the evaluation dict, so A4's "no KL term" check has to read them here.
--positive additionally requires every logged value of the key to be finite and > 0 (needs the full-history reader).
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dec8_lib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--has", nargs="*", default=[])
ap.add_argument("--lacks", nargs="*", default=[])
ap.add_argument("--positive", nargs="*", default=[])
ap.add_argument("--min-points", type=int, default=1, help="for --has keys: minimum number of logged values (full-history reader only)")
a = ap.parse_args()
info = L.wandb_info(a.run)
print(f"{a.run}: read with '{info['method']}', {len(info['keys'])} names")
bad = 0
for k in a.has:
    ok = L.has_key(info, k)
    n = None
    if ok and info["series"]:
        n = len(next((v for kk, v in info["series"].items() if kk == k or kk.endswith("/" + k)), []))
        ok = n >= a.min_points if info["method"] == "datastore" else ok
    print(f"  {'PASS' if ok else 'FAIL'}  logs {k}" + (f" ({n} values)" if n is not None else ""))
    bad += (not ok)
for k in a.lacks:
    ok = not L.has_key(info, k)
    print(f"  {'PASS' if ok else 'FAIL'}  does NOT log {k}")
    bad += (not ok)
for k in a.positive:
    vals = [v for kk, ser in info["series"].items() if kk == k or kk.endswith("/" + k) for _, v in ser]
    ok = bool(vals) and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in vals)
    print(f"  {'PASS' if ok else 'FAIL'}  {k} is finite and > 0 ({len(vals)} values)")
    bad += (not ok)
sys.exit(1 if bad else 0)
