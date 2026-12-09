#!/usr/bin/env python3
"""Run eval_pass_at_k.py unchanged and capture every sampled batch (predictions, correctness, q_halt, value head).

  python tools/dec8_capture_eval.py --out cap.npz [--noise-scale 1.0] -- <the usual eval_pass_at_k.py arguments>

Run it from the repo root. sample_parallel is wrapped, so the evaluation itself is the repository's own code.
--noise-scale sets the A1 noise_scale attribute on every module that has one, right before sampling
(equivalent to the patch's "set after the model is loaded"); it fails loudly if no module has the attribute.
"""
import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise-scale", type=float, default=None)
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    sys.path.insert(0, os.getcwd())

    import __main__ as _main
    import pretrain as _pt
    for _n in ("PretrainConfig", "ArchConfig", "LossConfig", "EvaluatorConfig"):
        if hasattr(_pt, _n):
            setattr(_main, _n, getattr(_pt, _n))

    import evaluators.sampling_strategies as ss

    orig = ss.sample_parallel
    store, state = [], {"modules_with_scale": None}

    def wrapped(model, batch, num_samples, *args, **kw):
        if a.noise_scale is not None:
            n = 0
            for m in model.modules():
                if hasattr(m, "noise_scale"):
                    m.noise_scale = a.noise_scale
                    n += 1
            state["modules_with_scale"] = n
            if n == 0:
                raise RuntimeError("no module has a noise_scale attribute: is patch A1 applied in this tree?")
        samples = orig(model, batch, num_samples, *args, **kw)
        rec = {
            "preds": np.stack([s["preds"].cpu().numpy().astype(np.int16) for s in samples]),
            "exact": np.stack([s["exact_correct"].cpu().numpy().astype(bool) for s in samples]),
            "token": np.stack([s["token_accuracy"].cpu().numpy().astype(np.float32) for s in samples]),
            "qhalt": np.stack([s["q_halt_logits"].float().cpu().numpy() for s in samples]),
            "valid": np.stack([s["valid"].cpu().numpy().astype(bool) for s in samples]),
            "inputs": batch["inputs"].cpu().numpy().astype(np.int16),
            "labels": batch["labels"].cpu().numpy().astype(np.int16),
        }
        if all(s.get("value_pred") is not None for s in samples):
            rec["value"] = np.stack([s["value_pred"].float().cpu().numpy() for s in samples])
        store.append(rec)
        return samples

    ss.sample_parallel = wrapped
    import eval_pass_at_k  # imported after the wrap, so it binds the wrapped function

    sys.argv = ["eval_pass_at_k.py"] + rest
    eval_pass_at_k.main()

    if not store:
        raise RuntimeError("no batches were sampled")
    out = {k: np.concatenate([r[k] for r in store], axis=(0 if k in ("inputs", "labels") else 1))
           for k in store[0]}
    out["modules_with_scale"] = np.array(-1 if state["modules_with_scale"] is None else state["modules_with_scale"])
    np.savez_compressed(a.out, **out)
    print(f"CAPTURED {a.out}: K={out['preds'].shape[0]} puzzles={out['preds'].shape[1]} "
          f"value_head={'value' in out} noise_scale_modules={int(out['modules_with_scale'])}")


if __name__ == "__main__":
    main()
