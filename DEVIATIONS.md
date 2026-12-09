# Deviations from the released GRAM code

Each entry: what changed, why, and the expected effect on results.
Add a new entry in the same commit as any code change.

## Code changes

| Date | File | Change | Why | Expected effect |
|------|------|--------|-----|-----------------|
| 2026-12-06 | pretrain.py (resume.patch) | Resume restores step count, optimizer states, start iteration; data seed = seed + start_iter | Released code restores only weights and EMA; Kaggle sessions last at most 12 h | None on a continuous run. A resumed run is not bit-identical to an uninterrupted one: the reasoning carry restarts empty and the RNG is reseeded. Data order after resume verified equal (BATCH_HASH). Counters, learning rate, optimizer step and EMA restored (resume test, check_resume.py) |
| 2026-12-06 | models/layers.py | Attention output: `.view(...)` changed to `.reshape(...)` | RuntimeError on PyTorch 2.11 (non-contiguous attention output) | None. Same values, copies only when needed |
| 2026-12-06 | models/recursive_reasoning/gram.py (2 places) | `F.one_hot(batch["labels"].clamp(min=0).long(), ...)` | Graph coloring pad label 0 is remapped to -100 by puzzle_dataset.py; one_hot crashed on it | Posterior target sees the raw pad token at padding positions. Loss unchanged (those positions are masked). No effect on tasks without ignored labels. Cause of why the released graph-coloring run avoids the crash is unexplained |
| 2026-12-07 | pretrain.py (bae7e71) | Checkpoint is written to `checkpoint.pt.tmp`, then renamed with `os.replace` | A kill during `torch.save` could leave a corrupt latest checkpoint, and sessions are killed at the time limit | None on results. A resume never reads a half-written file |
| 2026-12-07 | pretrain.py (bae7e71) | Raise if the eval data or a requested evaluator cannot be built | Released code printed "No evaluator found" and continued without evaluators, or crashed at the first evaluation | None when the config is valid. A bad launch now fails at startup |
| 2026-12-07 | pretrain.py (bae7e71) | On resume, RNG is seeded with seed + rank + start_iter | Reseeding with the original seed replays the first noise stream | Latent noise after a resume is a different stream. No effect expected in distribution |
| 2026-12-07 | pretrain.py (bae7e71) | Prints `BATCH_HASH iter=N <sum>` for the first batch of each iteration | To verify the data order after a resume | Logging only. Hashes matched the uninterrupted run for iterations 3 and 4 |

## Setup notes

- Setup tests (dataset build, smoke, resume) passed on a Kaggle T4 before and after the 2026-12-07 pretrain.py changes. Logs: logs/setup_test_logs.tgz, logs/setup_test_logs_v2.tgz, logs/build_datasets.log
- Environment: Python 3.13.16, PyTorch 2.11.0+cu130, numpy 2.1.3, adam-atan2-pytorch 0.4.1 (pure PyTorch, replaces the compiled build), wandb 0.28.1 offline
- Datasets (commands in build_datasets.sh): N-Queens 8x8 with --remove-counts 5 6 7 (README value) gives 7,224 train / 1,240 test examples (4,376 / 772 unique inputs); graph coloring 8: 7,002 / 255; Sudoku generation: 50,000 train / 10,000 test boards. Sudoku-Extreme not built here yet
- Monitoring: the authors' scripts use evaluators="[]" for N-Queens 8, graph coloring 8 and Sudoku-Extreme, and so do I. In-training test metrics come from the loss head (EMA weights, 16 steps, N = 1). exact_accuracy is validity-based; for N-Queens it does not check that the given queens are kept
- The loss head picks the task from the data path (nqueen, graph-coloring, sudoku), so keep those substrings in dataset directory names
- Measured on a T4 at batch 96 in short tests: N-Queens about 1.3 s/step, graph coloring about 0.8 s/step (proposal assumed 2.0). Hour estimates are to be revised after the Stage 0 pilot

## Dec 6-9 completion notebook
- Sudoku-Extreme 1k x 1000-aug is built through `tools/dec8_seeded_run.py` (seed 42); the upstream builder itself is unchanged.
- All dataset builds run with `PYTHONHASHSEED=0`, because the N-Queens builder iterates a Python set of bytes and the row order depends on the hash seed.
- A4 check reads W&B train metrics (`train/kl_loss`), not the eval dict. `train/prior_sigma` is logged sparsely in both core and A4
  (non-zero at 1 of 20 logged points in the 2-epoch smoke run), so the check requires "finite and positive at least once".
