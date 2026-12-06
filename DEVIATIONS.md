# Deviations from the released GRAM code

Each entry: what changed, why, and the expected effect on results.
Add a new entry in the same commit as any code change.

## Code changes

| Date | File | Change | Why | Expected effect |
|------|------|--------|-----|-----------------|
| 2026-12-06 | pretrain.py (resume.patch) | Resume restores step count, optimizer states, start iteration; data seed = seed + start_iter | Released code restores only weights and EMA; Kaggle sessions last at most 12 h | None on a continuous run. Verified by the resume test (check_resume.py) |
| 2026-12-06 | models/layers.py | Attention output: `.view(...)` changed to `.reshape(...)` | RuntimeError on PyTorch 2.11 (non-contiguous attention output) | None. Same values, copies only when needed |
| 2026-12-06 | models/recursive_reasoning/gram.py (2 places) | `F.one_hot(batch["labels"].clamp(min=0).long(), ...)` | Graph coloring pad label 0 is remapped to -100 by puzzle_dataset.py; one_hot crashed on it | Posterior target sees the raw pad token at padding positions. Loss unchanged (those positions are masked). No effect on tasks without ignored labels. Cause of why the released graph-coloring run avoids the crash is unexplained |

## Setup notes

- Setup tests (dataset build, smoke, resume) passed on a Kaggle T4. Logs: logs/setup_test_logs.tgz, logs/build_datasets.log
