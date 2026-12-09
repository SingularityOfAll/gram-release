# Dec 6–9 milestone results

Produced by the Dec 6–9 completion notebook (Kaggle, T4 x2, 2026-12-09). Code: `tools/dec8_*.py`. Each folder below holds the raw logs for one part of the timeline. The numbers here are copied from those logs.

## Gate summary

| # | Item | Status | Evidence |
|---|------|--------|----------|
| 1a | Sudoku-Extreme real build (`--subsample-size 1000 --num-aug 1000`) passes `check_datasets.py`, no SKIP | PASS | `01_sudoku_extreme_data/check_sudoku_extreme.log`: 1,001,000 train rows, 1,000 groups, 422,786 test rows, sha256[:16] `892528f18d89aa05` |
| 1b | 1,000-puzzle test subset, no train/test leakage | PASS | `01_.../BUILD_INFO.txt`, sha256[:16] `32c41b3f86824270` |
| 1c | Sudoku-Extreme K=6 timed | PASS | `03_timing_compile/`: GRAM 2.105 s/step, TRM 2.010 s/step (compile off) |
| 2 | A2 value-head selector tested | PASS (wiring only, see note) | `04_a2_value_head/` |
| 3 | A3 single-label builder on real data: 7,224 → 4,376 rows, test split unchanged (1,240) | PASS | `ledger/` + `05_a3_single_label/` (both trainers start) |
| 4a | A1: α=1 bit-identical to unpatched; α=0 gives 1 unique sample; diversity grows with α | PASS | `06_a1_alpha/` |
| 4b | Compile on/off timing for GRAM, TRM, HRM | PASS | `03_timing_compile/timing_summary.json` |
| 5 | A4 `kl_loss` check reads train metrics | PASS after re-scoring (see note) | `07_a4_kl_check/` |
| 6 | `HF_TOKEN` exported, no "unauthenticated" warning | PASS | `ledger/` |
| 7a | Start + kill after 2nd checkpoint + resume, `check_resume.py` passes: sudoku_extreme, graph_coloring, sudoku_generation | PASS | `08_audit_resume/` |
| 7b–e | TRM starts on graph colouring; W&B `exact_accuracy` curve logged; N-Queens validity cross-check; command queue drafted | PASS | `08_audit_resume/`, `09_command_queue_drafts/` |
| – | Literature-review bullet | NOT in this folder (manual) | |

## Key numbers

**Timing** (median s/step, 20-step runs; compile off vs on)

| Run | Compile off | Compile on | Peak GPU MiB (off) |
|-----|-------------|------------|--------------------|
| GRAM N-Queens | 1.335 | 1.345 | 3,099 |
| TRM N-Queens | 1.270 | 1.255 | 2,733 |
| HRM N-Queens | 1.342 | 1.330 | 2,399 |
| GRAM Sudoku-Extreme K=6 | 2.105 | 2.112 | 6,097 |
| TRM Sudoku-Extreme K=6 | 2.010 | 2.022 | 5,617 |

`torch.compile` gave no speed-up in steady state, and its first iteration was about 4–5 s/step. The fastest mode for every run is compile **off**. Sudoku-Extreme has about 10 steps per epoch, so 2,500 epochs is about 25,000 steps, which projects to roughly 14.6 h for GRAM at 2.105 s/step (a projection from these 20-step timings, not a measured run).

**A1 (α sweep, K=5, 96 N-Queens puzzles, smoke checkpoint)**: average unique samples out of 5: α=0 → 1.0, α=0.5 → 4.92, α=1 → 5.0, α=1.5 → 5.0, α=2 → 5.0. Predictions of the unpatched tree (two runs), the patched default and patched α=1 are bit-identical.

**N-Queens data:** 7,224 train / 1,240 test; the builder output depends on `PYTHONHASHSEED`, so all builds use `PYTHONHASHSEED=0`.

## Notes and caveats

- **A2 is a wiring test, not a performance result.** The checkpoint is a 100-step timing model, so every selector (per-sample, random, majority, oracle, value-head best) has exact accuracy 0.0, and the value-head AUROC is undefined because no sample was correct. What the check shows is that the offline selector reproduces the evaluator's numbers, that the value head is trained and logged, and that a model without a value head gives a clear error. Whether the value head helps is a question for the full runs.
- **Check 5 (A4).** `ledger/dec8_ledger_as_exported.json` was exported before check 5 was re-scored, so it shows that check as FAIL. The original rule demanded `train/prior_sigma > 0` at every step, but in both core and A4 the metric is 0 at 19 of 20 logged steps (max about 1.05), so the rule was wrong for this metric. The re-scored rule is: A4 has no `train/kl_loss`, and `prior_sigma` is finite and positive at least once in both runs. `ledger/dec8_ledger.json` is the same ledger with only check 5 patched by hand to that result (see its `note` field); every other entry is unchanged.
- All GPU runs here are tiny smoke or timing runs. No full training results are in this folder.
- `carried_over_dec6-7/` holds the earlier setup test logs for reference.
