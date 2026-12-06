#!/bin/bash
# Dec 6-9 tests on a GPU machine (a Kaggle T4 is enough). Run from the root of the gram-release clone
# with resume.patch applied and the datasets built (build_datasets.sh). Needs check_resume.py next to it.
#
#   bash smoke_and_resume_test.sh [tiny|smoke|resume|all]      (default: all)
#   TASKS="nqueens" bash smoke_and_resume_test.sh smoke         (tasks: nqueens graphcol sudokugen)
#
# tiny   : slice each dataset to 960 train rows (10 steps per epoch; 1,024 rows = 8 steps for Sudoku generation)
#          and 192 test rows, into $TINY.
# smoke  : one tiny epoch of each official GRAM script on one GPU at batch 96 (128 for Sudoku generation),
#          including the evaluation pass and the checkpoint save.
# resume : N-Queens, 4 epochs with eval_interval=1. Reference run; a run killed (kill -9) after its 2nd
#          checkpoint; a run restarted from that checkpoint with resume=True; then check_resume.py.
set -uo pipefail
MODE=${1:-all}
TASKS=${TASKS:-"nqueens graphcol sudokugen"}
DATA=${DATA:-data}; TINY=${TINY:-data_tiny}; OUT=${OUT:-test_runs}
export DISABLE_COMPILE=${DISABLE_COMPILE:-1}   # keep it the same for saving and loading: state_dict key names depend on it
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"
FAILS=0
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; FAILS=$((FAILS + 1)); }

task_cfg() {  # sets DIR BS KL EVAL EXTRA for a task name
  case "$1" in
    nqueens)   DIR=nqueens-8;             BS=96;  KL=0.07; EVAL='[]'; EXTRA=() ;;
    graphcol)  DIR=graph-coloring-8;      BS=96;  KL=0.5;  EVAL='[]'; EXTRA=() ;;
    sudokugen) DIR=sudoku-generation-50k; BS=128; KL=0.05; EVAL='[{name: "sudoku@Sudoku"}]'; EXTRA=(arch.use_mlp_sampler=True arch.use_mlp_lm_head=True) ;;
    *) echo "unknown task $1"; exit 2 ;;
  esac
}

build_tiny() {
  local names="" t
  for t in $TASKS; do task_cfg "$t"; names="$names $DIR"; done
  python - "$DATA" "$TINY" $names <<'PY'
import json, os, sys
import numpy as np
src, dst, names = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = {"nqueens-8": 960, "graph-coloring-8": 960, "sudoku-generation-50k": 1024}
for name in names:
    for split, n in (("train", rows[name]), ("test", 192)):
        s, d = os.path.join(src, name, split), os.path.join(dst, name, split)
        os.makedirs(d, exist_ok=True)
        meta = json.load(open(os.path.join(s, "dataset.json")))
        for k in ("inputs", "labels"):
            np.save(os.path.join(d, f"all__{k}.npy"), np.load(os.path.join(s, f"all__{k}.npy"), mmap_mode="r")[:n])
        np.save(os.path.join(d, "all__puzzle_identifiers.npy"), np.zeros(n, np.int32))
        np.save(os.path.join(d, "all__puzzle_indices.npy"), np.arange(n + 1, dtype=np.int32))
        np.save(os.path.join(d, "all__group_indices.npy"), np.arange(n + 1, dtype=np.int32))
        meta.update(total_groups=n, total_puzzles=n, mean_puzzle_examples=1)
        json.dump(meta, open(os.path.join(d, "dataset.json"), "w"))
    json.dump(["<blank>"], open(os.path.join(dst, name, "identifiers.json"), "w"))
    print("tiny dataset:", os.path.join(dst, name))
PY
}

run_gram() {  # run_gram <task> <checkpoint_dir> <epochs> [more hydra overrides...]   (eval_interval is 1 epoch)
  local task=$1 ckpt=$2 epochs=$3; shift 3
  task_cfg "$task"
  python pretrain.py arch=gram seed=42 global_batch_size=$BS data_paths="[$TINY/$DIR]" evaluators="$EVAL" \
    epochs=$epochs eval_interval=1 \
    lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0 \
    arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 arch.kl_balance_alpha=0.8 arch.kl_coef=$KL \
    ema=True checkpoint_every_eval=True wandb_offline=True \
    +project_name=test +run_name="$task" +checkpoint_path="$ckpt" ${EXTRA[@]+"${EXTRA[@]}"} "$@"
}

smoke() {
  for t in $TASKS; do
    echo "--- smoke: $t"
    run_gram "$t" "$OUT/smoke_$t" 1 > "$OUT/smoke_$t.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && pass "$t: pretrain.py exited 0" || fail "$t: exit code $rc (see $OUT/smoke_$t.log)"
    grep -q "ITER_DONE iter=1 " "$OUT/smoke_$t.log" && pass "$t: training, evaluation and checkpoint step completed" || fail "$t: no ITER_DONE line"
    ls "$OUT/smoke_$t"/step_*/checkpoint.pt > /dev/null 2>&1 && pass "$t: checkpoint written" || fail "$t: no checkpoint"
  done
}

resume_test() {
  TASKS=nqueens build_tiny
  rm -rf "$OUT/ref" "$OUT/int" "$OUT"/{ref,int,res}.log
  echo "--- resume test (N-Queens, 4 epochs, eval_interval=1)"
  echo "[1/3] reference run (uninterrupted)"
  run_gram nqueens "$OUT/ref" 4 > "$OUT/ref.log" 2>&1 || { fail "reference run failed (see $OUT/ref.log)"; return; }

  echo "[2/3] run to be killed after its 2nd checkpoint"
  run_gram nqueens "$OUT/int" 4 > "$OUT/int.log" 2>&1 &
  PID=$!
  for _ in $(seq 1 600); do grep -q "ITER_DONE iter=2 " "$OUT/int.log" && break; kill -0 $PID 2>/dev/null || break; sleep 2; done
  if ! grep -q "ITER_DONE iter=2 " "$OUT/int.log"; then fail "interrupted run never reached its 2nd checkpoint (see $OUT/int.log)"; pkill -9 -f "checkpoint_path=$OUT/int"; return; fi
  sleep 1
  pkill -9 -f "checkpoint_path=$OUT/int"   # kills pretrain.py and its dataloader worker (same command line)
  wait $PID 2>/dev/null
  STEP=$(grep -o "ITER_DONE iter=[0-9]* step=[0-9]*" "$OUT/int.log" | tail -1 | sed 's/.*step=//')
  CKPT="$OUT/int/step_$STEP/checkpoint.pt"
  [ -f "$CKPT" ] && pass "killed after checkpoint $CKPT" || { fail "expected checkpoint $CKPT is missing"; return; }

  echo "[3/3] restart from that checkpoint with resume=True"
  run_gram nqueens "$OUT/int" 4 +load_checkpoint="$CKPT" +resume=True > "$OUT/res.log" 2>&1 || { fail "resumed run failed (see $OUT/res.log)"; return; }
  python check_resume.py --ref "$OUT/ref.log" --interrupted "$OUT/int.log" --resumed "$OUT/res.log" && pass "resume checks" || fail "resume checks"
}

case "$MODE" in
  tiny)   build_tiny ;;
  smoke)  build_tiny; smoke ;;
  resume) resume_test ;;
  all)    build_tiny; smoke; resume_test ;;
  *) echo "usage: $0 [tiny|smoke|resume|all]"; exit 2 ;;
esac
echo; [ $FAILS -eq 0 ] && echo "ALL TESTS PASSED" || echo "$FAILS TEST(S) FAILED"
exit $((FAILS > 0))
