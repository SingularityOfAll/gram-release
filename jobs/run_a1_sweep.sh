#!/bin/bash
# A1: test-time noise scale sweep with the same evaluation seed for every scale.
# usage: jobs/run_a1_sweep.sh CKPT_STEP_DIR DATA_PATH [extra eval_pass_at_k.py args]
#   e.g. jobs/run_a1_sweep.sh checkpoints/gram_nq/step_33800 data/nqueens-8 --effective_batch_size 960
CKPT=$1; DATA=$2; shift 2
TAG=$(basename "$(dirname "$CKPT")")
mkdir -p a1_logs
for a in 0 0.5 1 1.5 2; do
  python eval_pass_at_k.py --checkpoint_path "$CKPT" --num_samples 20 --data_paths "['$DATA']" \
    --max_h_cycles 16 --seed 0 --noise_scale $a "$@" 2>&1 | tee "a1_logs/${TAG}_alpha_${a}.log"
done
python tools/summarize_eval.py a1_logs/${TAG}_alpha_*.log
