#!/bin/bash
# A2: majority vote vs value-head selection vs a random pick, on the same samples, Sudoku-Extreme.
# usage: jobs/run_a2.sh CKPT_STEP_DIR [DATA_PATH]   (checkpoint of the GRAM run trained with arch.use_value_head=true)
CKPT=$1
DATA=${2:-data/sudoku-extreme-1k-aug-1000-test1k}
TAG=$(basename "$(dirname "$CKPT")")
mkdir -p a2_logs
for K in 5 10 20; do
  python eval_pass_at_k.py --checkpoint_path "$CKPT" --num_samples $K --data_paths "['$DATA']" \
    --max_h_cycles 16 --seed 0 --use_online_value_head --effective_batch_size 1000 \
    2>&1 | tee "a2_logs/${TAG}_K${K}.log"
done
python tools/summarize_eval.py a2_logs/${TAG}_K*.log
