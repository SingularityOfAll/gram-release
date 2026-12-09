#!/bin/bash
# Tiny runs that exercise the A1, A4 and TRM random-init patches. Run from the repo root on a GPU (about 10 min on a T4).
# Needs data/nqueens-8 and the patches applied (patches/apply_patches.sh).
set -o pipefail
export DISABLE_COMPILE=1
run() {  # run NAME ARGS...
  name=$1; shift
  python pretrain.py "$@" seed=42 global_batch_size=96 data_paths="[data/nqueens-8]" evaluators="[]" \
    epochs=2 eval_interval=1 lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0 \
    ema=True wandb_offline=True +run_name=smoke_$name +checkpoint_path=smoke_ckpt/$name 2>&1 | tee smoke_$name.log
}
ck() { ls -d smoke_ckpt/$1/step_* | sort -V | tail -1; }
G="arch=gram arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 arch.kl_balance_alpha=0.8"

run a4   $G arch.kl_coef=0 arch.no_posterior=True arch.log_sigma=True
run gram $G arch.kl_coef=0.07
run trm  arch=trm arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4

echo "=== A4: prior_sigma and per-transition sigma logged, no KL term ==="
python tools/check_eval_metrics.py smoke_a4.log --key prior_sigma || echo "FAIL a4 sigma"
A4_WANDB=$(grep -o 'wandb/offline-run-[A-Za-z0-9_-]*' smoke_a4.log | tail -1)
[ -n "$A4_WANDB" ] || echo "WARN: no wandb run dir found in smoke_a4.log"
python tools/dec8_check_wandb.py --run "$A4_WANDB" --lacks train/kl_loss --has train/prior_sigma >/dev/null && echo "OK: no kl_loss in A4 train metrics" || echo "FAIL: kl_loss logged in A4 (or prior_sigma missing)"
echo "=== core GRAM unchanged: still logs kl_loss and prior_sigma ==="
CORE_WANDB=$(grep -o 'wandb/offline-run-[A-Za-z0-9_-]*' smoke_gram.log | tail -1)
[ -n "$CORE_WANDB" ] || echo "WARN: no wandb run dir found in smoke_gram.log"
python tools/dec8_check_wandb.py --run "$CORE_WANDB" --has train/kl_loss train/prior_sigma >/dev/null && echo "OK: kl_loss present in core gram train metrics" || echo "FAIL: kl_loss missing in core gram train metrics"
python tools/check_eval_metrics.py smoke_gram.log --key prior_sigma | tail -1

E=(--num_samples 5 --data_paths "['data/nqueens-8']" --max_h_cycles 16 --effective_batch_size 480 --seed 0)
for a in 0 1; do
  echo "=== A1 eval, noise_scale=$a ==="
  python eval_pass_at_k.py --checkpoint_path "$(ck gram)" "${E[@]}" --noise_scale $a 2>&1 | tee smoke_eval_a1_$a.log | sed -n '/^RESULTS/,$p'
done
echo "With noise_scale 0 every sample is identical, so the metrics at every N must be equal."
echo "=== TRM random init eval ==="
python eval_pass_at_k.py --checkpoint_path "$(ck trm)" "${E[@]}" --trm_random_init 2>&1 | tee smoke_eval_trm_rand.log | grep -E "TRM initial states|Error|Traceback" 

echo "=== save hook + extra_metrics cross-check (N-Queens, 5 samples) ==="
D=$(ck gram)
SAVE_MAJORITY_PREDS=smoke python eval_pass_at_k.py --checkpoint_path "$D" "${E[@]}" 2>&1 | tee smoke_eval_save.log | grep -E "majority_exact |Traceback"
python tools/extra_metrics.py nqueens --inputs "$D/majority_smoke_inputs.npy" --preds "$D/majority_smoke_preds.npy"
echo "The 'valid' percentage above must equal NQueens/majority_exact from the evaluator (x100)."
python tools/summarize_eval.py smoke_eval_save.log
