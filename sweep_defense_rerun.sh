#!/bin/bash
# Defense retrain chain under the fixed val-split + eval-mode protocol:
# from-scratch clean/patchaug, quant 4/2-bit finetunes, sparsity finetunes,
# then all 8 defense evals. ~3 hours on an RTX 5080.
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_defrerun
rm -f results/sweep_logs_defrerun/DONE
# Stale artifacts from the test-selected protocol. Prune-only checkpoints and
# evals are unaffected and stay.
rm -rf results/defended_clean results/defended_patchaug \
  results/quant_Nb4_seed42 results/quant_Nb2_seed42 \
  results/pruned_ft_s0.5 results/pruned_ft_s0.8 results/pruned_ft_s0.9 results/pruned_ft_s0.95 \
  results/defense_clean.json results/defense_patchaug.json \
  results/defense_quant_Nb4.json results/defense_quant_Nb2.json \
  results/defense_sparse_ft_s0.5.json results/defense_sparse_ft_s0.8.json \
  results/defense_sparse_ft_s0.9.json results/defense_sparse_ft_s0.95.json \
  results/defense_validation_rerun
.venv/bin/python train_defended.py --patch-aug-p 0.0 --output results/defended_clean \
  > results/sweep_logs_defrerun/defended_clean.log 2>&1
echo "exit=$? train defended clean $(date +%H:%M:%S)" | tee -a results/sweep_logs_defrerun/progress.log
.venv/bin/python train_defended.py --patch-aug-p 0.5 --output results/defended_patchaug \
  > results/sweep_logs_defrerun/defended_patchaug.log 2>&1
echo "exit=$? train defended patchaug $(date +%H:%M:%S)" | tee -a results/sweep_logs_defrerun/progress.log
for nb in 4 2; do
  .venv/bin/python train_defended.py --quant-nbits "$nb" --output "results/quant_Nb${nb}_seed42" \
    > "results/sweep_logs_defrerun/quant_Nb${nb}.log" 2>&1
  echo "exit=$? train quant Nb${nb} $(date +%H:%M:%S)" | tee -a results/sweep_logs_defrerun/progress.log
done
for s in 0.5 0.8 0.9 0.95; do
  .venv/bin/python finetune_pruned.py --weights "results/pruned_s${s}/model.pt" \
    --output "results/pruned_ft_s${s}" \
    > "results/sweep_logs_defrerun/finetune_s${s}.log" 2>&1
  echo "exit=$? finetune ${s} $(date +%H:%M:%S)" | tee -a results/sweep_logs_defrerun/progress.log
done
.venv/bin/python evaluate_defense.py --weights results/defended_clean/model.pt \
  --output results/defense_clean.json > results/sweep_logs_defrerun/eval_clean.log 2>&1
echo "exit=$? eval clean $(date +%H:%M:%S)" | tee -a results/sweep_logs_defrerun/progress.log
.venv/bin/python evaluate_defense.py --weights results/defended_patchaug/model.pt \
  --output results/defense_patchaug.json > results/sweep_logs_defrerun/eval_patchaug.log 2>&1
echo "exit=$? eval patchaug $(date +%H:%M:%S)" | tee -a results/sweep_logs_defrerun/progress.log
for nb in 4 2; do
  .venv/bin/python evaluate_defense.py --weights "results/quant_Nb${nb}_seed42/model.pt" \
    --output "results/defense_quant_Nb${nb}.json" \
    > "results/sweep_logs_defrerun/eval_quant_Nb${nb}.log" 2>&1
  echo "exit=$? eval quant Nb${nb} $(date +%H:%M:%S)" | tee -a results/sweep_logs_defrerun/progress.log
done
for s in 0.5 0.8 0.9 0.95; do
  .venv/bin/python evaluate_defense.py --weights "results/pruned_ft_s${s}/model.pt" \
    --output "results/defense_sparse_ft_s${s}.json" \
    > "results/sweep_logs_defrerun/eval_ft_s${s}.log" 2>&1
  echo "exit=$? eval sparsity-ft ${s} $(date +%H:%M:%S)" | tee -a results/sweep_logs_defrerun/progress.log
done
touch results/sweep_logs_defrerun/DONE
echo "ALL DONE $(date)" | tee -a results/sweep_logs_defrerun/progress.log
