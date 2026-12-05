#!/bin/bash
# Sparsity finetune follow-up: 20-epoch masked finetunes of pruned hub
# ResNet-20s, then the 88-patch defense eval on each. ~1 hour on an RTX 5080.
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_sparse_ft
rm -f results/sweep_logs_sparse_ft/DONE
for s in 0.5 0.8 0.9 0.95; do
  .venv/bin/python finetune_pruned.py --weights "results/pruned_s${s}/model.pt" \
    --output "results/pruned_ft_s${s}" \
    > "results/sweep_logs_sparse_ft/finetune_s${s}.log" 2>&1
  echo "exit=$? finetune ${s} $(date +%H:%M:%S)" | tee -a results/sweep_logs_sparse_ft/progress.log
  .venv/bin/python evaluate_defense.py --weights "results/pruned_ft_s${s}/model.pt" \
    --output "results/defense_sparse_ft_s${s}.json" \
    > "results/sweep_logs_sparse_ft/eval_s${s}.log" 2>&1
  echo "exit=$? eval ${s} $(date +%H:%M:%S)" | tee -a results/sweep_logs_sparse_ft/progress.log
done
touch results/sweep_logs_sparse_ft/DONE
echo "ALL DONE $(date)" | tee -a results/sweep_logs_sparse_ft/progress.log
