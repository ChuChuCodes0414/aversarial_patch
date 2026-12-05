#!/bin/bash
# Sparsity extension: evaluate all 88 CIFAR patches against magnitude-pruned
# hub ResNet-20s (0/50/80/90/95%). ~50 min on an RTX 5080. The 0% run must
# reproduce source ASR exactly (pipeline self-check).
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_sparse
rm -f results/sweep_logs_sparse/DONE
for s in 0 0.5 0.8 0.9 0.95; do
  .venv/bin/python evaluate_defense.py --weights "results/pruned_s${s}/model.pt" \
    --output "results/defense_sparse_s${s}.json" \
    > "results/sweep_logs_sparse/sparse_s${s}.log" 2>&1
  echo "exit=$? sparsity ${s} $(date +%H:%M:%S)" | tee -a results/sweep_logs_sparse/progress.log
done
touch results/sweep_logs_sparse/DONE
echo "ALL DONE $(date)" | tee -a results/sweep_logs_sparse/progress.log
