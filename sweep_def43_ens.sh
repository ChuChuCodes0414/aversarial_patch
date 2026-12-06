#!/bin/bash
# Defense seed-43 reruns (clean + patch-aug + evals) then ImageNet ensemble
# 49x49 (ResNet-50 + VGG-16, held-out MobileNetV2) x2 seeds. ~2 hours.
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_def43_ens
rm -f results/sweep_logs_def43_ens/DONE
.venv/bin/python train_defended.py --patch-aug-p 0.0 --seed 43 \
  --output results/defended_clean_seed43 \
  > results/sweep_logs_def43_ens/defended_clean.log 2>&1
echo "exit=$? train defended clean s43 $(date +%H:%M:%S)" | tee -a results/sweep_logs_def43_ens/progress.log
.venv/bin/python train_defended.py --patch-aug-p 0.5 --seed 43 \
  --output results/defended_patchaug_seed43 \
  > results/sweep_logs_def43_ens/defended_patchaug.log 2>&1
echo "exit=$? train defended patchaug s43 $(date +%H:%M:%S)" | tee -a results/sweep_logs_def43_ens/progress.log
.venv/bin/python evaluate_defense.py --weights results/defended_clean_seed43/model.pt \
  --output results/defense_clean_seed43.json \
  > results/sweep_logs_def43_ens/eval_clean.log 2>&1
echo "exit=$? eval clean s43 $(date +%H:%M:%S)" | tee -a results/sweep_logs_def43_ens/progress.log
.venv/bin/python evaluate_defense.py --weights results/defended_patchaug_seed43/model.pt \
  --output results/defense_patchaug_seed43.json \
  > results/sweep_logs_def43_ens/eval_patchaug.log 2>&1
echo "exit=$? eval patchaug s43 $(date +%H:%M:%S)" | tee -a results/sweep_logs_def43_ens/progress.log
for seed in 42 43; do
  .venv/bin/python train_ensemble_in.py --seed "$seed" --size 49 \
    --output "results/ensemble_in_49x49_seed${seed}" \
    > "results/sweep_logs_def43_ens/ensemble_seed${seed}.log" 2>&1
  echo "exit=$? ensemble in49 seed=${seed} $(date +%H:%M:%S)" | tee -a results/sweep_logs_def43_ens/progress.log
done
touch results/sweep_logs_def43_ens/DONE
echo "ALL DONE $(date)" | tee -a results/sweep_logs_def43_ens/progress.log
