#!/bin/bash
# Overnight extension chain: transform robustness eval on vanilla patches,
# robust (EoT-lite) retraining + eval, defense training (clean + patch-aug),
# and defense evals. ~2-3 hours on an RTX 5080.
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_overnight
rm -f results/sweep_logs_overnight/DONE

.venv/bin/python evaluate_transform_robust.py \
  --output results/transform_vanilla.json \
  > results/sweep_logs_overnight/transform_vanilla.log 2>&1
echo "exit=$? transform vanilla $(date +%H:%M:%S)" | tee -a results/sweep_logs_overnight/progress.log

for seed in 42 43; do
  .venv/bin/python train_robust_patch.py --size 7 --seed "$seed" \
    --output "results/robust_untargeted_7x7_seed${seed}" \
    > "results/sweep_logs_overnight/robust_untargeted_seed${seed}.log" 2>&1
  echo "exit=$? robust untargeted seed=${seed} $(date +%H:%M:%S)" \
    | tee -a results/sweep_logs_overnight/progress.log
  for target in 0 5; do
    .venv/bin/python train_robust_patch.py --size 7 --seed "$seed" --target "$target" \
      --output "results/robust_targeted_7x7_t${target}_seed${seed}" \
      > "results/sweep_logs_overnight/robust_t${target}_seed${seed}.log" 2>&1
    echo "exit=$? robust targeted t=${target} seed=${seed} $(date +%H:%M:%S)" \
      | tee -a results/sweep_logs_overnight/progress.log
  done
done

.venv/bin/python evaluate_transform_robust.py \
  --runs results/robust_untargeted_7x7_seed42 results/robust_untargeted_7x7_seed43 \
    results/robust_targeted_7x7_t0_seed42 results/robust_targeted_7x7_t0_seed43 \
    results/robust_targeted_7x7_t5_seed42 results/robust_targeted_7x7_t5_seed43 \
  --output results/transform_robust.json \
  > results/sweep_logs_overnight/transform_robust.log 2>&1
echo "exit=$? transform robust $(date +%H:%M:%S)" | tee -a results/sweep_logs_overnight/progress.log

.venv/bin/python train_defended.py --patch-aug-p 0.0 --output results/defended_clean \
  > results/sweep_logs_overnight/defended_clean.log 2>&1
echo "exit=$? defense clean $(date +%H:%M:%S)" | tee -a results/sweep_logs_overnight/progress.log

.venv/bin/python train_defended.py --patch-aug-p 0.5 --output results/defended_patchaug \
  > results/sweep_logs_overnight/defended_patchaug.log 2>&1
echo "exit=$? defense patchaug $(date +%H:%M:%S)" | tee -a results/sweep_logs_overnight/progress.log

.venv/bin/python evaluate_defense.py --weights results/defended_clean/model.pt \
  --output results/defense_clean.json \
  > results/sweep_logs_overnight/defense_eval_clean.log 2>&1
echo "exit=$? defense eval clean $(date +%H:%M:%S)" | tee -a results/sweep_logs_overnight/progress.log

.venv/bin/python evaluate_defense.py --weights results/defended_patchaug/model.pt \
  --output results/defense_patchaug.json \
  > results/sweep_logs_overnight/defense_eval_patchaug.log 2>&1
echo "exit=$? defense eval patchaug $(date +%H:%M:%S)" | tee -a results/sweep_logs_overnight/progress.log

touch results/sweep_logs_overnight/DONE
echo "ALL DONE $(date)" | tee -a results/sweep_logs_overnight/progress.log
