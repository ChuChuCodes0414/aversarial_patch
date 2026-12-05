#!/bin/bash
# Full targeted sweep: 4 sizes x 10 targets x 2 seeds = 80 runs.
# Each run trains a universal targeted patch on ResNet-20 (~40s on RTX 5080).
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_targeted
rm -f results/sweep_logs_targeted/DONE
for size in 3 5 7 16; do
  for seed in 42 43; do
    for target in 0 1 2 3 4 5 6 7 8 9; do
      log="results/sweep_logs_targeted/${size}x${size}_t${target}_seed${seed}.log"
      .venv/bin/python train_targeted_patch.py --size "$size" --seed "$seed" \
        --target "$target" > "$log" 2>&1
      echo "exit=$? size=${size} seed=${seed} target=${target} $(date +%H:%M:%S)" \
        | tee -a results/sweep_logs_targeted/progress.log
    done
  done
done
touch results/sweep_logs_targeted/DONE
echo "ALL DONE $(date)" | tee -a results/sweep_logs_targeted/progress.log
