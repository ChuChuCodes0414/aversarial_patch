#!/bin/bash
# Re-run ImageNet untargeted sweep at lr=0.01 (pilot: lr=0.03 stalls 49px at
# ~7% ASR; lr=0.01 reaches ~55%), plus one targeted-21px LR diagnostic.
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_in
rm -f results/sweep_logs_in/RERUN_DONE
.venv/bin/python train_targeted_patch_in.py --size 21 --seed 42 --target 9 \
  --lr 0.01 --output results/in_diag_t21_lr001 \
  > results/sweep_logs_in/rerun_diag_t21.log 2>&1
echo "exit=$? diag targeted-21 lr0.01 $(date +%H:%M:%S)" \
  | tee -a results/sweep_logs_in/progress.log
rm -rf results/in_untargeted_21x21_seed42 results/in_untargeted_21x21_seed43 \
  results/in_untargeted_35x35_seed42 results/in_untargeted_35x35_seed43 \
  results/in_untargeted_49x49_seed42 results/in_untargeted_49x49_seed43 \
  results/in_untargeted_112x112_seed42 results/in_untargeted_112x112_seed43
rm -f results/transfer_in_vgg16.json results/transfer_in_mobilenet_v2.json
for size in 21 35 49 112; do
  for seed in 42 43; do
    log="results/sweep_logs_in/rerun_untargeted_${size}x${size}_seed${seed}.log"
    .venv/bin/python train_patch_in.py --size "$size" --seed "$seed" --lr 0.01 \
      > "$log" 2>&1
    echo "exit=$? rerun untargeted size=${size} seed=${seed} $(date +%H:%M:%S)" \
      | tee -a results/sweep_logs_in/progress.log
  done
done
.venv/bin/python evaluate_transfer_in.py --arch vgg16 \
  --output results/transfer_in_vgg16.json > results/sweep_logs_in/rerun_transfer_vgg.log 2>&1
echo "exit=$? rerun transfer untargeted vgg16 $(date +%H:%M:%S)" | tee -a results/sweep_logs_in/progress.log
.venv/bin/python evaluate_transfer_in.py --arch mobilenet_v2 \
  --output results/transfer_in_mobilenet_v2.json > results/sweep_logs_in/rerun_transfer_mobilenet.log 2>&1
echo "exit=$? rerun transfer untargeted mobilenet $(date +%H:%M:%S)" | tee -a results/sweep_logs_in/progress.log
touch results/sweep_logs_in/RERUN_DONE
echo "RERUN DONE $(date)" | tee -a results/sweep_logs_in/progress.log
