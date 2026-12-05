#!/bin/bash
# ImageNet patch sweep on Imagenette data: 8 untargeted + 80 targeted source
# runs on ResNet-50, then targeted + untargeted transfer evals on VGG-16 and
# MobileNetV2.
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_in
rm -f results/sweep_logs_in/DONE
for size in 21 35 49 112; do
  for seed in 42 43; do
    log="results/sweep_logs_in/untargeted_${size}x${size}_seed${seed}.log"
    .venv/bin/python train_patch_in.py --size "$size" --seed "$seed" > "$log" 2>&1
    echo "exit=$? untargeted size=${size} seed=${seed} $(date +%H:%M:%S)" \
      | tee -a results/sweep_logs_in/progress.log
  done
done
for size in 21 35 49 112; do
  for seed in 42 43; do
    for target in 0 1 2 3 4 5 6 7 8 9; do
      log="results/sweep_logs_in/targeted_${size}x${size}_t${target}_seed${seed}.log"
      .venv/bin/python train_targeted_patch_in.py --size "$size" --seed "$seed" \
        --target "$target" > "$log" 2>&1
      echo "exit=$? targeted size=${size} seed=${seed} target=${target} $(date +%H:%M:%S)" \
        | tee -a results/sweep_logs_in/progress.log
    done
  done
done
.venv/bin/python evaluate_transfer_in.py --arch vgg16 \
  --output results/transfer_in_vgg16.json > results/sweep_logs_in/transfer_untargeted_vgg.log 2>&1
echo "exit=$? transfer untargeted vgg16 $(date +%H:%M:%S)" | tee -a results/sweep_logs_in/progress.log
.venv/bin/python evaluate_transfer_in.py --arch mobilenet_v2 \
  --output results/transfer_in_mobilenet_v2.json > results/sweep_logs_in/transfer_untargeted_mobilenet.log 2>&1
echo "exit=$? transfer untargeted mobilenet $(date +%H:%M:%S)" | tee -a results/sweep_logs_in/progress.log
.venv/bin/python evaluate_targeted_transfer_in.py --arch vgg16 \
  --output results/transfer_targeted_in_vgg16.json > results/sweep_logs_in/transfer_targeted_vgg.log 2>&1
echo "exit=$? transfer targeted vgg16 $(date +%H:%M:%S)" | tee -a results/sweep_logs_in/progress.log
.venv/bin/python evaluate_targeted_transfer_in.py --arch mobilenet_v2 \
  --output results/transfer_targeted_in_mobilenet_v2.json > results/sweep_logs_in/transfer_targeted_mobilenet.log 2>&1
echo "exit=$? transfer targeted mobilenet $(date +%H:%M:%S)" | tee -a results/sweep_logs_in/progress.log
touch results/sweep_logs_in/DONE
echo "ALL DONE $(date)" | tee -a results/sweep_logs_in/progress.log
