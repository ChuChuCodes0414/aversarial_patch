#!/bin/bash
# Visual-simplicity extension: constrained-training grid (TV + palette),
# post-hoc simplicity evals (CIFAR + ImageNet), and VGG transfer of
# constrained patches. ~1 hour on an RTX 5080.
set -u
cd "$(dirname "$0")"
mkdir -p results/sweep_logs_simple
rm -f results/sweep_logs_simple/DONE
for size in 7 16; do
  for seed in 42 43; do
    for objective in u t5 t7; do
      case "$objective" in
        u) target_args=() ;;
        t5) target_args=(--target 5) ;;
        t7) target_args=(--target 7) ;;
      esac
      for variant in tv1 tv3 l2 l4; do
        case "$variant" in
          tv1) constraint=(--tv-weight 1.0);;
          tv3) constraint=(--tv-weight 3.0);;
          l2) constraint=(--levels 2);;
          l4) constraint=(--levels 4);;
        esac
        out="results/simple_${objective}_${size}x${size}_${variant}_seed${seed}"
        log="results/sweep_logs_simple/${objective}_${size}x${size}_${variant}_seed${seed}.log"
        .venv/bin/python train_simple_patch.py --size "$size" --seed "$seed" \
          "${target_args[@]}" "${constraint[@]}" --output "$out" > "$log" 2>&1
        echo "exit=$? simple ${objective} ${size}x${size} ${variant} seed=${seed} $(date +%H:%M:%S)" \
          | tee -a results/sweep_logs_simple/progress.log
      done
    done
  done
done
.venv/bin/python evaluate_visual_simple.py --domain cifar \
  --output results/visual_simple_cifar.json \
  > results/sweep_logs_simple/posthoc_cifar.log 2>&1
echo "exit=$? posthoc cifar $(date +%H:%M:%S)" | tee -a results/sweep_logs_simple/progress.log
.venv/bin/python evaluate_visual_simple.py --domain imagenet \
  --output results/visual_simple_in.json \
  > results/sweep_logs_simple/posthoc_in.log 2>&1
echo "exit=$? posthoc imagenet $(date +%H:%M:%S)" | tee -a results/sweep_logs_simple/progress.log
.venv/bin/python evaluate_transfer.py --model cifar10_vgg11_bn \
  --run-dirs results/simple_u_*_*_seed* \
  --output results/transfer_simple_vgg.json \
  > results/sweep_logs_simple/transfer_u.log 2>&1
echo "exit=$? transfer simple untargeted $(date +%H:%M:%S)" | tee -a results/sweep_logs_simple/progress.log
.venv/bin/python evaluate_targeted_transfer.py --model cifar10_vgg11_bn \
  --run-dirs results/simple_t*_*_*_seed* \
  --output results/transfer_targeted_simple_vgg.json \
  > results/sweep_logs_simple/transfer_t.log 2>&1
echo "exit=$? transfer simple targeted $(date +%H:%M:%S)" | tee -a results/sweep_logs_simple/progress.log
touch results/sweep_logs_simple/DONE
echo "ALL DONE $(date)" | tee -a results/sweep_logs_simple/progress.log
