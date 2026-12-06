# ECE 661 CIFAR-10 adversarial patch project

The clean baselines, untargeted size sweep, untargeted transfer evaluation,
7x7 ensemble experiment, class-specific random controls, targeted size/class
sweep, targeted transfer evaluation, and the ImageNet (Imagenette) untargeted
and targeted sweeps with transfer evaluation are complete. The transform
robustness and patch-augmentation defense extensions are also complete.
The visual-simplicity extension (constrained training + post-hoc evals) is
complete as well. The sparsity extension (prune-only hub ResNet-20) is
complete too.

## Completed work

- **Clean accuracy.** ResNet-20 reached 92.59%, VGG-11 reached 92.78%, and
  MobileNetV2 reached 93.12% on the 10,000-image CIFAR-10 test set.
  See [the evaluator](evaluate.py).
- **Untargeted size sweep.** Eight ResNet-20 runs covered 3x3, 5x5, 7x7, and
  16x16 patches with seeds 42 and 43. Mean attack success rates (ASR) were
  10.08%, 25.26%, 63.23%, and 89.75%, respectively. The 16x16 random control
  also caused errors on 36.24% of clean-correct images.
  See [the sweep results](results/untargeted_sweep.csv).
- **Untargeted transfer.** All eight ResNet-20 patches were evaluated on
  [VGG-11](results/transfer_vgg11_bn.json) and
  [MobileNetV2](results/transfer_mobilenetv2_x0_5.json), with the corresponding
  same-size random controls at the same locations.
- **Ensemble extension.** Two 7x7 runs used ResNet-20 and VGG-11 together.
  Compared with the ResNet-only patches, mean VGG-11 ASR rose from 33.28% to
  61.29%. On held-out MobileNetV2, transfer increased in one seed and decreased
  in the other. See [the per-seed comparison](results/ensemble_7x7_comparison.csv).
- **Class-specific random controls.** The
  [control evaluator](evaluate_random_controls.py) recorded how often random
  occlusion changed an initially correct prediction to each of the other
  labels. The [results](results/random_control_by_class.json) contain eligible
  image and hit counts for all three models, four sizes, two seeds, and ten
  target labels. All 24 model/size/seed combinations reproduced the original
  random-control error counts.

Each untargeted and ensemble run directory under `results/` contains
`metrics.json`, `patch.pt`, and PNG previews of the learned patch and its
random control. The existing runs use fixed-size patches and random placement.
Rotation and scaling have yet to be evaluated.

- **Targeted size and class sweep.** All 80 ResNet-20 runs are complete
  (four sizes, ten target labels, seeds 42 and 43). Mean targeted ASR was
  1.72%, 8.91%, 28.38%, and 99.97% at 3x3, 5x5, 7x7, and 16x16.
  At 7x7, per-target means ranged from 4.1% (horse) to 70.7% (dog).
  See [the sweep results](results/targeted_sweep.csv).
- **Targeted transfer.** All 80 patches were evaluated on VGG-11 and
  MobileNetV2 at matched placements. Mean targeted ASR at 7x7 was 12.78%
  on VGG-11 and 4.11% on MobileNetV2 (source: 28.38%); at 16x16 it was
  37.71% and 27.67% (source: 99.97%). Transfer does not follow source
  strength per target: dog had the highest source ASR but transferred
  poorly, while airplane transferred best to VGG-11. The per-run control
  rates reproduce the class-specific random controls exactly.
  See [VGG-11](results/transfer_targeted_vgg11_bn.json) and
  [MobileNetV2](results/transfer_targeted_mobilenetv2_x0_5.json).

- **ImageNet untargeted sweep.** Eight ResNet-50 runs on Imagenette data
  covered 21x21, 35x35, 49x49, and 112x112 patches (proportional to the
  CIFAR sizes) with seeds 42 and 43 at learning rate 0.01. Mean ASR was
  3.51%, 62.77%, 39.04%, and 100.00%. LR 0.03 stalled 49x49 near 7% in
  both seeds, so the sweep was re-run at 0.01.
  See [the sweep results](results/in_untargeted_sweep.csv).
- **ImageNet targeted sweep.** All 80 ResNet-50 runs are complete (four
  sizes, ten Imagenette target classes, seeds 42 and 43). Mean targeted
  ASR was 1.90%, 16.09%, 47.93%, and 99.96%. A 21x21 learning-rate
  diagnostic confirmed 0.03 needs no change.
  See [the sweep results](results/in_targeted_sweep.csv).
- **ImageNet transfer.** All patches were evaluated on VGG-16 and
  MobileNetV2. Untargeted transfer is modest (112x112: 72.97% VGG-16,
  27.85% MobileNetV2; 49x49 is at control level on both). Targeted
  transfer is ~0% on both models at every size despite up to 100%
  source ASR, a sharp contrast with CIFAR-10.
  See [untargeted VGG-16](results/transfer_in_vgg16.json),
  [untargeted MobileNetV2](results/transfer_in_mobilenet_v2.json),
  [targeted VGG-16](results/transfer_targeted_in_vgg16.json), and
  [targeted MobileNetV2](results/transfer_targeted_in_mobilenet_v2.json).

- **Transform robustness.** 24 vanilla CIFAR patches were re-evaluated
  under rotation (0/15/30/45 deg) and scale (0.75x/1x/1.25x). Targeted ASR
  collapses from 68.72% to 6.04% at 45 deg and to 10.39% at 0.75x; the
  identity transform reproduces original metrics exactly.
  See [the results](results/transform_vanilla.json).
- **Robust retraining (EoT-lite).** Six 7x7 patches trained with per-batch
  random rotation/scale trade peak ASR for flatter curves: on matched runs,
  identity ASR drops 52.36% to 37.78%, but robust patches win at every
  off-identity transform (30 deg: 12.56% to 19.95%; 0.75x: 6.39% to 13.48%).
  See [the results](results/transform_robust.json).
- **Patch-augmentation defense.** From-scratch ResNet-20s were trained with
  (92.46% clean) and without (91.74% clean) random-patch augmentation, then
  tested against all 88 CIFAR patches. Augmentation cuts mean untargeted
  ASR 47.08% to 4.97% and targeted ASR 34.74% to 0.54%, far beyond the
  retraining-only control (28.65%/17.57%).
  See [clean](results/defense_clean.json) and
  [patch-augmented](results/defense_patchaug.json) evals. Checkpoints were
  selected on a 5k train-split validation set in eval mode. Seed-43 reruns
  replicate the defense (patch-aug 4.93%/0.57% at 92.07% clean; control
  31.43%/21.59% at 91.90% clean); see [clean s43](results/defense_clean_seed43.json)
  and [patch-aug s43](results/defense_patchaug_seed43.json).
- **Quantization defense.** 4-bit finetuning keeps 91.84% clean and defends
  nothing (untargeted 44.51%, targeted 33.97%); 2-bit finetuning partially
  defends (untargeted 32.91%, targeted 13.95%) at 83.69% clean.
  See [4-bit](results/defense_quant_Nb4.json) and
  [2-bit](results/defense_quant_Nb2.json) evals. Note the 4-bit run's
  train-split validation saturates near 99% (pretrained memorization), so
  its epoch-2 checkpoint pick is arbitrary; test metrics stand regardless.

- **Simplicity-constrained training.** 48 CIFAR runs (7x7/16x16,
  untargeted + dog/horse targets, TV weights 1.0/3.0 and 2/4-level palettes,
  both seeds). At 16x16 all variants keep ~95-96% ASR; at 7x7, TV costs
  little (44.06%/36.35%) while palettes cost more (23.99%/28.79%).
  The unconstrained setting reproduces the baseline patch bit-exactly.
- **Post-hoc simplicity.** Posterize-4 is nearly free on CIFAR (71.28% to
  70.23%) and cheap on ImageNet (74.78% to 66.19%); posterize-2 costs more
  (to 60.65% / 16.46%); blur destroys attacks (to 12.70% / 6.65%).
  Attacks need sharp transitions, not precise colors.
  See [CIFAR](results/visual_simple_cifar.json) and
  [ImageNet](results/visual_simple_in.json). ImageNet identity checks match
  within 0.4pp (GPU batch-size nondeterminism; CIFAR matches exactly).
- **Constrained transfer.** On matched 7x7/16x16 runs, TV constraints raise
  targeted VGG transfer 8.46% to 22.98%/18.89% while palettes destroy it
  (1.62%/3.41%, at control); untargeted transfer is roughly a wash.
  See [untargeted](results/transfer_simple_vgg.json) and
  [targeted](results/transfer_targeted_simple_vgg.json).

- **Sparsity.** Global magnitude pruning of the hub ResNet-20 at 0/50/80/
  90/95% sparsity, tested against all 88 CIFAR patches with no finetuning.
  At 50% sparsity, clean accuracy is 87.16% and attacks fully survive
  (untargeted 48.06%, targeted 33.71% vs 47.08%/34.74% dense). At 80% the
  model degrades (29.84% clean) while untargeted ASR stays substantial
  (38.94%); at 90%+ it collapses to chance (10.00%) and ASR is 0/undefined.
  Pruning without retraining is not a defense.
  See [0%](results/defense_sparse_s0.json), [50%](results/defense_sparse_s0.5.json),
  [80%](results/defense_sparse_s0.8.json), [90%](results/defense_sparse_s0.9.json),
  [95%](results/defense_sparse_s0.95.json). The 0% run reproduces source ASR
  exactly. After 20-epoch masked finetuning, clean accuracy recovers to
  92.29%/91.31%/89.14%/84.20% and ASR returns to near-dense levels
  (untargeted 46.36%/46.74%/42.82%/34.54%, targeted 33.86%/32.86%/25.94%/
  13.34%): sparsity is not a defense.
  See [50%](results/defense_sparse_ft_s0.5.json),
  [80%](results/defense_sparse_ft_s0.8.json),
  [90%](results/defense_sparse_ft_s0.9.json),
  [95%](results/defense_sparse_ft_s0.95.json).

- **ImageNet ensemble.** Two 49x49 patches trained jointly on ResNet-50
  and VGG-16. Joint training collapses onto VGG-16: 100.00% ASR on VGG-16
  in both seeds (vs 9.65% single-model transfer), while ResNet-50 falls to
  ~6% (vs 39.04% single-model) and held-out MobileNetV2 stays at control
  (~4.6% vs 4.91% transfer, controls ~4.2%).
  See [seed 42](results/ensemble_in_49x49_seed42/metrics.json) and
  [seed 43](results/ensemble_in_49x49_seed43/metrics.json).

## Remaining work

1. **Poster and report.** Plot untargeted and targeted success versus size,
   show results by target class and destination model, and assemble a patch
   gallery for visual analysis. Include the random controls, the fixed-size
   placement protocol, the limited number of seeds, and the mixed result of
   the ensemble pilot on held-out MobileNetV2.

## CIFAR-10 clean accuracy baseline

Evaluate pretrained classifiers on the 10,000-image CIFAR-10 test set.

In WSL, from this folder:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
```

The first run downloads CIFAR-10, model code, and pretrained weights.
The default is CIFAR-10 ResNet-20; its repository reports 92.60% top-1 accuracy.
Try `python evaluate.py --model cifar10_vgg11_bn` for another architecture.
The script automatically uses CUDA when available; use `--device cpu` to force CPU.
Use `python evaluate.py --help` for other options.

Preprocessing uses the model author's CIFAR-10 configuration:
mean (0.4914, 0.4822, 0.4465), standard deviation (0.2023, 0.1994, 0.2010).
Source: https://github.com/chenyaofo/image-classification-codebase/blob/master/conf/cifar10.conf
Models: https://github.com/chenyaofo/pytorch-cifar-models

Use CIFAR-10 training images to optimize patches and reserve test images for final evaluation.
The pretrained models themselves were trained on CIFAR-10's training split.

## Untargeted patch baseline

Train a universal 7x7 patch for five epochs and evaluate it with:

```bash
python train_patch.py --output results/my-run
```

The script trains one patch on 45,000 CIFAR-10 training images, checks it on
5,000 other training images, and evaluates it once on the official test set.
The classifier was already trained on the CIFAR-10 training split, so the
validation split is held out from patch optimization, not classifier training.
It freezes the classifier, maximizes cross-entropy, and inserts the patch at
random integer locations without rotation or scaling. A fixed random patch is
evaluated at the same locations as a control.

Untargeted ASR is the fraction of clean-correct images that the patched model
misclassifies. Results include metrics.json, patch.pt, and PNG images of the
trained patch and control. The output directory must not already exist.
See `python train_patch.py --help` to change settings.

## Untargeted ensemble experiment

Train one 7x7 patch against frozen ResNet-20 and VGG-11, then evaluate
those two models and held-out MobileNetV2:

```bash
python train_ensemble.py --seed 42 --output results/ensemble_example_seed42
```

The defaults match the initial single-model runs (five epochs, batch size 128,
learning rate 0.03, seed-specific 45,000/5,000 patch-training/validation split,
fixed patch size, random locations). The loss is the equal-weighted mean of
the two models' cross-entropies. The same patch and random control are tested
at the same locations on each model, including the seed-matched single-model
runs. Models are evaluated on their own clean-correct test images. Equal
training steps involve two model passes per step for the ensemble.

## Targeted patch sweep

Train a universal patch toward one target class with:

```bash
python train_targeted_patch.py --target dog --size 7 --seed 42
```

`--target` accepts a 0-9 index or a class name. The protocol matches the
untargeted runs (five epochs, batch size 128, learning rate 0.03, same
splits and placement), except the loss minimizes cross-entropy toward the
target. Targeted ASR is the fraction of eligible images (clean-correct,
true label not the target) predicted as the target. Controls and placements
are identical to the same-size/seed untargeted runs. The full sweep ran via
`sweep_targeted.sh` (4 sizes x 10 targets x 2 seeds); transfer results came
from `evaluate_targeted_transfer.py` on VGG-11 and MobileNetV2.

## ImageNet patch sweep

The ImageNet experiments reuse the CIFAR protocol on Imagenette data with
torchvision ImageNet-pretrained models (ResNet-50 source, VGG-16 and
MobileNetV2 destinations). Patch sizes 21, 35, 49, and 112 are
proportional to the CIFAR sizes. Training uses mixed precision and
monitors convergence on a fixed 1,000-image val subset; final tests cover
all 3,925 val images. Untargeted runs use learning rate 0.01, targeted
runs use 0.03 (see the re-run note above).

```bash
python train_patch_in.py --size 49 --seed 42
python train_targeted_patch_in.py --target parachute --size 49 --seed 42
```

`--target` accepts a 0-9 Imagenette class number or short name; predictions
stay in the 1,000-class output space. The full sweep ran via `sweep_in.sh`
(8 untargeted + 80 targeted runs, then all four transfer evals); the
untargeted LR re-run used `rerun_untargeted_in.sh`. Data defaults to the
local Imagenette-320 copy (see `DEFAULT_DATA_DIR` in `in1k.py`); the
synset-to-index mapping downloads automatically on first use.
