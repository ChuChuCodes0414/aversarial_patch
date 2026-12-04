# ECE 661 CIFAR-10 adversarial patch project

The clean baselines, untargeted size sweep, untargeted transfer evaluation, and
7x7 ensemble experiment are complete. The class-specific random controls are
also complete. The trained targeted sweep and targeted transfer remain open.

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

## Remaining work

1. **Targeted size and class sweep.** The assignment calls for results on
   all ten CIFAR-10 target labels at each of the four sizes. With ResNet-20
   as the source model, this is 40 size/class combinations per seed, or 80
   if both existing seeds are used. There are no trained targeted results
   in this folder.
2. **Targeted transfer.** The remaining comparisons are on VGG-11 and
   MobileNetV2. Report each destination model's target hits and eligible image
   count. An eligible test image was classified correctly by that model on
   the clean input and has a true label different from the target. Compare
   with the existing class-specific random control at matched placements.
3. **Poster and report.** Plot untargeted and targeted success versus size,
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
