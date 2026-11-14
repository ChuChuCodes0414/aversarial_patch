# CIFAR-10 clean accuracy baseline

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
