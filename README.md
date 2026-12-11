# PATCH: Patch Attacks, Transfer, Controls, and Hardening

ECE 661 final project. We measured how patch size affects image classifiers, how well a learned patch transfers to other architectures, and which defenses preserve clean accuracy. The clearest results were that targeted patches could reach nearly 100% success on the source model while transferring at under 0.05% on Imagenette, and that random-patch augmentation reduced transferred attacks on CIFAR-10 across both training seeds.

## Results by paper figure

The links open the saved measurements directly. Attack success rate (ASR) is measured on images the evaluated model originally classified correctly. Targeted ASR also excludes images whose true label is the target. Each learned patch and its random-noise control are tested at the same positions.

| Figure | Main result | Saved measurements |
| --- | --- | --- |
| **1. CIFAR-10 size sweep** | On ResNet-20, increasing patch width from 3 to 16 pixels raised untargeted ASR from 10.08% to 89.75% and targeted ASR from 1.72% to 99.97%. The 16×16 random control reached 36.24% untargeted ASR. | [Untargeted sweep](results/untargeted_sweep.csv) · [Targeted sweep](results/targeted_sweep.csv) |
| **2. Cross-model transfer** | At 16×16 on CIFAR-10, targeted ASR transferred at 37.71% to VGG-11 and 27.67% to MobileNetV2. At 112×112 on Imagenette, 99.96% targeted source ASR transferred at just 0.047% to VGG-16 and 0.041% to MobileNetV2. | CIFAR-10 targeted: [VGG](results/transfer_targeted_vgg11_bn.json), [MobileNet](results/transfer_targeted_mobilenetv2_x0_5.json) · [untargeted VGG](results/transfer_vgg11_bn.json), [MobileNet](results/transfer_mobilenetv2_x0_5.json). Imagenette targeted: [VGG](results/transfer_targeted_in_vgg16.json), [MobileNet](results/transfer_targeted_in_mobilenet_v2.json) · [untargeted VGG](results/transfer_in_vgg16.json), [MobileNet](results/transfer_in_mobilenet_v2.json). |
| **3. Random-patch augmentation** | Compared with plain retraining, augmentation lowered untargeted ASR from 30.04% to 4.95% and targeted ASR from 19.58% to 0.55%. Clean accuracy rose from 91.82% to 92.27%. Bars average two classifier-training seeds, each evaluated on the same 88 saved patches. | Seed 42: [plain](results/defense_clean.json), [augmented](results/defense_patchaug.json). Seed 43: [plain](results/defense_clean_seed43.json), [augmented](results/defense_patchaug_seed43.json). |
| **4. Compression trade-offs** | The dense model had 92.59% clean accuracy and 34.74% targeted ASR. Two-bit weight quantization lowered targeted ASR to 13.95% at 83.69% clean accuracy. At 95% sparsity, pruning plus fine-tuning gave 13.34% targeted ASR at 84.20% clean accuracy. | [Dense](results/defense_sparse_s0.json) · [4-bit](results/defense_quant_Nb4.json) · [2-bit](results/defense_quant_Nb2.json) · Fine-tuned pruning at [50%](results/defense_sparse_ft_s0.5.json), [80%](results/defense_sparse_ft_s0.8.json), [90%](results/defense_sparse_ft_s0.9.json), [95%](results/defense_sparse_ft_s0.95.json) |
| **5. Transforms and post-training edits** | On six matched 7×7 patches, varying rotation and scale during training raised ASR at 45° from 7.81% to 11.82%, but lowered identity ASR from 52.36% to 37.78% and also lowered ASR at 1.25× scale. On 12 CIFAR-10 patches, four levels per RGB channel preserved most of the original ASR (71.28% to 70.23%). Blur reduced it to 12.70%. | [Fixed training](results/transform_vanilla.json) · [Varied training](results/transform_robust.json) · [CIFAR-10 edits](results/visual_simple_cifar.json) · [Imagenette edits](results/visual_simple_in.json) |

## Other results in the paper

- **Ensemble training.** On CIFAR-10, jointly training a 7×7 patch on ResNet-20 and VGG-11 raised VGG-11 ASR from 33.28% to 61.29% and lowered ResNet-20 ASR from 63.23% to 26.77%. Held-out MobileNetV2 improved for one seed and declined for the other. On Imagenette, the 49×49 ensemble reached 100% on VGG-16 and about 6% on ResNet-50. [CIFAR-10 per-seed comparison](results/ensemble_7x7_comparison.csv) · [Imagenette seed 42](results/ensemble_in_49x49_seed42/metrics.json) · [seed 43](results/ensemble_in_49x49_seed43/metrics.json)
- **Constraints during training.** Across 48 CIFAR-10 runs, all four constraints retained roughly 95–96% source ASR at 16×16. For dog and horse targets across both sizes, VGG-11 transfer averaged 8.46% unconstrained, 22.98% and 18.89% at total-variation weights 1 and 3, and 1.62% and 3.41% with two and four color levels per channel. [Training grid](sweep_simple.sh) · [Unconstrained transfer](results/transfer_targeted_vgg11_bn.json) · [Constrained transfer](results/transfer_targeted_simple_vgg.json)
- **Face demo.** The bundled two-class ResNet-18 flips its prediction on both digital examples. The demo includes the classifier checkpoint and both clean/patched image pairs. [Classifier](demo/classify.py) · [Example images](demo/sample_images)

## Evaluation protocol and code

- **CIFAR-10.** Each seed splits the training set into 45,000 images for patch fitting and 5,000 for monitoring. Final evaluation uses the official 10,000-image test set. The source model is ResNet-20. Transfer models are VGG-11-BN and MobileNetV2-0.5×. [Untargeted implementation](train_patch.py) · [Targeted implementation](train_targeted_patch.py) · [Per-class random-control check](results/random_control_by_class.json)
- **Imagenette.** The models evaluate 224×224 crops using all 1,000 ImageNet outputs. ResNet-50 is the source, with VGG-16 and MobileNetV2 as transfer models. Patch fitting uses 9,469 training images. The first 1,000 validation images serve as the epoch monitor, and all 3,925 are used for final evaluation. The final untargeted sweep used learning rate 0.01 and the targeted sweep used 0.03. Supply your Imagenette-320 directory with `--data-dir`. [Dataset and models](in1k.py) · [Final untargeted sweep](results/in_untargeted_sweep.csv) · [Targeted sweep](results/in_targeted_sweep.csv)
- **Averaging.** Each main size sweep uses four sizes and two patch seeds (42 and 43), with one untargeted and ten target-specific patches per size and seed. A targeted point averages 20 run-level ASRs. Defense results report the eight untargeted and 80 targeted patches separately. [Defense evaluator](evaluate_defense.py)
- **Run records.** The CSVs and JSONs above contain the final measurements. Individual patch directories also hold the saved patch, random control, and PNG previews. The rerun scripts record the final Imagenette untargeted and CIFAR-10 defense settings and can overwrite existing outputs. The independent solo runs use a separate protocol. [Patch gallery](results/patch_gallery.png) · [Imagenette rerun](rerun_untargeted_in.sh) · [Defense rerun](sweep_defense_rerun.sh) · [Second defense seed and Imagenette ensemble](sweep_def43_ens.sh) · [Supplemental runs](results/nren-solo/README.md)

## Run the bundled demo

From the repository root in a Python environment with the [requirements](requirements.txt) installed:

```bash
python demo/classify.py demo/sample_images/alice_clean.png
python demo/classify.py demo/sample_images/alice_patch.png
```

The first image is classified as Alice and the patched image as Jensen. To check clean CIFAR-10 accuracy separately, run `python evaluate.py`. It downloads the data and pretrained classifier on first use. [Clean evaluator](evaluate.py)
