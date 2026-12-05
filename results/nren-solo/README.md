# Nathanael's solo fallback runs (Dec 5, RTX 3080)

Independent runs built **without access to the main pipeline** (no repo access
that night), from the proposal's `A(p,x,l,t)` formulation + HW4 ResNet-20
loaders. Self-contained scripts, same ASR definitions as the main repo
(untargeted = P(patched wrong | clean correct); targeted = P(pred == target |
clean correct and true != target)) on fixed test subsets.

These are **fallback / cross-check numbers only**. The repo's main sweeps
(`untargeted_sweep.csv`, `targeted_sweep.csv`, `in_*`, transfer JSONs) are the
paper trail for the poster. Kept here so both tracks are in one place.

## Files

- `cifar10_solo_results.csv` — HW4 ResNet-20 (local `pretrained_model.pt`,
  clean 0.921 on fixed 1000-subset), 4 untargeted sizes, corner + center eval.
- `cifar100_results.csv` — ResNet-20 trained from scratch (clean 0.597),
  4 untargeted + 4 targeted (sizes 5/16 x targets 0/50).
- `imagenette_results.csv` — torchvision ResNet-18 head-finetune to 10
  classes (clean 0.978 on 500 val), 4 untargeted sizes (8/16/32/64px).
- `addons_quant.csv` — Nbits=4 no-finetune probe: clean 0.897, ASR same/higher
  (quant is not a defense here).
- `addons_visualsimple.csv` — posterized (2-level) patches keep ASR
  (16x16: 0.91 -> 0.91).
- `patch_solo.py`, `queue_overnight.py` — scripts that produced the above.

## Headline numbers

CIFAR-10 solo (corner / center): 3x3 .03/.24, 5x5 .10/.55, 7x7 .26/.72,
16x16 .91/.91 — location sensitivity is the methods point.
CIFAR-100: monotone size trend; targeted 5x5 ~0 but 16x16 ~1.0 (threshold).
Imagenette-160: u8 .07, u16 .37, u32 .78, u64 1.00.

Patch `.pt` files omitted (reproducible from scripts + seeds); main-repo
`results/` patches are the canonical artifacts.
