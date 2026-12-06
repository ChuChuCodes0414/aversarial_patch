"""Train a CIFAR-10 ResNet-20 from scratch, optionally with patch augmentation.

Quantization-fineturne mode (--quant-nbits N): start from pretrained hub
weights, apply the HW4 STE linear dynamic-range quantizer to conv/linear
weights on every forward (QAT-lite), and finetune briefly. Complements the
from-scratch defenses: tests whether quantization alone dulls patches.
Output format is identical so evaluate_defense.py works on both paths.
"""
import argparse
import json
import sys
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from evaluate import MEAN, STD
from train_patch import locations, place_patch

# FP_layers.py is vendored at the repo root; keep teammate HW4 checkouts as
# fallbacks for environments where it is missing.
for _hw4_path in (Path(__file__).resolve().parent,
                  Path("/home/nren/Repos/Fa26/ECE661/HW4"),
                  Path(__file__).resolve().parent.parent / "Homework_4"):
    sys.path.insert(0, str(_hw4_path))
try:
    from FP_layers import STE
except ImportError:
    STE = None


def quantize_state_dict(sd, nbits):
    """Apply HW4 linear dynamic-range STE quantizer to conv/linear weights."""
    out = {}
    for k, v in sd.items():
        if v.is_floating_point() and v.dim() >= 2 and "weight" in k:
            with torch.no_grad():
                out[k] = STE.apply(v, nbits)
        else:
            out[k] = v
    return out


def quantize_model_inplace(model, nbits):
    """Wrap model forward so weights are STE-quantized on every pass (QAT-lite)."""
    orig_forward = model.forward

    def qforward(x):
        saved = {}
        with torch.no_grad():
            for name, mod in model.named_modules():
                if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
                    saved[name] = mod.weight.data.clone()
                    mod.weight.data = STE.apply(mod.weight.data, nbits)
        try:
            return orig_forward(x)
        finally:
            with torch.no_grad():
                for name, mod in model.named_modules():
                    if name in saved:
                        mod.weight.data = saved[name]
    model.forward = qforward
    return model


VAL_SIZE = 5000
VAL_SEED = 42


def make_train_val_loaders(batch_size, workers, device):
    """Keep model selection inside the CIFAR-10 training split."""
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    augmented = datasets.CIFAR10("data", train=True, download=True, transform=train_transform)
    clean = datasets.CIFAR10("data", train=True, download=False, transform=val_transform)
    order = torch.randperm(len(clean), generator=torch.Generator().manual_seed(VAL_SEED)).tolist()
    train = Subset(augmented, order[VAL_SIZE:])
    validation = Subset(clean, order[:VAL_SIZE])
    options = dict(batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda")
    return DataLoader(train, shuffle=True, **options), DataLoader(validation, shuffle=False, **options)


def classification_accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-aug-p", type=float, default=0.0,
                        help="Probability of pasting a random patch on a training image")
    parser.add_argument("--patch-aug-sizes", type=int, nargs="+", default=[3, 5, 7, 16])
    parser.add_argument("--epochs", type=int, default=None,
                        help="Default 200 (from-scratch) or 20 (with --quant-nbits)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Default 128 (from-scratch) or 256 (with --quant-nbits)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Default 0.1 (from-scratch) or 0.002 (with --quant-nbits)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quant-nbits", type=int, default=0,
                        help="If >0: quant-finetune mode. Load pretrained weights, "
                             "STE-quantize conv/linear weights to this many bits on "
                             "every forward, and finetune (defaults: --epochs 20, "
                             "--lr 0.002 unless overridden). Patch-aug is skipped.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    quant_mode = args.quant_nbits and args.quant_nbits > 0
    # HW4 finetune schedule for quant mode; from-scratch schedule otherwise.
    # Explicit flags always win.
    if args.epochs is None:
        args.epochs = 20 if quant_mode else 200
    if args.batch_size is None:
        args.batch_size = 256 if quant_mode else 128
    if args.lr is None:
        args.lr = 0.002 if quant_mode else 0.1
    if quant_mode:
        if STE is None:
            parser.error("FP_layers.STE not importable; cannot run quant-finetune mode")
        if args.quant_nbits < 1 or args.patch_aug_p != 0.0:
            parser.error("Quant mode needs nbits>=1 and no patch augmentation "
                         "(--patch-aug-p must stay 0)")
    if not 0 <= args.patch_aug_p <= 1 or args.epochs < 1 or args.batch_size < 1 \
            or args.lr <= 0 or args.workers < 0 \
            or any(not 1 <= s <= 32 for s in args.patch_aug_sizes):
        parser.error("Invalid augmentation, training, or loader settings")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if quant_mode:
        print(f"Device: {device}; quant-finetune Nbits={args.quant_nbits} "
              f"epochs={args.epochs}", flush=True)
        model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                               pretrained=True, trust_repo=True).to(device).train()
        quantize_model_inplace(model, args.quant_nbits)
    else:
        print(f"Device: {device}; patch-aug p={args.patch_aug_p} sizes={args.patch_aug_sizes}",
              flush=True)
        model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                               pretrained=False, trust_repo=True).to(device).train()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    train_loader, val_loader = make_train_val_loaders(args.batch_size, args.workers, device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    # From-scratch retraining uses milestones [100,150]; short quant finetunes skip it.
    scheduler = None
    if not quant_mode:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 150], gamma=0.1)
    aug_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    history = []
    best_acc, best_state, best_epoch = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        loss_total = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            if args.patch_aug_p > 0:
                which = torch.rand(images.size(0), device=device, generator=aug_rng) < args.patch_aug_p
                if which.any():
                    size = args.patch_aug_sizes[torch.randint(len(args.patch_aug_sizes), (1,),
                                                              device=device,
                                                              generator=aug_rng).item()]
                    noise = (torch.rand(1, 3, size, size, device=device) - mean) / std
                    position = locations(images.size(0), size, device, aug_rng)
                    pasted = place_patch(images, noise, position)
                    images = torch.where(which.view(-1, 1, 1, 1), pasted, images)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            count += labels.size(0)
            loss_total += loss.item() * labels.size(0)
        if scheduler is not None:
            scheduler.step()
        acc = classification_accuracy(model, val_loader, device)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch + 1
            best_raw = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
            # In quant mode the forward wrapper restores fp32 weights after each
            # pass, so bake the quantizer into the saved checkpoint.
            best_state = quantize_state_dict(best_raw, args.quant_nbits) if quant_mode else best_raw
        history.append(dict(epoch=epoch + 1, train_loss=loss_total / count, validation_accuracy=acc))
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            print(f"Epoch {epoch+1}/{args.epochs}: train loss={loss_total/count:.3f}; "
                  f"val acc={acc:.2%} (best {best_acc:.2%})", flush=True)

    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    settings.update(validation_size=VAL_SIZE, validation_seed=VAL_SEED)
    torch.save(dict(state_dict=best_state, settings=settings), args.output / "model.pt")
    (args.output / "metrics.json").write_text(json.dumps(dict(
        settings=settings, best_validation_accuracy=best_acc, best_epoch=best_epoch, history=history), indent=2) + "\n")
    print(f"Best validation accuracy: {best_acc:.2%}; saved to {args.output}")


if __name__ == "__main__":
    main()
