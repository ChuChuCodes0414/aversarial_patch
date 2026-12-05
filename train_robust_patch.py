"""Train a CIFAR-10 patch under random rotation/scale (EoT-lite)."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.utils import save_image

from evaluate import MEAN, STD
from patch_transform import locations_for, place_masked, transform_patch
from train_targeted_patch import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=None,
                        help="Target class 0-9; omit for untargeted")
    parser.add_argument("--size", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--angle", type=float, default=30,
                        help="Max absolute rotation degrees sampled per batch")
    parser.add_argument("--scale-lo", type=float, default=0.75)
    parser.add_argument("--scale-hi", type=float, default=1.25)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.target is not None and not 0 <= args.target <= 9:
        parser.error("Target must be 0-9")
    if not 1 <= args.size <= 32 or args.epochs < 1 or args.batch_size < 1 \
            or args.lr <= 0 or args.workers < 0 or args.angle < 0 \
            or not 0 < args.scale_lo <= args.scale_hi:
        parser.error("Invalid training or transform settings")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    goal = f"toward {CLASSES[args.target]}" if args.target is not None else "untargeted"
    print(f"Device: {device}; training robust {args.size}x{args.size} patch {goal} "
          f"(rot~U[{-args.angle:g},{args.angle:g}], scale~U[{args.scale_lo:g},{args.scale_hi:g}])",
          flush=True)
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                           pretrained=True, trust_repo=True).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    def normalize(images):
        return (images - mean) / std

    dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=transforms.ToTensor())
    train, validation = random_split(dataset, [45000, 5000], generator=torch.Generator().manual_seed(args.seed))
    test = datasets.CIFAR10(root="data", train=False, download=True, transform=transforms.ToTensor())
    options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(validation, shuffle=False, **options)
    test_loader = DataLoader(test, shuffle=False, **options)

    patch = torch.nn.Parameter(torch.rand(1, 3, args.size, args.size, device=device))
    control = torch.rand_like(patch).detach()
    optimizer = torch.optim.Adam([patch], lr=args.lr)
    sample_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    history = []
    for epoch in range(args.epochs):
        loss_total = 0.0
        count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            draws = torch.rand(2, device=device, generator=sample_rng)
            angle = (2 * draws[0].item() - 1) * args.angle
            scale = args.scale_lo + draws[1].item() * (args.scale_hi - args.scale_lo)
            attacked, mask = transform_patch(patch, angle, scale)
            position = locations_for(images.size(0), attacked.shape[-1], 32, device, sample_rng)
            optimizer.zero_grad(set_to_none=True)
            logits = model(normalize(place_masked(images, attacked, mask, position)))
            if args.target is None:
                loss = -F.cross_entropy(logits, labels)
            else:
                loss = F.cross_entropy(logits, torch.full_like(labels, args.target))
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            count += labels.size(0)
            signed = -loss.item() if args.target is None else loss.item()
            loss_total += signed * labels.size(0)
        history.append(dict(epoch=epoch + 1, training_loss=loss_total / count))
        print(f"Epoch {epoch+1}/{args.epochs}: train loss={loss_total/count:.3f}", flush=True)

    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    torch.save(dict(patch=patch.detach().cpu(), control=control.cpu(), settings=settings),
               args.output / "patch.pt")
    save_image(patch.detach().cpu(), args.output / "patch.png")
    save_image(control.cpu(), args.output / "random_control.png")
    (args.output / "metrics.json").write_text(json.dumps(dict(
        settings=settings, model="cifar10_resnet20", device=str(device),
        placement="random integer locations, EoT rotation/scale per batch",
        history=history), indent=2) + "\n")
    print(f"Saved results to {args.output} (evaluate with evaluate_transform_robust.py)")


if __name__ == "__main__":
    main()
