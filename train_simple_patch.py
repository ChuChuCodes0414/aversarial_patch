"""Train a CIFAR-10 patch under visual-simplicity constraints (TV / palette)."""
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
from train_patch import evaluate as evaluate_untargeted, locations, place_patch
from train_targeted_patch import CLASSES
from train_targeted_patch import evaluate as evaluate_targeted


class QuantizeLevels(torch.autograd.Function):
    """Round to L fixed levels in [0,1] on forward; straight-through grads."""
    @staticmethod
    def forward(ctx, x, levels):
        return (x * (levels - 1)).round().clamp(0, levels - 1) / (levels - 1)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def total_variation(patch):
    diff_h = (patch[:, :, 1:, :] - patch[:, :, :-1, :]).abs().mean()
    diff_w = (patch[:, :, :, 1:] - patch[:, :, :, :-1]).abs().mean()
    return diff_h + diff_w


def unique_colors(patch):
    return len(set(tuple(v) for v in patch.detach().cpu().reshape(3, -1).t().tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=None,
                        help="Target class 0-9; omit for untargeted")
    parser.add_argument("--size", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tv-weight", type=float, default=0.0)
    parser.add_argument("--levels", type=int, default=0,
                        help="Fixed palette levels per channel (0 = off)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.target is not None and not 0 <= args.target <= 9:
        parser.error("Target must be 0-9")
    if not 1 <= args.size <= 32 or args.epochs < 1 or args.batch_size < 1 \
            or args.lr <= 0 or args.workers < 0 or args.tv_weight < 0 \
            or args.levels < 0 or args.levels == 1:
        parser.error("Invalid training or simplicity settings")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    goal = f"toward {CLASSES[args.target]}" if args.target is not None else "untargeted"
    print(f"Device: {device}; training {args.size}x{args.size} patch {goal} "
          f"(tv={args.tv_weight:g}, levels={args.levels})", flush=True)
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                           pretrained=True, trust_repo=True).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    def normalize(images):
        return (images - mean) / std

    def effective(patch):
        # NOTE: no clamp in the unconstrained path -- even a no-op clamp node
        # zeroes grads at exact 0/1 pixels and diverges from train_patch.py.
        if args.levels:
            return QuantizeLevels.apply(patch.clamp(0, 1), args.levels)
        return patch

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
    position_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    history = []
    for epoch in range(args.epochs):
        loss_total = 0.0
        count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            position = locations(images.size(0), args.size, device, position_rng)
            optimizer.zero_grad(set_to_none=True)
            attacked = effective(patch)
            logits = model(normalize(place_patch(images, attacked, position)))
            penalty = args.tv_weight * total_variation(attacked)
            if args.target is None:
                loss = -F.cross_entropy(logits, labels) + penalty
            else:
                loss = F.cross_entropy(logits, torch.full_like(labels, args.target)) + penalty
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            count += labels.size(0)
            loss_total += loss.item() * labels.size(0)
        probe, probe_control = effective(patch).detach(), effective(control)
        if args.target is None:
            val = evaluate_untargeted(model, val_loader, probe, probe_control,
                                      normalize, device, args.seed + 2)
            tag = f"validation ASR={val['untargeted_asr']:.2%}"
        else:
            val = evaluate_targeted(model, val_loader, probe, probe_control,
                                    normalize, device, args.seed + 2, args.target)
            tag = f"validation targeted ASR={val['targeted_asr']:.2%}"
        history.append(dict(epoch=epoch + 1, training_loss=loss_total / count, validation=val))
        print(f"Epoch {epoch+1}/{args.epochs}: train loss={loss_total/count:.3f}; {tag}", flush=True)

    final = effective(patch).detach()
    final_control = effective(control)
    if args.target is None:
        result = evaluate_untargeted(model, test_loader, final, final_control,
                                     normalize, device, args.seed + 3)
    else:
        result = evaluate_targeted(model, test_loader, final, final_control,
                                   normalize, device, args.seed + 3, args.target)
    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    output = dict(settings=settings, model="cifar10_resnet20", device=str(device),
                  placement="random integer locations, fixed size, no rotation or scaling",
                  final_tv=total_variation(final).item(),
                  final_colors=unique_colors(final),
                  history=history, test=result)
    torch.save(dict(patch=final.cpu(), control=final_control.cpu(), settings=settings),
               args.output / "patch.pt")
    save_image(final.cpu(), args.output / "patch.png")
    save_image(final_control.cpu(), args.output / "random_control.png")
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    key = "targeted_asr" if args.target is not None else "untargeted_asr"
    print(f"Test {key}: {result[key]:.2%}; TV={output['final_tv']:.3f}; colors={output['final_colors']}")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
