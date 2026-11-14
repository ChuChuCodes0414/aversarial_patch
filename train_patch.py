"""Train and evaluate a universal untargeted CIFAR-10 patch."""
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


def place_patch(images, patch, positions):
    """Insert one patch per image; gradients flow through patch pixels."""
    batch, _, height, width = images.shape
    size = patch.shape[-1]
    rows = torch.arange(height, device=images.device).view(1, height, 1)
    cols = torch.arange(width, device=images.device).view(1, 1, width)
    y = rows - positions[:, 0, None, None]
    x = cols - positions[:, 1, None, None]
    mask = ((y >= 0) & (y < size) & (x >= 0) & (x < size)).unsqueeze(1)
    # Expand indices to the whole canvas, then mask out pixels outside the patch.
    yi = y.expand(batch, height, width).clamp(0, size - 1)
    xi = x.expand(batch, height, width).clamp(0, size - 1)
    pixels = patch[0, :, yi, xi].permute(1, 0, 2, 3)
    return torch.where(mask, pixels, images)


def locations(batch, size, device, generator):
    return torch.randint(0, 33 - size, (batch, 2), device=device, generator=generator)


def evaluate(model, loader, patch, control, normalize, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    stats = dict(total=0, clean_correct=0, patched_correct=0,
                 attack_successes=0, control_successes=0)
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            position = locations(images.size(0), patch.shape[-1], device, generator)
            clean = model(normalize(images)).argmax(1)
            attacked = model(normalize(place_patch(images, patch, position))).argmax(1)
            baseline = model(normalize(place_patch(images, control, position))).argmax(1)
            eligible = clean.eq(labels)
            stats["total"] += labels.numel()
            stats["clean_correct"] += eligible.sum().item()
            stats["patched_correct"] += attacked.eq(labels).sum().item()
            stats["attack_successes"] += (eligible & attacked.ne(labels)).sum().item()
            stats["control_successes"] += (eligible & baseline.ne(labels)).sum().item()
    n = stats["clean_correct"]
    stats["clean_accuracy"] = stats["clean_correct"] / stats["total"]
    stats["patched_accuracy"] = stats["patched_correct"] / stats["total"]
    stats["untargeted_asr"] = stats["attack_successes"] / n
    stats["random_patch_asr"] = stats["control_successes"] / n
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("results/untargeted_7x7_seed42"))
    args = parser.parse_args()
    if not 1 <= args.size <= 32 or args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("Invalid size, epochs, batch size, learning rate, or worker count")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; training {args.size}x{args.size} patch", flush=True)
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
    position_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    history = []
    for epoch in range(args.epochs):
        loss_total = 0.0
        count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            position = locations(images.size(0), args.size, device, position_rng)
            optimizer.zero_grad(set_to_none=True)
            loss = -F.cross_entropy(model(normalize(place_patch(images, patch, position))), labels)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            count += labels.size(0)
            loss_total += -loss.item() * labels.size(0)
        val = evaluate(model, val_loader, patch, control, normalize, device, args.seed + 2)
        history.append(dict(epoch=epoch + 1, training_cross_entropy=loss_total / count, validation=val))
        print(f"Epoch {epoch+1}/{args.epochs}: train CE={loss_total/count:.3f}; "
              f"validation ASR={val['untargeted_asr']:.2%}; random control={val['random_patch_asr']:.2%}",
              flush=True)

    result = evaluate(model, test_loader, patch, control, normalize, device, args.seed + 3)
    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    output = dict(settings=settings, model="cifar10_resnet20", device=str(device),
                  placement="random integer locations, fixed size, no rotation or scaling",
                  history=history, test=result)
    torch.save(dict(patch=patch.detach().cpu(), control=control.cpu(), settings=settings),
               args.output / "patch.pt")
    save_image(patch.detach().cpu(), args.output / "patch.png")
    save_image(control.cpu(), args.output / "random_control.png")
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"Test clean accuracy: {result['clean_accuracy']:.2%}; patched accuracy: {result['patched_accuracy']:.2%}")
    print(f"Test ASR: {result['untargeted_asr']:.2%} ({result['attack_successes']}/{result['clean_correct']}); "
          f"random patch ASR: {result['random_patch_asr']:.2%} ({result['control_successes']}/{result['clean_correct']})")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
