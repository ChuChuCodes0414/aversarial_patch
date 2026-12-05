"""Train and evaluate a universal targeted CIFAR-10 patch."""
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
from train_patch import locations, place_patch

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def parse_target(value):
    """Accept a class index (0-9) or a case-insensitive class name."""
    try:
        index = int(value)
    except ValueError:
        lowered = value.lower()
        if lowered in CLASSES:
            return CLASSES.index(lowered)
        raise argparse.ArgumentTypeError(
            f"target must be 0-9 or one of {', '.join(CLASSES)}")
    if not 0 <= index <= 9:
        raise argparse.ArgumentTypeError("target index must be 0-9")
    return index


def evaluate(model, loader, patch, control, normalize, device, seed, target):
    generator = torch.Generator(device=device).manual_seed(seed)
    stats = dict(total=0, clean_correct=0, eligible=0, patched_correct=0,
                 target_hits=0, control_hits=0,
                 attack_flips=0, control_flips=0)
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            position = locations(images.size(0), patch.shape[-1], device, generator)
            clean = model(normalize(images)).argmax(1)
            attacked = model(normalize(place_patch(images, patch, position))).argmax(1)
            baseline = model(normalize(place_patch(images, control, position))).argmax(1)
            correct = clean.eq(labels)
            eligible = correct & labels.ne(target)
            stats["total"] += labels.numel()
            stats["clean_correct"] += correct.sum().item()
            stats["eligible"] += eligible.sum().item()
            stats["patched_correct"] += attacked.eq(labels).sum().item()
            stats["target_hits"] += (eligible & attacked.eq(target)).sum().item()
            stats["control_hits"] += (eligible & baseline.eq(target)).sum().item()
            stats["attack_flips"] += (correct & attacked.ne(labels)).sum().item()
            stats["control_flips"] += (correct & baseline.ne(labels)).sum().item()
    n = stats["eligible"]
    stats["clean_accuracy"] = stats["clean_correct"] / stats["total"]
    stats["patched_accuracy"] = stats["patched_correct"] / stats["total"]
    stats["targeted_asr"] = stats["target_hits"] / n
    stats["control_target_rate"] = stats["control_hits"] / n
    stats["untargeted_asr"] = stats["attack_flips"] / stats["clean_correct"]
    stats["random_patch_asr"] = stats["control_flips"] / stats["clean_correct"]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=parse_target, required=True,
                        help="Target class: 0-9 or CIFAR-10 class name")
    parser.add_argument("--size", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not 1 <= args.size <= 32 or args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("Invalid size, epochs, batch size, learning rate, or worker count")
    if args.output is None:
        args.output = Path(f"results/targeted_{args.size}x{args.size}"
                           f"_t{args.target}-{CLASSES[args.target]}_seed{args.seed}")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; training {args.size}x{args.size} patch "
          f"toward {CLASSES[args.target]} ({args.target})", flush=True)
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
            targets = torch.full_like(labels, args.target)
            loss = F.cross_entropy(model(normalize(place_patch(images, patch, position))), targets)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            count += labels.size(0)
            loss_total += loss.item() * labels.size(0)
        val = evaluate(model, val_loader, patch, control, normalize, device, args.seed + 2, args.target)
        history.append(dict(epoch=epoch + 1, training_target_ce=loss_total / count, validation=val))
        print(f"Epoch {epoch+1}/{args.epochs}: train CE={loss_total/count:.3f}; "
              f"validation targeted ASR={val['targeted_asr']:.2%}; "
              f"control target rate={val['control_target_rate']:.2%}",
              flush=True)

    result = evaluate(model, test_loader, patch, control, normalize, device, args.seed + 3, args.target)
    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    output = dict(settings=settings, model="cifar10_resnet20", target_class=CLASSES[args.target],
                  device=str(device),
                  placement="random integer locations, fixed size, no rotation or scaling",
                  eligible_images="clean-correct test images excluding the target class",
                  history=history, test=result)
    torch.save(dict(patch=patch.detach().cpu(), control=control.cpu(), settings=settings),
               args.output / "patch.pt")
    save_image(patch.detach().cpu(), args.output / "patch.png")
    save_image(control.cpu(), args.output / "random_control.png")
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"Test clean accuracy: {result['clean_accuracy']:.2%}; patched accuracy: {result['patched_accuracy']:.2%}")
    print(f"Test targeted ASR: {result['targeted_asr']:.2%} ({result['target_hits']}/{result['eligible']}); "
          f"control target rate: {result['control_target_rate']:.2%} "
          f"({result['control_hits']}/{result['eligible']})")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
