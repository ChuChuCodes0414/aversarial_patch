"""Train a CIFAR-10 ResNet-20 from scratch, optionally with patch augmentation."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from evaluate import MEAN, STD
from train_patch import locations, place_patch


def test_accuracy(model, loader, device):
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
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.patch_aug_p <= 1 or args.epochs < 1 or args.batch_size < 1 \
            or args.lr <= 0 or args.workers < 0 \
            or any(not 1 <= s <= 32 for s in args.patch_aug_sizes):
        parser.error("Invalid augmentation, training, or loader settings")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; patch-aug p={args.patch_aug_p} sizes={args.patch_aug_sizes}",
          flush=True)
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                           pretrained=False, trust_repo=True).to(device).train()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_set = datasets.CIFAR10(root="data", train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR10(root="data", train=False, download=True, transform=test_transform)
    options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, shuffle=True, **options)
    test_loader = DataLoader(test_set, shuffle=False, **options)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 150], gamma=0.1)
    aug_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    history = []
    best_acc, best_state = 0.0, None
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
        scheduler.step()
        acc = test_accuracy(model, test_loader, device)
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.cpu() for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch + 1, train_loss=loss_total / count, test_accuracy=acc))
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            print(f"Epoch {epoch+1}/{args.epochs}: train loss={loss_total/count:.3f}; "
                  f"test acc={acc:.2%} (best {best_acc:.2%})", flush=True)

    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    torch.save(dict(state_dict=best_state, settings=settings), args.output / "model.pt")
    (args.output / "metrics.json").write_text(json.dumps(dict(
        settings=settings, best_test_accuracy=best_acc, history=history), indent=2) + "\n")
    print(f"Best test accuracy: {best_acc:.2%}; saved to {args.output}")


if __name__ == "__main__":
    main()
