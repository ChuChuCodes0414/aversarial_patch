"""Finetune a pruned hub model with the sparsity mask fixed."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from evaluate import MEAN, STD
from train_defended import test_accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Pruned model.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("Invalid training settings")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.weights, map_location=device, weights_only=True)
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                           pretrained=True, trust_repo=True).to(device).train()
    model.load_state_dict(saved["state_dict"], strict=True)
    masks = {k: (v != 0) for k, v in model.state_dict().items()
             if v.is_floating_point() and v.dim() >= 2 and "weight" in k}
    n = sum(m.numel() for m in masks.values())
    z = sum((~m).sum().item() for m in masks.values())
    print(f"Device: {device}; sparsity={z/n:.2%} ({z}/{n}); epochs={args.epochs}", flush=True)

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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_acc, best_state = 0.0, None
    for epoch in range(args.epochs):
        model.train()
        loss_total = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in masks:
                        param.mul_(masks[name])
            count += labels.size(0)
            loss_total += loss.item() * labels.size(0)
        scheduler.step()
        model.eval()
        acc = test_accuracy(model, test_loader, device)
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.cpu() for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch + 1, train_loss=loss_total / count, test_accuracy=acc))
        print(f"Epoch {epoch+1}/{args.epochs}: train loss={loss_total/count:.3f}; "
              f"test acc={acc:.2%} (best {best_acc:.2%})", flush=True)

    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    settings["weights"] = str(settings["weights"])
    torch.save(dict(state_dict=best_state, settings=settings), args.output / "model.pt")
    (args.output / "metrics.json").write_text(json.dumps(dict(
        settings=settings, sparsity=z / n, best_test_accuracy=best_acc,
        history=history), indent=2) + "\n")
    print(f"Best test accuracy: {best_acc:.2%}; saved to {args.output}")


if __name__ == "__main__":
    main()
