"""Evaluate a pretrained CIFAR-10 classifier on the clean test set."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="cifar10_resnet20")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if not args.model.startswith("cifar10_"):
        parser.error("--model must start with cifar10_")
    if args.batch_size <= 0 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    data = datasets.CIFAR10(root=str(args.data_dir), train=False, download=True, transform=transform)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", args.model,
                           pretrained=True, trust_repo=True)
    model.to(device).eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    print(f"Model: {args.model} | Device: {device} | Test images: {total}")
    print(f"Clean top-1 accuracy: {100 * correct / total:.2f}% ({correct}/{total})")


if __name__ == "__main__":
    main()
