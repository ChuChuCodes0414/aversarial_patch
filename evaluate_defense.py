"""Re-evaluate saved CIFAR-10 patches against a defended ResNet-20."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from evaluate import MEAN, STD
from train_patch import evaluate as evaluate_untargeted
from train_targeted_patch import CLASSES, evaluate as evaluate_targeted


def clean_accuracy(model, loader, normalize, device):
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(normalize(images)).argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total


def run_dirs():
    runs = [(f"results/untargeted_{s}x{s}_seed{seed}", None)
            for s in (3, 5, 7, 16) for seed in (42, 43)]
    runs += [(f"results/targeted_{s}x{s}_t{t}-{CLASSES[t]}_seed{seed}", t)
             for s in (3, 5, 7, 16) for t in range(10) for seed in (42, 43)]
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Defended model.pt")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Provide a positive batch size and nonnegative workers")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                           pretrained=True, trust_repo=True).to(device).eval()
    saved_weights = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(saved_weights["state_dict"], strict=True)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    def normalize(images):
        return (images - mean) / std

    test = datasets.CIFAR10(root="data", train=False, download=True,
                            transform=transforms.ToTensor())
    loader = DataLoader(test, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    rows = []
    for run, target in run_dirs():
        saved = torch.load(Path(run) / "patch.pt", map_location=device, weights_only=True)
        settings = saved["settings"]
        original = json.loads((Path(run) / "metrics.json").read_text())["test"]
        args_fn = (model, loader, saved["patch"], saved["control"], normalize, device,
                   settings["seed"] + 3)
        try:
            if target is None:
                results = evaluate_untargeted(*args_fn)
                after = results["untargeted_asr"]
            else:
                results = evaluate_targeted(*args_fn, target)
                after = results["targeted_asr"]
            acc = results["clean_accuracy"]
        except ZeroDivisionError:
            # No eligible images: model classifies nothing correctly. ASR is
            # undefined, so record None rather than a misleading number.
            results = {}
            after = None
            acc = clean_accuracy(model, loader, normalize, device)
            results["clean_accuracy"] = acc
        before = original["targeted_asr" if target is not None else "untargeted_asr"]
        row = dict(run=run, size=settings["size"], seed=settings["seed"], target=target,
                   asr_before=before, asr_after=after, **results)
        rows.append(row)
        kind = "targeted" if target is not None else "untargeted"
        tag = "n/a (no eligible)" if after is None else f"{after:.2%}"
        print(f"{run} {kind}: ASR {before:.2%} -> {tag} (clean acc {acc:.2%})", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"weights": str(args.weights), "device": str(device),
                                       "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
