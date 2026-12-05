"""Evaluate saved untargeted patches against a pretrained CIFAR-10 classifier."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from evaluate import MEAN, STD
from train_patch import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Destination CIFAR-10 model")
    parser.add_argument("--run-dirs", nargs="+", default=None,
                        help="Explicit run dirs (overrides --sizes/--seeds grid)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 5, 7, 16])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.model.startswith("cifar10_") or args.batch_size < 1 or args.workers < 0:
        parser.error("Provide a CIFAR-10 model, positive batch size and nonnegative workers")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", args.model,
                           pretrained=True, trust_repo=True).to(device).eval()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    def normalize(images):
        return (images - mean) / std

    test = datasets.CIFAR10(root="data", train=False, download=True,
                            transform=transforms.ToTensor())
    loader = DataLoader(test, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    if args.run_dirs:
        jobs = [(d, None, None) for d in args.run_dirs]
    else:
        jobs = [(f"results/untargeted_{size}x{size}_seed{seed}", size, seed)
                for size in args.sizes for seed in args.seeds]
    rows = []
    for run, size, seed in jobs:
        path = Path(run) / "patch.pt"
        saved = torch.load(path, map_location=device, weights_only=True)
        settings = saved["settings"]
        size = settings["size"] if size is None else size
        seed = settings["seed"] if seed is None else seed
        if settings["size"] != size or settings["seed"] != seed:
            raise ValueError(f"Unexpected patch settings in {path}")
        results = evaluate(model, loader, saved["patch"], saved["control"],
                           normalize, device, seed + 3)
        row = dict(model=args.model, run=run, size=size, seed=seed, **results)
        rows.append(row)
        print(f"{args.model} {run}: "
              f"clean={results['clean_accuracy']:.2%}, "
              f"ASR={results['untargeted_asr']:.2%} "
              f"({results['attack_successes']}/{results['clean_correct']}), "
              f"control={results['random_patch_asr']:.2%} "
              f"({results['control_successes']}/{results['clean_correct']})", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model, "device": str(device),
                                       "source_model": "cifar10_resnet20",
                                       "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
