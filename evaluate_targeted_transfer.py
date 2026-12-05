"""Evaluate saved targeted patches against a pretrained CIFAR-10 classifier."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from evaluate import MEAN, STD
from train_targeted_patch import CLASSES, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Destination CIFAR-10 model")
    parser.add_argument("--run-dirs", nargs="+", default=None,
                        help="Explicit run dirs (overrides sizes/seeds/targets grid)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 5, 7, 16])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--targets", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.model.startswith("cifar10_") or args.batch_size < 1 or args.workers < 0:
        parser.error("Provide a CIFAR-10 model, positive batch size and nonnegative workers")
    if any(not 0 <= t <= 9 for t in args.targets):
        parser.error("Targets must be 0-9")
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
        jobs = [(d, None, None, None) for d in args.run_dirs]
    else:
        jobs = [(f"results/targeted_{size}x{size}_t{target}-{CLASSES[target]}_seed{seed}",
                 size, seed, target)
                for size in args.sizes for seed in args.seeds for target in args.targets]
    rows = []
    for run, size, seed, target in jobs:
        path = Path(run) / "patch.pt"
        saved = torch.load(path, map_location=device, weights_only=True)
        settings = saved["settings"]
        size = settings["size"] if size is None else size
        seed = settings["seed"] if seed is None else seed
        target = settings["target"] if target is None else target
        if (settings["size"], settings["seed"], settings["target"]) != (size, seed, target):
            raise ValueError(f"Unexpected patch settings in {path}")
        results = evaluate(model, loader, saved["patch"], saved["control"],
                           normalize, device, seed + 3, target)
        row = dict(model=args.model, run=run, size=size, seed=seed, target=target,
                   target_class=CLASSES[target], **results)
        rows.append(row)
        print(f"{args.model} {run}: "
              f"targeted ASR={results['targeted_asr']:.2%} "
              f"({results['target_hits']}/{results['eligible']}), "
              f"control={results['control_target_rate']:.2%} "
              f"({results['control_hits']}/{results['eligible']})", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model, "device": str(device),
                                       "source_model": "cifar10_resnet20",
                                       "eligible_images": "clean-correct test images excluding the target class",
                                       "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
