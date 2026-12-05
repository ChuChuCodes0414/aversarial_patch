"""Evaluate saved targeted ImageNet patches against a torchvision classifier."""
import argparse
import json
from pathlib import Path

import torch

from in1k import (DEFAULT_DATA_DIR, MEAN, SIZES, SEEDS, STD, TARGETS, ensure_class_index,
                  load_model, make_loaders)
from train_targeted_patch_in import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, help="Destination torchvision model")
    parser.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR))
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--targets", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Provide a positive batch size and nonnegative workers")
    if any(not 0 <= t <= 9 for t in args.targets):
        parser.error("Targets must be 0-9")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    ensure_class_index()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.arch, device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    def normalize(images):
        return (images - mean) / std

    _, _, _, loader = make_loaders(args.data_dir, args.batch_size, args.workers, device)
    rows = []
    for size in args.sizes:
        for seed in args.seeds:
            for target in args.targets:
                name = TARGETS[target][0]
                path = Path(f"results/in_targeted_{size}x{size}_t{target}-{name}_seed{seed}/patch.pt")
                saved = torch.load(path, map_location=device, weights_only=True)
                settings = saved["settings"]
                if (settings["size"], settings["seed"], settings["target"]) != (size, seed, target):
                    raise ValueError(f"Unexpected patch settings in {path}")
                target1k = TARGETS[target][2]
                results = evaluate(model, loader, saved["patch"], saved["control"],
                                   normalize, device, seed + 3, target1k)
                row = dict(model=args.arch, size=size, seed=seed, target=target,
                           target_class=name, **results)
                rows.append(row)
                print(f"{args.arch} {size}x{size} t={name} seed {seed}: "
                      f"targeted ASR={results['targeted_asr']:.2%} "
                      f"({results['target_hits']}/{results['eligible']}), "
                      f"control={results['control_target_rate']:.2%} "
                      f"({results['control_hits']}/{results['eligible']})", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.arch, "device": str(device),
                                       "source_model": "resnet50",
                                       "eligible_images": "clean-correct val images excluding the target class",
                                       "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
