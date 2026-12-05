"""Evaluate saved untargeted ImageNet patches against a torchvision classifier."""
import argparse
import json
from pathlib import Path

import torch

from in1k import (DEFAULT_DATA_DIR, MEAN, SIZES, SEEDS, STD, ensure_class_index,
                  load_model, make_loaders)
from train_patch_in import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, help="Destination torchvision model")
    parser.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR))
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Provide a positive batch size and nonnegative workers")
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
            path = Path(f"results/in_untargeted_{size}x{size}_seed{seed}/patch.pt")
            saved = torch.load(path, map_location=device, weights_only=True)
            settings = saved["settings"]
            if settings["size"] != size or settings["seed"] != seed:
                raise ValueError(f"Unexpected patch settings in {path}")
            results = evaluate(model, loader, saved["patch"], saved["control"],
                               normalize, device, seed + 3)
            row = dict(model=args.arch, size=size, seed=seed, **results)
            rows.append(row)
            print(f"{args.arch} {size}x{size} seed {seed}: "
                  f"clean={results['clean_accuracy']:.2%}, "
                  f"ASR={results['untargeted_asr']:.2%} "
                  f"({results['attack_successes']}/{results['clean_correct']}), "
                  f"control={results['random_patch_asr']:.2%} "
                  f"({results['control_successes']}/{results['clean_correct']})", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.arch, "device": str(device),
                                       "source_model": "resnet50",
                                       "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
