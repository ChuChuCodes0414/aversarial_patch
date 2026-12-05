"""Evaluate saved CIFAR-10 patches under test-time rotation/scale."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from evaluate import MEAN, STD
from patch_transform import locations_for, place_masked, transform_patch
from train_targeted_patch import CLASSES

# Vanilla subset: all 8 untargeted runs + 7x7/16x16 targeted over easy and
# hard target classes (dog, cat, airplane, horse) x 2 seeds = 24 runs.
VANILLA_RUNS = (
    [f"results/untargeted_{s}x{s}_seed{seed}" for s in (3, 5, 7, 16) for seed in (42, 43)]
    + [f"results/targeted_{s}x{s}_t{t}-{CLASSES[t]}_seed{seed}"
       for s in (7, 16) for t in (0, 3, 5, 7) for seed in (42, 43)]
)


def evaluate(model, loader, patch, control, normalize, device, seed, target, angle, scale):
    generator = torch.Generator(device=device).manual_seed(seed)
    stats = dict(total=0, clean_correct=0, eligible=0,
                 attack_hits=0, control_hits=0)
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            attacked_patch, mask = transform_patch(patch, angle, scale)
            baseline_patch, control_mask = transform_patch(control, angle, scale)
            size = attacked_patch.shape[-1]
            position = locations_for(images.size(0), size, images.shape[-1], device, generator)
            clean = model(normalize(images)).argmax(1)
            attacked = model(normalize(place_masked(images, attacked_patch, mask, position))).argmax(1)
            baseline = model(normalize(place_masked(images, baseline_patch, control_mask, position))).argmax(1)
            correct = clean.eq(labels)
            if target is None:
                attack = attacked.ne(labels)
                base = baseline.ne(labels)
                eligible = correct
            else:
                attack = attacked.eq(target)
                base = baseline.eq(target)
                eligible = correct & labels.ne(target)
            stats["total"] += labels.numel()
            stats["clean_correct"] += correct.sum().item()
            stats["eligible"] += eligible.sum().item()
            stats["attack_hits"] += (eligible & attack).sum().item()
            stats["control_hits"] += (eligible & base).sum().item()
    n = stats["eligible"]
    stats["asr"] = stats["attack_hits"] / n
    stats["control_rate"] = stats["control_hits"] / n
    stats["clean_accuracy"] = stats["clean_correct"] / stats["total"]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=list(VANILLA_RUNS))
    parser.add_argument("--angles", type=float, nargs="+", default=[0, 15, 30, 45])
    parser.add_argument("--scales", type=float, nargs="+", default=[0.75, 1.0, 1.25])
    parser.add_argument("--model", default="cifar10_resnet20")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Provide a positive batch size and nonnegative workers")
    if any(s <= 0 for s in args.scales):
        parser.error("Scales must be positive")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    # Angles at scale 1 plus scales at angle 0 (identity shared, not crossed).
    grid = [(a, 1.0) for a in args.angles] + [(0.0, s) for s in args.scales if s != 1.0]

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
    rows = []
    for run in args.runs:
        saved = torch.load(Path(run) / "patch.pt", map_location=device, weights_only=True)
        settings = saved["settings"]
        metrics = json.loads((Path(run) / "metrics.json").read_text())
        target = settings.get("target")
        seed = settings["seed"]
        for angle, scale in grid:
            results = evaluate(model, loader, saved["patch"], saved["control"],
                               normalize, device, seed + 3, target, angle, scale)
            row = dict(run=run, size=settings["size"], seed=seed, target=target,
                       angle=angle, scale=scale, **results)
            rows.append(row)
            kind = "targeted" if target is not None else "untargeted"
            print(f"{run} {kind} rot={angle:g} scale={scale:g}: "
                  f"ASR={results['asr']:.2%} ({results['attack_hits']}/{results['eligible']}), "
                  f"control={results['control_rate']:.2%}", flush=True)
        identity = next(r for r in rows if r["run"] == run and r["angle"] == 0 and r["scale"] == 1.0)
        test = metrics.get("test")
        if test is not None:
            original = test["targeted_asr" if target is not None else "untargeted_asr"]
            if abs(identity["asr"] - original) > 1e-9:
                print(f"WARNING: identity mismatch in {run}: {identity['asr']} vs {original}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model, "device": str(device),
                                       "grid": "angles at scale 1 plus scales at angle 0",
                                       "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
