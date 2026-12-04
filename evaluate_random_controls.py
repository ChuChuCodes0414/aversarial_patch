"""Measure class predictions under the saved random CIFAR-10 occlusions."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from evaluate import MEAN, STD
from train_patch import locations, place_patch

MODELS = ("cifar10_resnet20", "cifar10_vgg11_bn", "cifar10_mobilenetv2_x0_5")
SIZES = (3, 5, 7, 16)
SEEDS = (42, 43)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/random_control_by_class.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new path with --output.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = datasets.CIFAR10("data", train=False, transform=transforms.ToTensor())
    loader = DataLoader(data, batch_size=128, shuffle=False, num_workers=2,
                        pin_memory=device.type == "cuda")
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    controls = {}
    for size in SIZES:
        for seed in SEEDS:
            path = Path(f"results/untargeted_{size}x{size}_seed{seed}/patch.pt")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if (saved["settings"]["size"], saved["settings"]["seed"]) != (size, seed):
                raise ValueError(f"Unexpected control settings in {path}")
            controls[size, seed] = saved["control"].to(device)
    del saved

    results = []
    for name in MODELS:
        model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", name,
                               pretrained=True, trust_repo=True).to(device).eval()
        generators = {key: torch.Generator(device=device).manual_seed(key[1] + 3)
                      for key in controls}
        confusions = {key: torch.zeros((10, 10), dtype=torch.int64, device=device)
                      for key in controls}
        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)
                clean_predictions = model((images - mean) / std).argmax(dim=1)
                clean_correct = clean_predictions.eq(labels)
                for (size, seed), control in controls.items():
                    key = (size, seed)
                    positions = locations(labels.size(0), size, device, generators[key])
                    occluded = place_patch(images, control, positions)
                    predictions = model((occluded - mean) / std).argmax(dim=1)
                    pairs = 10 * labels[clean_correct] + predictions[clean_correct]
                    confusions[key] += torch.bincount(pairs, minlength=100).view(10, 10)

        for (size, seed), counts in confusions.items():
            counts = counts.cpu()
            correct = int(counts.sum())
            flipped = correct - int(counts.diagonal().sum())
            by_class = {}
            for i, label in enumerate(data.classes):
                eligible = correct - int(counts[i, :].sum())
                hits = int(counts[:, i].sum() - counts[i, i])
                by_class[label] = dict(eligible=eligible, hits=hits, rate=hits / eligible)
            results.append(dict(model=name, size=size, seed=seed, test_images=len(data),
                                clean_correct=correct, random_control_flips=flipped,
                                random_control_flip_rate=flipped / correct,
                                by_target_class=by_class))
        print(f"{name}: evaluated {len(controls)} controls on {len(data)} test images", flush=True)
        del model

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(dict(device=str(device), placement="same random placements as original controls",
                       eligible_images="clean-correct test images excluding the target class",
                       results=results), handle, indent=2)
        handle.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
