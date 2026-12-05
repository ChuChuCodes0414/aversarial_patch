"""Evaluate saved patches under post-hoc simplicity treatments."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms.functional import gaussian_blur

from evaluate import MEAN as CIFAR_MEAN, STD as CIFAR_STD
from train_patch import evaluate as evaluate_untargeted, locations as cifar_locations, place_patch

CIFAR_RUNS = (
    [f"results/untargeted_{s}x{s}_seed{seed}" for s in (7, 16) for seed in (42, 43)]
    + [f"results/targeted_{s}x{s}_t{t}-{n}_seed{seed}"
       for s in (7, 16) for t, n in ((5, "dog"), (7, "horse")) for seed in (42, 43)]
)
IN_RUNS = (
    [f"results/in_untargeted_{s}x{s}_seed{seed}" for s in (49, 112) for seed in (42, 43)]
    + [f"results/in_targeted_{s}x{s}_t9-parachute_seed{seed}" for s in (49, 112)
       for seed in (42, 43)]
)
TREATMENTS = ("identity", "posterize2", "posterize4", "blur")


def treat(patch, name):
    if name == "identity":
        return patch
    if name.startswith("posterize"):
        levels = int(name[len("posterize"):])
        return (patch * (levels - 1)).round().clamp(0, levels - 1) / (levels - 1)
    if name == "blur":
        return gaussian_blur(patch, kernel_size=[5, 5], sigma=1.0)
    raise ValueError(f"Unknown treatment {name}")


def run_cifar(run, treatments, batch_size, workers, device):
    from train_targeted_patch import evaluate as evaluate_targeted
    saved = torch.load(Path(run) / "patch.pt", map_location=device, weights_only=True)
    settings = saved["settings"]
    metrics = json.loads((Path(run) / "metrics.json").read_text())
    target = settings.get("target")
    test = datasets.CIFAR10(root="data", train=False, download=True, transform=transforms.ToTensor())
    loader = DataLoader(test, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                           pretrained=True, trust_repo=True).to(device).eval()
    mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
    rows = []
    for name in treatments:
        args = (model, loader, treat(saved["patch"], name), treat(saved["control"], name),
                lambda images: (images - mean) / std, device, settings["seed"] + 3)
        if target is None:
            results = evaluate_untargeted(*args)
        else:
            results = evaluate_targeted(*args, target)
        key = "targeted_asr" if target is not None else "untargeted_asr"
        rows.append(dict(run=run, size=settings["size"], seed=settings["seed"], target=target,
                         treatment=name, asr=results[key], **results))
        print(f"{run} {name}: ASR={results[key]:.2%}", flush=True)
    identity = next(r for r in rows if r["treatment"] == "identity")
    original = metrics["test"]["targeted_asr" if target is not None else "untargeted_asr"]
    if abs(identity["asr"] - original) > 1e-9:
        print(f"WARNING: identity mismatch in {run}: {identity['asr']} vs {original}")
    return rows


def run_imagenet(run, treatments, batch_size, workers, device):
    from in1k import DEFAULT_DATA_DIR, MEAN, STD, TARGETS, ensure_class_index, load_model, make_loaders
    ensure_class_index()
    saved = torch.load(Path(run) / "patch.pt", map_location=device, weights_only=True)
    settings = saved["settings"]
    metrics = json.loads((Path(run) / "metrics.json").read_text())
    target = settings.get("target")
    target1k = TARGETS[target][2] if target is not None else None
    _, _, _, loader = make_loaders(saved["settings"].get("data_dir") or DEFAULT_DATA_DIR,
                                   batch_size, workers, device)
    model = load_model("resnet50", device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    rows = []
    for name in treatments:
        args = (model, loader, treat(saved["patch"], name), treat(saved["control"], name),
                lambda images: (images - mean) / std, device, settings["seed"] + 3)
        if target is None:
            from train_patch_in import evaluate as evaluate_in
            results = evaluate_in(*args)
            key = "untargeted_asr"
        else:
            from train_targeted_patch_in import evaluate as evaluate_in_targeted
            results = evaluate_in_targeted(*args, target1k)
            key = "targeted_asr"
        rows.append(dict(run=run, size=settings["size"], seed=settings["seed"], target=target,
                         treatment=name, asr=results[key], **results))
        print(f"{run} {name}: ASR={results[key]:.2%}", flush=True)
    identity = next(r for r in rows if r["treatment"] == "identity")
    original = metrics["test"]["targeted_asr" if target is not None else "untargeted_asr"]
    if abs(identity["asr"] - original) > 1e-9:
        print(f"WARNING: identity mismatch in {run}: {identity['asr']} vs {original}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("cifar", "imagenet"), required=True)
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--treatments", nargs="+", default=list(TREATMENTS))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(t not in TREATMENTS for t in args.treatments):
        parser.error(f"Treatments must be among {', '.join(TREATMENTS)}")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    if args.domain == "imagenet" and args.batch_size == 128:
        args.batch_size = 256
    runs = args.runs or (CIFAR_RUNS if args.domain == "cifar" else IN_RUNS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for run in runs:
        if args.domain == "cifar":
            rows += run_cifar(run, args.treatments, args.batch_size, args.workers, device)
        else:
            rows += run_imagenet(run, args.treatments, args.batch_size, args.workers, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"domain": args.domain, "device": str(device),
                                       "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
