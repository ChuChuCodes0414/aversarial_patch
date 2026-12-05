"""Train and evaluate a universal targeted ImageNet patch (Imagenette data)."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from torchvision.utils import save_image

from in1k import (DEFAULT_DATA_DIR, MEAN, STD, IMAGE_SIZE, TARGETS, ensure_class_index,
                  load_model, locations, make_loaders, target_index)
from train_patch import place_patch


def parse_target(value):
    try:
        return target_index(value)[0]
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error))


def evaluate(model, loader, patch, control, normalize, device, seed, target1k):
    generator = torch.Generator(device=device).manual_seed(seed)
    stats = dict(total=0, clean_correct=0, eligible=0, patched_correct=0,
                 target_hits=0, control_hits=0,
                 attack_flips=0, control_flips=0)
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            position = locations(images.size(0), patch.shape[-1], device, generator)
            clean = model(normalize(images)).argmax(1)
            attacked = model(normalize(place_patch(images, patch, position))).argmax(1)
            baseline = model(normalize(place_patch(images, control, position))).argmax(1)
            correct = clean.eq(labels)
            eligible = correct & labels.ne(target1k)
            stats["total"] += labels.numel()
            stats["clean_correct"] += correct.sum().item()
            stats["eligible"] += eligible.sum().item()
            stats["patched_correct"] += attacked.eq(labels).sum().item()
            stats["target_hits"] += (eligible & attacked.eq(target1k)).sum().item()
            stats["control_hits"] += (eligible & baseline.eq(target1k)).sum().item()
            stats["attack_flips"] += (correct & attacked.ne(labels)).sum().item()
            stats["control_flips"] += (correct & baseline.ne(labels)).sum().item()
    n = stats["eligible"]
    stats["clean_accuracy"] = stats["clean_correct"] / stats["total"]
    stats["patched_accuracy"] = stats["patched_correct"] / stats["total"]
    stats["targeted_asr"] = stats["target_hits"] / n
    stats["control_target_rate"] = stats["control_hits"] / n
    stats["untargeted_asr"] = stats["attack_flips"] / stats["clean_correct"]
    stats["random_patch_asr"] = stats["control_flips"] / stats["clean_correct"]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=parse_target, required=True,
                        help="Target class: 0-9 or Imagenette class name")
    parser.add_argument("--arch", default="resnet50")
    parser.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR))
    parser.add_argument("--size", type=int, default=49)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not 1 <= args.size <= IMAGE_SIZE or args.epochs < 1 or args.batch_size < 1 \
            or args.lr <= 0 or args.workers < 0:
        parser.error("Invalid size, epochs, batch size, learning rate, or worker count")
    name = TARGETS[args.target][0]
    if args.output is None:
        args.output = Path(f"results/in_targeted_{args.size}x{args.size}"
                           f"_t{args.target}-{name}_seed{args.seed}")
    args.output.mkdir(parents=True, exist_ok=False)
    ensure_class_index()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    target1k = TARGETS[args.target][2]
    print(f"Device: {device} (amp={use_amp}); training {args.size}x{args.size} patch "
          f"toward {name} (1K index {target1k}) on {args.arch}", flush=True)
    model = load_model(args.arch, device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    def normalize(images):
        return (images - mean) / std

    train_set, val_set, train_loader, val_loader = make_loaders(
        args.data_dir, args.batch_size, args.workers, device)
    monitor_loader = DataLoader(Subset(val_set, range(1000)), shuffle=False,
                                batch_size=256, num_workers=args.workers,
                                pin_memory=device.type == "cuda")
    print(f"Train images: {len(train_set)}; val images: {len(val_set)}", flush=True)

    patch = torch.nn.Parameter(torch.rand(1, 3, args.size, args.size, device=device))
    control = torch.rand_like(patch).detach()
    optimizer = torch.optim.Adam([patch], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    position_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    history = []
    for epoch in range(args.epochs):
        loss_total = 0.0
        count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            position = locations(images.size(0), args.size, device, position_rng)
            optimizer.zero_grad(set_to_none=True)
            targets = torch.full_like(labels, target1k)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(model(normalize(place_patch(images, patch, position))), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                patch.clamp_(0, 1)
            count += labels.size(0)
            loss_total += loss.item() * labels.size(0)
        val = evaluate(model, monitor_loader, patch, control, normalize, device, args.seed + 2, target1k)
        history.append(dict(epoch=epoch + 1, training_target_ce=loss_total / count, validation=val))
        print(f"Epoch {epoch+1}/{args.epochs}: train CE={loss_total/count:.3f}; "
              f"validation targeted ASR={val['targeted_asr']:.2%}; "
              f"control target rate={val['control_target_rate']:.2%}",
              flush=True)

    result = evaluate(model, val_loader, patch, control, normalize, device, args.seed + 3, target1k)
    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    settings["data_dir"] = str(settings["data_dir"])
    output = dict(settings=settings, model=args.arch, target_class=name, target_1k_index=target1k,
                  device=str(device), validation_monitor_images=1000,
                  placement="random integer locations, fixed size, no rotation or scaling",
                  eligible_images="clean-correct val images excluding the target class",
                  history=history, test=result)
    torch.save(dict(patch=patch.detach().cpu(), control=control.cpu(), settings=settings),
               args.output / "patch.pt")
    save_image(patch.detach().cpu(), args.output / "patch.png")
    save_image(control.cpu(), args.output / "random_control.png")
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"Test clean accuracy: {result['clean_accuracy']:.2%}; patched accuracy: {result['patched_accuracy']:.2%}")
    print(f"Test targeted ASR: {result['targeted_asr']:.2%} ({result['target_hits']}/{result['eligible']}); "
          f"control target rate: {result['control_target_rate']:.2%} "
          f"({result['control_hits']}/{result['eligible']})")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
