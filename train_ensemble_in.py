"""Train one untargeted patch against frozen ResNet-50 and VGG-16 (Imagenette)."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image

from in1k import (DEFAULT_DATA_DIR, MEAN, STD, IMAGE_SIZE, ensure_class_index,
                  load_model, locations, make_loaders)
from train_patch import place_patch
from train_patch_in import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--size", type=int, default=49)
    parser.add_argument("--archs", nargs=2, default=("resnet50", "vgg16"))
    parser.add_argument("--held-out", default="mobilenet_v2")
    parser.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.size <= IMAGE_SIZE or args.epochs < 1 or args.batch_size < 1 \
            or args.lr <= 0 or args.workers < 0:
        parser.error("Invalid size, epochs, batch size, learning rate, or worker count")
    args.output.mkdir(parents=True, exist_ok=False)
    ensure_class_index()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    names = tuple(args.archs)
    models = [load_model(name, device) for name in names]
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    def normalize(images):
        return (images - mean) / std

    train_set, val_set, train_loader, val_loader = make_loaders(
        args.data_dir, args.batch_size, args.workers, device)
    monitor_loader = DataLoader(Subset(val_set, range(1000)), shuffle=False,
                                batch_size=256, num_workers=args.workers,
                                pin_memory=device.type == "cuda")
    print(f"Training {args.size}x{args.size} seed {args.seed} on {device} "
          f"(amp={use_amp}) against {names}; held out {args.held_out}", flush=True)
    patch = torch.nn.Parameter(torch.rand(1, 3, args.size, args.size, device=device))
    control = torch.rand_like(patch).detach()
    optimizer = torch.optim.Adam([patch], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    position_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    history = []
    for epoch in range(args.epochs):
        loss_total = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            pos = locations(images.size(0), args.size, device, position_rng)
            optimizer.zero_grad(set_to_none=True)
            # Sequential per-model backward: identical grads, one graph at a
            # time (two-model joint backward spikes past 16GB with VGG-16).
            ces = []
            for model in models:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    patched = normalize(place_patch(images, patch, pos))
                    ce = F.cross_entropy(model(patched), labels)
                ces.append(ce.item())
                scaler.scale(-ce / len(models)).backward()
            scaler.step(optimizer)
            scaler.update()
            ce = sum(ces) / len(ces)
            with torch.no_grad():
                patch.clamp_(0, 1)
            count += labels.size(0)
            loss_total += ce * labels.size(0)
        validation = {name: evaluate(model, monitor_loader, patch, control, normalize,
                                     device, args.seed + 2)
                      for name, model in zip(names, models)}
        history.append(dict(epoch=epoch + 1, train_mean_ce=loss_total / count, validation=validation))
        print(f"Epoch {epoch+1}/{args.epochs}: mean CE={loss_total/count:.3f}, " +
              ", ".join(f"{name} val ASR={v['untargeted_asr']:.2%}" for name, v in validation.items()),
              flush=True)

    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    settings["data_dir"] = str(settings["data_dir"])
    torch.save(dict(patch=patch.detach().cpu(), control=control.cpu(), settings=settings,
                    source_models=names), args.output / "patch.pt")
    save_image(patch.detach().cpu(), args.output / "patch.png")
    save_image(control.cpu(), args.output / "random_control.png")
    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    test_results = {}
    for name in (*names, args.held_out):
        model = load_model(name, device)
        r = evaluate(model, val_loader, patch, control, normalize, device, args.seed + 3)
        test_results[name] = r
        print(f"{name} test: ASR={r['untargeted_asr']:.2%} "
              f"({r['attack_successes']}/{r['clean_correct']}), "
              f"control={r['random_patch_asr']:.2%} "
              f"({r['control_successes']}/{r['clean_correct']})", flush=True)
        del model
    (args.output / "metrics.json").write_text(json.dumps(dict(
        settings=settings, training_models=names, held_out_model=args.held_out,
        device=str(device), validation_monitor_images=1000,
        history=history, test=test_results), indent=2) + "\n")


if __name__ == "__main__":
    main()
