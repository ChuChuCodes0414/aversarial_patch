"""Train one untargeted patch against frozen ResNet-20 and VGG-11."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.utils import save_image

from evaluate import MEAN, STD
from train_patch import evaluate, locations, place_patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--size", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.size <= 32 or args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("Invalid size, epochs, batch size, learning rate, or worker count")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = ("cifar10_resnet20", "cifar10_vgg11_bn")
    # Do not let constructing the second model perturb the training RNG stream.
    resnet = torch.hub.load("chenyaofo/pytorch-cifar-models:master", names[0],
                            pretrained=True, trust_repo=True).to(device).eval()
    with torch.random.fork_rng(devices=[]):
        vgg = torch.hub.load("chenyaofo/pytorch-cifar-models:master", names[1],
                             pretrained=True, trust_repo=True).to(device).eval()
    models = (resnet, vgg)
    for model in models:
        for p in model.parameters():
            p.requires_grad_(False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    def normalize(images):
        return (images - mean) / std

    data = datasets.CIFAR10(root="data", train=True, download=True, transform=transforms.ToTensor())
    train, val = random_split(data, [45000, 5000],
                              generator=torch.Generator().manual_seed(args.seed))
    test = datasets.CIFAR10(root="data", train=False, download=True, transform=transforms.ToTensor())
    options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, shuffle=False, **options)
    test_loader = DataLoader(test, shuffle=False, **options)
    patch = torch.nn.Parameter(torch.rand(1, 3, args.size, args.size, device=device))
    control = torch.rand_like(patch).detach()
    optimizer = torch.optim.Adam([patch], lr=args.lr)
    position_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    print(f"Training {args.size}x{args.size} seed {args.seed} on {device}", flush=True)
    history = []
    for epoch in range(args.epochs):
        loss_total = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            pos = locations(images.size(0), args.size, device, position_rng)
            optimizer.zero_grad(set_to_none=True)
            patched = normalize(place_patch(images, patch, pos))
            ce = sum(F.cross_entropy(model(patched), labels) for model in models) / len(models)
            (-ce).backward()
            optimizer.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            count += labels.size(0)
            loss_total += ce.item() * labels.size(0)
        validation = {name: evaluate(model, val_loader, patch, control, normalize, device, args.seed + 2)
                      for name, model in zip(names, models)}
        history.append(dict(epoch=epoch + 1, train_mean_ce=loss_total/count, validation=validation))
        print(f"Epoch {epoch+1}: mean CE={loss_total/count:.3f}, " +
              ", ".join(f"{name} val ASR={v['untargeted_asr']:.2%}" for name, v in validation.items()),
              flush=True)

    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    torch.save(dict(patch=patch.detach().cpu(), control=control.cpu(), settings=settings,
                    source_models=names), args.output / "patch.pt")
    save_image(patch.detach().cpu(), args.output / "patch.png")
    save_image(control.cpu(), args.output / "random_control.png")
    # Evaluate the saved final patch on each seen model and one held-out model.
    del models, resnet, vgg
    if device.type == "cuda":
        torch.cuda.empty_cache()
    test_results = {}
    for name in (*names, "cifar10_mobilenetv2_x0_5"):
        model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", name,
                               pretrained=True, trust_repo=True).to(device).eval()
        r = evaluate(model, test_loader, patch, control, normalize, device, args.seed + 3)
        test_results[name] = r
        print(f"{name} test: ASR={r['untargeted_asr']:.2%} "
              f"({r['attack_successes']}/{r['clean_correct']}), "
              f"control={r['random_patch_asr']:.2%} "
              f"({r['control_successes']}/{r['clean_correct']})", flush=True)
        del model
    (args.output / "metrics.json").write_text(json.dumps(dict(settings=settings,
        training_models=names, held_out_model="cifar10_mobilenetv2_x0_5",
        device=str(device), history=history, test=test_results), indent=2) + "\n")


if __name__ == "__main__":
    main()
