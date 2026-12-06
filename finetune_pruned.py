"""Finetune a pruned hub model with the sparsity mask fixed."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from train_defended import VAL_SEED, VAL_SIZE, classification_accuracy, make_train_val_loaders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Pruned model.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("Invalid training settings")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.weights, map_location=device, weights_only=True)
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", "cifar10_resnet20",
                           pretrained=True, trust_repo=True).to(device).train()
    model.load_state_dict(saved["state_dict"], strict=True)
    masks = {k: (v != 0) for k, v in model.state_dict().items()
             if v.is_floating_point() and v.dim() >= 2 and "weight" in k}
    n = sum(m.numel() for m in masks.values())
    z = sum((~m).sum().item() for m in masks.values())
    print(f"Device: {device}; sparsity={z/n:.2%} ({z}/{n}); epochs={args.epochs}", flush=True)

    train_loader, val_loader = make_train_val_loaders(args.batch_size, args.workers, device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_acc, best_state, best_epoch = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        loss_total = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in masks:
                        param.mul_(masks[name])
            count += labels.size(0)
            loss_total += loss.item() * labels.size(0)
        scheduler.step()
        acc = classification_accuracy(model, val_loader, device)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch + 1
            best_state = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch + 1, train_loss=loss_total / count, validation_accuracy=acc))
        print(f"Epoch {epoch+1}/{args.epochs}: train loss={loss_total/count:.3f}; "
              f"val acc={acc:.2%} (best {best_acc:.2%})", flush=True)

    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    settings.update(validation_size=VAL_SIZE, validation_seed=VAL_SEED)
    settings["weights"] = str(settings["weights"])
    torch.save(dict(state_dict=best_state, settings=settings), args.output / "model.pt")
    (args.output / "metrics.json").write_text(json.dumps(dict(
        settings=settings, sparsity=z / n, best_validation_accuracy=best_acc, best_epoch=best_epoch,
        history=history), indent=2) + "\n")
    print(f"Best validation accuracy: {best_acc:.2%}; saved to {args.output}")


if __name__ == "__main__":
    main()
