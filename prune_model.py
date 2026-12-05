"""Global magnitude-prune a hub CIFAR-10 ResNet-20 to a target sparsity."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils import prune


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="cifar10_resnet20")
    parser.add_argument("--sparsity", type=float, required=True,
                        help="Fraction of conv/linear weights to zero (0-1)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.sparsity < 1:
        parser.error("Sparsity must be in [0, 1)")
    args.output.mkdir(parents=True, exist_ok=False)
    model = torch.hub.load("chenyaofo/pytorch-cifar-models:master", args.model,
                           pretrained=True, trust_repo=True)
    targets = [(m, "weight") for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    if args.sparsity > 0:
        prune.global_unstructured(targets, pruning_method=prune.L1Unstructured,
                                  amount=args.sparsity)
        for module, name in targets:
            prune.remove(module, name)
    state = model.state_dict()
    weights = [v.reshape(-1) for k, v in state.items()
               if v.is_floating_point() and v.dim() >= 2 and "weight" in k]
    flat = torch.cat(weights)
    zeros = (flat == 0).sum().item()
    report = dict(target_sparsity=args.sparsity,
                  prunable_params=flat.numel(),
                  zero_params=zeros,
                  achieved_sparsity=zeros / flat.numel())
    torch.save(dict(state_dict=state, settings=vars(args) | {"output": str(args.output)}),
               args.output / "model.pt")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Sparsity target={args.sparsity:.2%} achieved={report['achieved_sparsity']:.2%} "
          f"({zeros}/{flat.numel()}); saved to {args.output}")


if __name__ == "__main__":
    main()
