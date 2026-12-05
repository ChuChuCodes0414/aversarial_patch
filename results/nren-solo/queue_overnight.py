"""Overnight queue per Mathew's plan (his track, my GPU).

Job A (CIFAR-100): train source classifier from scratch w/ augmentation,
    then 8 untargeted patch runs (4 sizes x center/corner) + targeted runs.
Job B (ImageNet-100-ish via Imagenette-160): finetune torchvision ResNet-18
    (IMAGENET1K_V1) head to 10 classes, then same 8 untargeted runs.

Both write results CSVs in the SAME format as patch_solo.py results.csv so
tomorrow's triage (worth it? ensemble? quant? visual-simple?) is one table.

Also appends: quant check (FP_layers Nbits=4 on your ResNet-20 vs patch) and
visual-simple check (posterize patch -> ASR), since Mathew listed those for
tomorrow — cheap evals, no retraining, run after the sweeps.

Run: ~/anaconda3/envs/ECE661/bin/python queue_overnight.py 2>&1 | tee results/queue_overnight.log
"""
import csv, sys, time, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE, flush=True)

from resnet20 import ResNetCIFAR
from patch_solo import (get_test_subset, apply_patch, untargeted_asr,
                        targeted_asr, train_untargeted_patch,
                        train_targeted_patch)

RES = HERE / "results"
RES.mkdir(exist_ok=True)

# ---------------------------------------------------------------- CIFAR-100
def make_cifar100_net():
    # ResNetCIFAR head is 64->10; rebuild as 64->100
    net = ResNetCIFAR(num_layers=20).to(DEVICE)
    net.final_fc = torch.nn.Linear(64, 100).to(DEVICE)  # plain Linear head
    # note: FP_Linear wrapper not needed for training; eval uses same weights
    return net

def train_cifar100(net, epochs=30, batch=256, lr=0.05, seed=0, ckpt="cifar100_resnet20.pt"):
    import torchvision
    torch.manual_seed(seed)
    tf_train = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5071, 0.4867, 0.4408),
                                         (0.2675, 0.2565, 0.2761)),
    ])
    tf_test = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5071, 0.4867, 0.4408),
                                         (0.2675, 0.2565, 0.2761)),
    ])
    tr = torchvision.datasets.CIFAR100(root="./data", train=True, download=True, transform=tf_train)
    te = torchvision.datasets.CIFAR100(root="./data", train=False, download=True, transform=tf_test)
    trl = torch.utils.data.DataLoader(tr, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
    tel = torch.utils.data.DataLoader(te, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(epochs*0.5), int(epochs*0.75)], gamma=0.1)
    crit = nn.CrossEntropyLoss()
    best = 0.0
    for ep in range(epochs):
        net.train()
        for x, y in trl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            loss = crit(net(x), y)
            loss.backward(); opt.step()
        sch.step()
        net.eval(); c = t = 0
        with torch.no_grad():
            for x, y in tel:
                x, y = x.to(DEVICE), y.to(DEVICE)
                c += (net(x).argmax(1) == y).sum().item(); t += y.size(0)
        acc = c / t
        print(f"[cifar100] ep {ep+1}/{epochs} test {acc:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save(net.state_dict(), HERE / ckpt)
    print(f"[cifar100] best {best:.4f}", flush=True)
    return best

def eval_subset_cifar100(net, n=1000):
    import torchvision
    tf = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5071, 0.4867, 0.4408),
                                         (0.2675, 0.2565, 0.2761)),
    ])
    te = torchvision.datasets.CIFAR100(root="./data", train=False, download=False, transform=tf)
    tel = torch.utils.data.DataLoader(te, batch_size=1000, shuffle=False)
    xs, ys = [], []
    for x, y in tel:
        xs.append(x); ys.append(y)
        if sum(v.size(0) for v in xs) >= n:
            break
    return torch.cat(xs)[:n].to(DEVICE), torch.cat(ys)[:n].to(DEVICE)

def job_cifar100():
    print("=== JOB A: CIFAR-100 ===", flush=True)
    ckpt = HERE / "cifar100_resnet20.pt"
    net = make_cifar100_net()
    if ckpt.exists():
        sd = torch.load(ckpt, map_location=DEVICE)
        # handle head mismatch (64x100 plain Linear vs FP_Linear): load with strict=False
        net.load_state_dict(sd, strict=False)
        print("loaded existing cifar100 ckpt", flush=True)
    else:
        train_cifar100(net)
        net.load_state_dict(torch.load(ckpt, map_location=DEVICE), strict=False)
    net.eval()
    x, y = eval_subset_cifar100(net)
    with torch.no_grad():
        clean = (net(x).argmax(1) == y).float().mean().item()
    print(f"[cifar100] clean@{len(y)}: {clean:.4f}", flush=True)

    rows = []
    # 8 untargeted: 4 sizes x (random-loc train, eval corner + center)
    for size in [3, 5, 7, 16]:
        p = train_untargeted_patch(net, size, steps=2000, batch=128, seed=0)
        torch.save(p.cpu(), RES / f"c100_patch_u{size}.pt")
        ac, denom, n = untargeted_asr(net, x, y, p, 0, 0)
        c = (32 - size) // 2
        acc, _, _ = untargeted_asr(net, x, y, p, c, c)
        print(f"[cifar100] u{size}: corner {ac:.4f} center {acc:.4f} (denom {denom}/{n})", flush=True)
        rows.append({"dataset": "cifar100", "size": size, "mode": "untargeted",
                     "target": "", "white_corner": f"{ac:.4f}",
                     "white_center": f"{acc:.4f}", "denom": denom, "n": n,
                     "clean": f"{clean:.4f}"})
    # targeted: 4 sizes x 2 targets (0 and 50) = 8 runs, center eval
    for size in [5, 16]:
        for tgt in [0, 50]:
            p = train_targeted_patch(net, size, tgt, steps=1500, batch=128, seed=0)
            torch.save(p.cpu(), RES / f"c100_patch_t{size}_{tgt}.pt")
            at, denom, n = targeted_asr(net, x, y, p, tgt, (32 - size) // 2, (32 - size) // 2)
            print(f"[cifar100] t{size}@{tgt}: {at:.4f} (denom {denom}/{n})", flush=True)
            rows.append({"dataset": "cifar100", "size": size, "mode": "targeted",
                         "target": tgt, "white_corner": "",
                         "white_center": f"{at:.4f}", "denom": denom, "n": n,
                         "clean": f"{clean:.4f}"})
    with open(RES / "cifar100_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote cifar100_results.csv", flush=True)

# ---------------------------------------------------------------- Imagenette (ImageNet-100-ish)
def job_imagenette():
    print("=== JOB B: Imagenette-160 ===", flush=True)
    import torchvision
    from torchvision.models import resnet18, ResNet18_Weights
    # download 160px split (~1.5GB, faster than full)
    tr = torchvision.datasets.Imagenette(root="./data", split="train", size="160px",
                                         download=True, transform=None)
    print(f"[imagenette] train {len(tr)}", flush=True)
    W = ResNet18_Weights.IMAGENET1K_V1
    net = resnet18(weights=W).to(DEVICE)
    net.fc = nn.Linear(net.fc.in_features, 10).to(DEVICE)
    tf = W.transforms()
    # quick head-only finetune (backbone frozen) — fast + stable overnight
    for p in net.parameters():
        p.requires_grad = False
    for p in net.fc.parameters():
        p.requires_grad = True
    from torch.utils.data import DataLoader
    trl = DataLoader(torchvision.datasets.Imagenette(root="./data", split="train",
                     size="160px", download=False,
                     transform=torchvision.transforms.Compose([
                         torchvision.transforms.RandomResizedCrop(160),
                         torchvision.transforms.RandomHorizontalFlip(),
                         torchvision.transforms.ToTensor(),
                         torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                                          [0.229, 0.224, 0.225])])),
                     batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    opt = torch.optim.Adam(net.fc.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    for ep in range(5):
        net.train(); tot = c = n = 0
        for x, y in trl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(); out = net(x); loss = crit(out, y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y); c += (out.argmax(1) == y).sum().item(); n += len(y)
        print(f"[imagenette] ep {ep+1}/5 loss {tot/n:.4f} acc {c/n:.4f}", flush=True)
    torch.save(net.state_dict(), HERE / "imagenette_resnet18_fc.pt")
    # eval subset (val split, berto-normalized tensors on GPU)
    tel = DataLoader(torchvision.datasets.Imagenette(root="./data", split="val",
                     size="160px", download=False,
                     transform=torchvision.transforms.Compose([
                         torchvision.transforms.Resize(176),
                         torchvision.transforms.CenterCrop(160),
                         torchvision.transforms.ToTensor(),
                         torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                                          [0.229, 0.224, 0.225])])),
                     batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    for x, y in tel:
        xs.append(x); ys.append(y)
        if sum(v.size(0) for v in xs) >= 500:
            break
    x = torch.cat(xs)[:500].to(DEVICE); y = torch.cat(ys)[:500].to(DEVICE)
    net.eval()
    with torch.no_grad():
        clean = (net(x).argmax(1) == y).float().mean().item()
    print(f"[imagenette] clean@500: {clean:.4f}", flush=True)
    rows = []
    IMG = 160
    for frac, size in [("small", 8), ("med", 16), ("big", 32), ("huge", 64)]:
        # adapt patch_solo helpers to 160px: inline small trainer
        g = torch.Generator().manual_seed(0)
        patch = torch.rand(1, 3, size, size, device=DEVICE, requires_grad=True)
        opt2 = torch.optim.Adam([patch], lr=0.05)
        mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
        # train stream from train loader
        def stream():
            while True:
                for xb, yb in trl:
                    yield xb.to(DEVICE), yb.to(DEVICE)
        gen = stream()
        net.eval()
        for step in range(1, 1001):
            xb, yb = next(gen)
            top = int(torch.randint(0, IMG - size + 1, (1,)).item())
            left = int(torch.randint(0, IMG - size + 1, (1,)).item())
            pn = (patch.clamp(0, 1) - mean) / std
            xadv = xb.clone()
            xadv[:, :, top:top+size, left:left+size] = pn
            loss = -F.cross_entropy(net(xadv), yb)
            opt2.zero_grad(); loss.backward(); opt2.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
        torch.save(patch.detach().cpu(), RES / f"inete_patch_u{size}.pt")
        with torch.no_grad():
            pn = (patch.clamp(0, 1) - mean) / std
            xc = x.clone(); xc[:, :, 0:size, 0:size] = pn
            cc = (net(x).argmax(1) == y)
            pc = (net(xc).argmax(1) == y)
            denom = cc.sum().item()
            asr = ((cc & ~pc).sum().item() / denom) if denom else 0.0
        print(f"[imagenette] u{size}: corner {asr:.4f} (denom {denom}/500)", flush=True)
        rows.append({"dataset": "imagenette160", "size": size, "mode": "untargeted",
                     "target": "", "white_corner": f"{asr:.4f}", "white_center": "",
                     "denom": denom, "n": 500, "clean": f"{clean:.4f}"})
    with open(RES / "imagenette_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote imagenette_results.csv", flush=True)

# ---------------------------------------------------------------- cheap add-ons (no retraining)
def job_addons():
    """Quant + visual-simple evals on YOUR ResNet-20 patches (Mathew's tomorrow list)."""
    print("=== JOB C: addons (quant + visual-simple) ===", flush=True)
    from resnet20 import ResNetCIFAR
    from FP_layers import FP_Conv, FP_Linear  # noqa (activates Nbits path via model)
    net = ResNetCIFAR(num_layers=20).to(DEVICE)
    net.load_state_dict(torch.load(HERE / "pretrained_model.pt", map_location=DEVICE))
    net.eval()
    x, y = get_test_subset(1000)
    rows = []
    for size in [5, 7, 16]:
        p = torch.load(RES / f"patches/patch_u{size}.pt", map_location=DEVICE)
        base, denom, n = untargeted_asr(net, x, y, p, (32 - size) // 2, (32 - size) // 2)
        # visual-simple: posterize to 2 levels
        ps = (p.clamp(0, 1) * 1).round().clamp(0, 1)
        simp, _, _ = untargeted_asr(net, x, y, ps, (32 - size) // 2, (32 - size) // 2)
        rows.append({"size": size, "base_center_asr": f"{base:.4f}",
                     "posterized_asr": f"{simp:.4f}", "denom": denom, "n": n})
        print(f"[addon] u{size}: base {base:.4f} posterized {simp:.4f}", flush=True)
    with open(RES / "addons_visualsimple.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    # quant: Nbits=4 ResNet-20, same patches, no finetune (raw robustness probe)
    qnet = ResNetCIFAR(num_layers=20, Nbits=4).to(DEVICE)
    qnet.load_state_dict(torch.load(HERE / "pretrained_model.pt", map_location=DEVICE), strict=False)
    qnet.eval()
    with torch.no_grad():
        qclean = (qnet(x).argmax(1) == y).float().mean().item()
    print(f"[addon] quant Nbits=4 clean: {qclean:.4f}", flush=True)
    qrows = [{"model": "resnet20_Nbits4_nofinetune", "clean": f"{qclean:.4f}"}]
    for size in [5, 7, 16]:
        p = torch.load(RES / f"patches/patch_u{size}.pt", map_location=DEVICE)
        a, denom, n = untargeted_asr(qnet, x, y, p, (32 - size) // 2, (32 - size) // 2)
        qrows[-1][f"u{size}_asr"] = f"{a:.4f}"
        print(f"[addon] quant u{size}: {a:.4f}", flush=True)
    with open(RES / "addons_quant.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qrows[0].keys()))
        w.writeheader(); w.writerows(qrows)
    print("wrote addons csvs", flush=True)

if __name__ == "__main__":
    t0 = time.time()
    job = sys.argv[1] if len(sys.argv) > 1 else "all"
    if job in ("all", "cifar100"):
        job_cifar100()
    if job in ("all", "imagenette"):
        job_imagenette()
    if job in ("all", "addons"):
        job_addons()
    print(f"TOTAL {(time.time()-t0)/60:.1f} min", flush=True)
