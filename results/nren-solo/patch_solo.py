"""Standalone adversarial patch pipeline — Nathanael solo track (no Mathew dependency).

Reuses HW4 ResNet-20 + CIFAR-10 loaders. Self-contained patch code written
from the proposal's A(p,x,l,t) formulation + Brown et al. 2017 objective,
NOT copied from Mathew (no access). If his code lands later, compare /
reconcile then — this gives you independent numbers for the poster either way.

Protocol (matches instructor feedback fixes):
- Fixed eval subset: first N_TEST test images, seed-pinned (no cherry-picking)
- Untargeted ASR = P(patched wrong | clean correct)
- Targeted ASR  = P(patched == target | clean correct AND clean != target)
- Always logs clean acc alongside ASR on the SAME subset.

Usage (ECE661 conda env, GPU box):
    ~/anaconda3/envs/ECE661/bin/python patch_solo.py --mode check
    ~/anaconda3/envs/ECE661/bin/python patch_solo.py --mode train-all   # overnight
    ~/anaconda3/envs/ECE661/bin/python patch_solo.py --mode eval --patch-csv results/patches/size7.csv
"""
import argparse, csv, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # resnet20.py, train_util.py, FP_layers.py live here

import torch
import torch.nn.functional as F

# --- model + data (HW4) ---
from resnet20 import ResNetCIFAR
from train_util import CIFAR10Loader, MEAN, STD

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT = HERE / "pretrained_model.pt"

MEAN_T = None
STD_T = None

def get_stats():
    global MEAN_T, STD_T
    if MEAN_T is None:
        MEAN_T = torch.tensor(MEAN, device=DEVICE).view(1, 3, 1, 1)
        STD_T = torch.tensor(STD, device=DEVICE).view(1, 3, 1, 1)
    return MEAN_T, STD_T

def load_source():
    net = ResNetCIFAR(num_layers=20).to(DEVICE)
    sd = torch.load(CKPT, map_location=DEVICE)
    net.load_state_dict(sd)
    net.eval()
    return net

def get_test_subset(n=1000, batch=1000):
    loader = CIFAR10Loader(train=False, batch_size=batch, shuffle=False,
                           augment=False, device=DEVICE)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x); ys.append(y)
        if sum(v.size(0) for v in xs) >= n:
            break
    x = torch.cat(xs)[:n]; y = torch.cat(ys)[:n]
    return x, y

def get_train_stream(batch=128):
    return CIFAR10Loader(train=True, batch_size=batch, shuffle=True,
                         augment=False, device=DEVICE)

# --- patch ops ---
def apply_patch(x_norm, patch_raw, top=0, left=0):
    """Paste raw-[0,1] patch into normalized images. Differentiable w.r.t. patch."""
    mean, std = get_stats()
    p = patch_raw.clamp(0, 1)
    p_norm = (p - mean) / std  # 1x3xpxp broadcast over batch
    out = x_norm.clone()
    h, w = p.shape[-2:]
    out[:, :, top:top+h, left:left+w] = p_norm
    return out

@torch.no_grad()
def clean_correct_mask(net, x, y):
    return net(x).argmax(1) == y

def untargeted_asr(net, x, y, patch_raw, top=0, left=0, batch=500):
    """P(patched wrong | clean correct), fixed corner location."""
    net.eval()
    cm, pm = [], []
    for i in range(0, len(x), batch):
        xb, yb = x[i:i+batch], y[i:i+batch]
        cm.append(clean_correct_mask(net, xb, yb))
        pm.append(net(apply_patch(xb, patch_raw, top, left)).argmax(1) == yb)
    cm = torch.cat(cm); pm = torch.cat(pm)
    denom = cm.sum().item()
    if denom == 0:
        return 0.0, 0, len(x)
    asr = ((cm & ~pm).sum().item()) / denom
    return asr, denom, len(x)

def targeted_asr(net, x, y, patch_raw, target, top=0, left=0, batch=500):
    """P(patched == target | clean correct AND clean != target)."""
    net.eval()
    cm, pred = [], []
    for i in range(0, len(x), batch):
        xb, yb = x[i:i+batch], y[i:i+batch]
        cm.append(clean_correct_mask(net, xb, yb))
        pred.append(net(apply_patch(xb, patch_raw, top, left)).argmax(1))
    cm = torch.cat(cm); pred = torch.cat(pred)
    y_all = y
    eligible = cm & (y_all != target)
    denom = eligible.sum().item()
    if denom == 0:
        return 0.0, 0, len(x)
    asr = ((pred == target) & eligible).sum().item() / denom
    return asr, denom, len(x)

def train_untargeted_patch(net, size, steps=2000, batch=128, lr=0.05,
                            loc="random", seed=0, log_every=250):
    """Maximize CE(true label) i.e. minimize -CE. Brown et al. 2017 untargeted."""
    g = torch.Generator().manual_seed(seed)
    patch = torch.rand(1, 3, size, size, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([patch], lr=lr)
    stream = get_train_stream(batch)
    it = None
    def batches():
        while True:
            for x, y in stream:
                yield x, y
    gen = batches()
    net.eval()
    for step in range(1, steps + 1):
        x, y = next(gen)
        if loc == "random":
            top = int(torch.randint(0, 32 - size + 1, (1,), generator=g).item())
            left = int(torch.randint(0, 32 - size + 1, (1,), generator=g).item())
        else:
            top, left = 0, 0
        out = net(apply_patch(x, patch, top, left))
        loss = -F.cross_entropy(out, y)  #gradient ascent on error
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            patch.clamp_(0, 1)
        if step % log_every == 0:
            print(f"  size {size} step {step}/{steps} negCE {loss.item():.4f}", flush=True)
    return patch.detach()

def train_targeted_patch(net, size, target, steps=2000, batch=128, lr=0.05,
                         loc="random", seed=0, log_every=500):
    """Maximize log P(target): minimize CE(target)."""
    g = torch.Generator().manual_seed(seed)
    patch = torch.rand(1, 3, size, size, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([patch], lr=lr)
    stream = get_train_stream(batch)
    gen = (b for _ in iter(int, 1) for b in stream)  # infinite
    net.eval()
    tgt = torch.empty(batch, dtype=torch.long, device=DEVICE).fill_(target)
    for step in range(1, steps + 1):
        x, _ = next(gen)
        cur = x.size(0)
        t = tgt[:cur] if cur != batch else tgt
        if loc == "random":
            top = int(torch.randint(0, 32 - size + 1, (1,), generator=g).item())
            left = int(torch.randint(0, 32 - size + 1, (1,), generator=g).item())
        else:
            top, left = 0, 0
        out = net(apply_patch(x, patch, top, left))
        loss = F.cross_entropy(out, t)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            patch.clamp_(0, 1)
        if step % log_every == 0:
            print(f"  size {size} tgt {target} step {step}/{steps} CE {loss.item():.4f}", flush=True)
    return patch.detach()

# --- drivers ---
def cmd_check():
    print("device:", DEVICE)
    net = load_source()
    x, y = get_test_subset(1000)
    with torch.no_grad():
        acc = (net(x).argmax(1) == y).float().mean().item()
    print(f"clean acc on fixed 1000-subset: {acc:.4f}")
    # zero-delta sanity: patch = mean-color => ~no change
    mean, _ = get_stats()
    patch = mean.repeat(1, 1, 5, 5) * 0 + 0.5  # raw mid-gray-ish
    asr, denom, n = untargeted_asr(net, x, y, patch.clamp(0, 1))
    print(f"sanity untargeted ASR (gray 5x5, corner): {asr:.4f} (denom {denom}/{n})")

def cmd_train_all(outdir, steps, seed):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    net = load_source()
    x, y = get_test_subset(1000)
    with torch.no_grad():
        clean_acc = (net(x).argmax(1) == y).float().mean().item()
    print(f"clean acc: {clean_acc:.4f}")
    rows = []
    for size in [3, 5, 7, 16]:
        t0 = time.time()
        patch = train_untargeted_patch(net, size, steps=steps, seed=seed)
        # eval at corner (0,0) AND center for the location-robustness note
        asr_corner, denom, n = untargeted_asr(net, x, y, patch, 0, 0)
        c = (32 - size) // 2
        asr_center, _, _ = untargeted_asr(net, x, y, patch, c, c)
        dt = time.time() - t0
        print(f"DONE size {size}: corner ASR {asr_corner:.4f} center ASR {asr_center:.4f} "
              f"(denom {denom}/{n}) [{dt:.0f}s]")
        torch.save(patch.cpu(), outdir / f"patch_u{size}.pt")
        rows.append({"size": size, "mode": "untargeted", "target": "",
                     "white_asr_corner": f"{asr_corner:.4f}",
                     "white_asr_center": f"{asr_center:.4f}",
                     "clean_denom": denom, "n": n,
                     "clean_acc": f"{clean_acc:.4f}", "seed": seed, "steps": steps})
        with open(outdir / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print("wrote", outdir / "results.csv")

def cmd_eval(patch_csv, target=None):
    net = load_source()
    x, y = get_test_subset(1000)
    p = torch.load(patch_csv, map_location=DEVICE)
    if target is None:
        asr, denom, n = untargeted_asr(net, x, y, p)
        print(f"untargeted ASR: {asr:.4f} (denom {denom}/{n})")
    else:
        asr, denom, n = targeted_asr(net, x, y, p, target)
        print(f"targeted ASR tgt={target}: {asr:.4f} (denom {denom}/{n})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "train-all", "eval"], required=True)
    ap.add_argument("--outdir", default="results/patches")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patch-csv", default="")
    ap.add_argument("--target", type=int, default=None)
    a = ap.parse_args()
    if a.mode == "check":
        cmd_check()
    elif a.mode == "train-all":
        cmd_train_all(a.outdir, a.steps, a.seed)
    elif a.mode == "eval":
        cmd_eval(a.patch_csv, a.target)
