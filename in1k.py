"""Shared helpers for ImageNet (Imagenette data) patch experiments."""
import json
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224
# Proportional to the CIFAR sweep (3, 5, 7, 16 on 32px).
SIZES = (21, 35, 49, 112)
SEEDS = (42, 43)
# (short name, synset, ImageNet-1K index), alphabetical by synset (ImageFolder order).
TARGETS = (
    ("tench", "n01440764", 0),
    ("springer", "n02102040", 217),
    ("cassette", "n02979186", 482),
    ("chainsaw", "n03000684", 491),
    ("church", "n03028079", 497),
    ("horn", "n03394916", 566),
    ("garbage", "n03417042", 569),
    ("gaspump", "n03425413", 571),
    ("golfball", "n03445777", 574),
    ("parachute", "n03888257", 701),
)
CLASS_INDEX_URLS = (
    "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json",
    "https://raw.githubusercontent.com/raghakot/keras-vis/master/resources/imagenet_class_index.json",
)

DEFAULT_DATA_DIR = "/home/mathe/ECE662/dinov3-mixed-precision/data/imagenette2-320"


def ensure_class_index(path="data/imagenet_class_index.json"):
    """Fetch the synset -> 1K-index mapping if missing; verify our 10 classes."""
    path = Path(path)
    if not path.exists():
        for url in CLASS_INDEX_URLS:
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    mapping = json.load(response)
                break
            except Exception:
                continue
        else:
            raise RuntimeError("Could not download imagenet_class_index.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(mapping))
    else:
        mapping = json.loads(path.read_text())
    reverse = {wnid: int(index) for index, (wnid, _) in mapping.items()}
    for _, wnid, index in TARGETS:
        if reverse.get(wnid) != index:
            raise ValueError(f"Mapping mismatch for {wnid}")
    return mapping


def target_index(value):
    """Accept a 0-9 Imagenette class number or short name; return (number, 1K index)."""
    try:
        number = int(value)
    except ValueError:
        lowered = value.lower()
        for i, (name, _, index) in enumerate(TARGETS):
            if name == lowered:
                return i, index
        raise ValueError(f"target must be 0-9 or one of {', '.join(t[0] for t in TARGETS)}")
    if not 0 <= number <= 9:
        raise ValueError("target number must be 0-9")
    return number, TARGETS[number][2]


def make_loaders(data_dir, batch_size, workers, device):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
    ])
    train = datasets.ImageFolder(str(Path(data_dir) / "train"), transform=transform)
    val = datasets.ImageFolder(str(Path(data_dir) / "val"), transform=transform)
    synsets = sorted(t[1] for t in TARGETS)
    for split in ("train", "val"):
        names = sorted(d.name for d in (Path(data_dir) / split).iterdir())
        if names != synsets:
            raise ValueError(f"Unexpected {split} classes in {data_dir}")
    # ImageFolder labels are 0-9 folder indices; remap to ImageNet-1K indices
    # so they compare directly against the 1000-way model outputs.
    syn_to_1k = {wnid: index for _, wnid, index in TARGETS}
    for dataset in (train, val):
        folder_to_1k = [syn_to_1k[name] for name, _ in
                        sorted(dataset.class_to_idx.items(), key=lambda item: item[1])]
        dataset.samples = [(path, folder_to_1k[label]) for path, label in dataset.samples]
        dataset.targets = [label for _, label in dataset.samples]
    options = dict(batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda")
    # Validation and final test share the val split; the saved patch is always
    # the final epoch, so no model selection leaks from it.
    return train, val, DataLoader(train, shuffle=True, **options), \
        DataLoader(val, shuffle=False, **options)


def load_model(arch, device):
    import torchvision
    model = torchvision.models.get_model(arch, weights="DEFAULT").to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def locations(batch, size, device, generator):
    limit = IMAGE_SIZE - size + 1
    return torch.randint(0, limit, (batch, 2), device=device, generator=generator)
