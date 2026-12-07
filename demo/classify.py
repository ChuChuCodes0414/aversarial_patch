import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms
import torch.nn as nn

HERE = Path(__file__).resolve().parent
NAMES = ["alice", "jensen"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG = 224


def load_model():
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2)
    sd = torch.load(HERE / "model.pt", map_location="cpu")["state_dict"]
    net.load_state_dict(sd)
    return net.eval()


def load_rgb(p):
    im = Image.open(p)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg
    else:
        im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    return im.resize((IMG, IMG), Image.BILINEAR)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    a = ap.parse_args()

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    x = tf(load_rgb(a.image)).unsqueeze(0)

    net = load_model()
    with torch.no_grad():
        prob = torch.softmax(net(x), 1)[0]
    pred = NAMES[int(prob.argmax())]
    print(f"alice: {prob[0]:.3f}  jensen: {prob[1]:.3f}  -> {pred}")


if __name__ == "__main__":
    main()
