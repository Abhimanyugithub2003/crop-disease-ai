"""Transfer learning on a folder-per-class dataset (PlantVillage layout).
usage: python -m models.classification.train --data dataset/processed --epochs 8
expects dataset/processed/{train,val,test}/<class_name>/*.jpg (see prepare_data.py)"""
import argparse
import json
import os
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms as T

from models.classification.model import build

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "mobilenet_v3", "resnet50"])
    p.add_argument("--out", default="weights/classifier.pt")
    a = p.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    workers = 0 if os.name == "nt" else 2

    tr = T.Compose([
        T.RandomResizedCrop(224, (0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3),
        T.RandomRotation(25),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    ev = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

    ds = {k: datasets.ImageFolder(f"{a.data}/{k}", tr if k == "train" else ev) for k in ("train", "val", "test")}
    counts = torch.bincount(torch.tensor(ds["train"].targets)).float()
    sample_weights = (1.0 / counts.clamp(min=1.0))[ds["train"].targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(ds["train"]), replacement=True)
    dl = {
        "train": DataLoader(ds["train"], a.batch_size, sampler=sampler, num_workers=workers),
        "val": DataLoader(ds["val"], a.batch_size, shuffle=False, num_workers=workers),
        "test": DataLoader(ds["test"], a.batch_size, shuffle=False, num_workers=workers),
    }

    m = build(len(ds["train"].classes), arch=a.arch).to(dev)
    opt = torch.optim.AdamW(m.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, history = 0.0, []

    def run(split):
        m.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x, y in dl[split]:
                preds += m(x.to(dev)).argmax(1).cpu().tolist()
                targets += y.tolist()
        return preds, targets

    for ep in range(a.epochs):
        m.train()
        total_loss = 0.0
        for x, y in dl["train"]:
            loss = nn.functional.cross_entropy(m(x.to(dev)), y.to(dev), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        sched.step()
        preds, targets = run("val")
        acc = sum(pr == tg for pr, tg in zip(preds, targets)) / max(len(targets), 1)
        avg_loss = total_loss / max(len(dl["train"]), 1)
        history.append({"epoch": ep + 1, "train_loss": round(avg_loss, 4), "val_acc": round(acc, 4)})
        print(f"epoch {ep + 1}/{a.epochs}  loss={avg_loss:.4f}  val_acc={acc:.4f}")
        if acc >= best:
            best = acc
            torch.save({"state": m.state_dict(), "classes": ds["train"].classes, "arch": a.arch}, a.out)

    hist_path = os.path.join(os.path.dirname(a.out) or ".", "training_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    m.load_state_dict(torch.load(a.out, map_location=dev, weights_only=False)["state"])
    preds, targets = run("test")
    print(classification_report(targets, preds, target_names=ds["train"].classes, zero_division=0))
