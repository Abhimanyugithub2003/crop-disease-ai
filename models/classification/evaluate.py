"""Evaluate a trained classifier on any ImageFolder split (e.g. PlantVillage test or PlantDoc).
usage: python -m models.classification.evaluate --data dataset/processed/test --weights weights/classifier.pt"""
import argparse
import os
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T

from models.classification.model import build

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--weights", default="weights/classifier.pt")
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()

    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    arch = ck.get("arch", "efficientnet_b0")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    m = build(len(classes), pretrained=False, arch=arch).to(dev)
    m.load_state_dict(ck["state"])
    m.eval()

    ev = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
    ds = datasets.ImageFolder(a.data, ev)
    dl = DataLoader(ds, a.batch_size, shuffle=False, num_workers=0 if os.name == "nt" else 2)

    preds, targets = [], []
    with torch.no_grad():
        for x, y in dl:
            preds += m(x.to(dev)).argmax(1).cpu().tolist()
            targets += y.tolist()

    print(f"Accuracy : {accuracy_score(targets, preds):.4f}")
    print(f"Precision: {precision_score(targets, preds, average='weighted', zero_division=0):.4f}")
    print(f"Recall   : {recall_score(targets, preds, average='weighted', zero_division=0):.4f}")
    print(f"F1-score : {f1_score(targets, preds, average='weighted', zero_division=0):.4f}")
    print(classification_report(targets, preds, target_names=ds.classes, zero_division=0))
