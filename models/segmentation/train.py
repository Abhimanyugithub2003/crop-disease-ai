"""Train U-Net. With no mask dataset, masks come from the classical HSV method
(weak supervision). Swap in real annotations for better results.
usage: python -m models.segmentation.train --data dataset/processed/train --epochs 15"""
import argparse
import glob
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from models.segmentation.unet import UNet
from models.severity.estimate import classical_masks


class SegDS(Dataset):
    def __init__(self, root: str):
        self.f = sorted(glob.glob(f"{root}/**/*.*", recursive=True))

    def __len__(self) -> int:
        return len(self.f)

    def __getitem__(self, i: int):
        img, leaf, les = classical_masks(cv2.imread(self.f[i]))
        x = torch.tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        y = torch.tensor(np.stack([leaf, les])).float()
        if np.random.rand() < 0.5:
            x, y = x.flip(2), y.flip(2)
        return x, y


def dice_loss(p: torch.Tensor, y: torch.Tensor, e: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(p)
    inter = (p * y).sum((2, 3))
    return 1.0 - ((2.0 * inter + e) / (p.sum((2, 3)) + y.sum((2, 3)) + e)).mean()


def seg_metrics(logits: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """Compute batch mean IoU and Dice score."""
    pred = (torch.sigmoid(logits) > 0.5).float()
    inter = (pred * target).sum((2, 3))
    union = ((pred + target) > 0).float().sum((2, 3))
    iou = ((inter + 1e-6) / (union + 1e-6)).mean().item()
    dice = ((2.0 * inter + 1e-6) / (pred.sum((2, 3)) + target.sum((2, 3)) + 1e-6)).mean().item()
    return iou, dice


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default="weights/unet.pt")
    a = p.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    workers = 0 if os.name == "nt" else 2
    dl = DataLoader(SegDS(a.data), batch_size=a.batch_size, shuffle=True, num_workers=workers)
    m = UNet().to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    bce = nn.BCEWithLogitsLoss()

    for ep in range(a.epochs):
        tot, tot_iou, tot_dice = 0.0, 0.0, 0.0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            pred = m(x)
            loss = bce(pred, y) + dice_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            iou, dice = seg_metrics(pred.detach(), y)
            tot_iou += iou
            tot_dice += dice
        n = max(len(dl), 1)
        print(f"epoch {ep + 1}/{a.epochs}  loss={tot / n:.4f}  IoU={tot_iou / n:.4f}  Dice={tot_dice / n:.4f}")
        torch.save(m.state_dict(), a.out)
