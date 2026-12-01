"""Inference wrapper for trained U-Net leaf and lesion segmentation."""
from __future__ import annotations

import os
import cv2
import numpy as np
import torch

from models.segmentation.unet import UNet


class UNetPredictor:
    """Loads a trained U-Net checkpoint and predicts (leaf_mask, lesion_mask) booleans."""

    def __init__(self, path: str = "weights/unet.pt"):
        self.m = UNet()
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.m.load_state_dict(state)
        self.m.eval()

    def __call__(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        img = cv2.resize(bgr, (256, 256))
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None] / 255.0
        with torch.no_grad():
            probs = torch.sigmoid(self.m(x))[0].numpy()
        return probs[0] > 0.5, probs[1] > 0.5


def load_if_exists(path: str = "weights/unet.pt") -> UNetPredictor | None:
    """Load U-Net predictor if checkpoint exists, else return None."""
    return UNetPredictor(path) if os.path.exists(path) else None
