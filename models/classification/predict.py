"""Inference wrapper for trained crop disease classifier with Grad-CAM support."""
from __future__ import annotations

import os
import cv2
import numpy as np
import torch

from models.classification.gradcam import GradCAM
from models.classification.model import build, target_layer
from models.preprocessing import preprocess_for_classifier


class Classifier:
    """Loads a trained classifier checkpoint and runs top-k prediction + Grad-CAM."""

    def __init__(self, path: str = "weights/classifier.pt"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.classes: list[str] = ck["classes"]
        self.arch: str = ck.get("arch", "efficientnet_b0")
        self.m = build(len(self.classes), pretrained=False, arch=self.arch)
        self.m.load_state_dict(ck["state"])
        self.m.eval()
        self.cam = GradCAM(self.m, target_layer(self.m, self.arch))

    def predict(self, bgr: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        """Return top-k (class_name, probability) predictions for a BGR leaf image."""
        x = torch.from_numpy(preprocess_for_classifier(bgr))
        with torch.no_grad():
            probs = torch.softmax(self.m(x), dim=1)[0]
        k = min(k, len(self.classes))
        vals, idxs = probs.topk(k)
        return [(self.classes[int(j)], float(s)) for s, j in zip(vals, idxs)]

    def predict_with_gradcam(self, bgr: np.ndarray, k: int = 3) -> tuple[list[tuple[str, float]], np.ndarray]:
        """Return top-k predictions and a 256x256 Grad-CAM heatmap overlay."""
        top = self.predict(bgr, k=k)
        x = torch.from_numpy(preprocess_for_classifier(bgr)).requires_grad_(True)
        top_idx = self.classes.index(top[0][0])
        resized = cv2.resize(bgr, (256, 256))
        overlay = self.cam.generate(x, resized, class_idx=top_idx)
        return top, overlay


def load_if_exists(path: str = "weights/classifier.pt") -> Classifier | None:
    """Load classifier if checkpoint exists, else return None."""
    return Classifier(path) if os.path.exists(path) else None
