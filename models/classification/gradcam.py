"""Grad-CAM visual explanation for leaf disease classification."""
from __future__ import annotations

import cv2
import numpy as np
import torch


class GradCAM:
    """Compute Grad-CAM heatmaps for a PyTorch CNN classifier."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self.layer = layer
        self._activations = None
        self._gradients = None

    def generate(self, x: torch.Tensor, orig_bgr: np.ndarray, class_idx: int | None = None) -> np.ndarray:
        """Return a BGR overlay highlighting regions driving the predicted class."""
        h_act = self.layer.register_forward_hook(self._save_activation)
        h_grad = self.layer.register_full_backward_hook(self._save_gradient)
        try:
            self.model.zero_grad()
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[0, class_idx]
            score.backward()

            grads = self._gradients[0]        # (C, H, W)
            acts = self._activations[0]       # (C, H, W)
            weights = grads.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * acts).sum(dim=0)).detach().cpu().numpy()
            if cam.max() > 0:
                cam = cam / cam.max()

            h, w = orig_bgr.shape[:2]
            cam_resized = cv2.resize(cam, (w, h))
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            return cv2.addWeighted(orig_bgr, 0.55, heatmap, 0.45, 0)
        finally:
            h_act.remove()
            h_grad.remove()

    def _save_activation(self, _module, _inp, out):
        self._activations = out

    def _save_gradient(self, _module, _grad_in, grad_out):
        self._gradients = grad_out[0]
