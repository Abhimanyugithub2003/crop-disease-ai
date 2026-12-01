"""Image preprocessing and quality checks for leaf photographs."""
from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def check_image_quality(bgr: np.ndarray) -> dict:
    """Assess image resolution, sharpness (Laplacian variance), and brightness."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    warnings: list[str] = []
    if min(h, w) < 96:
        warnings.append("Image resolution is very low; use a clearer close-up photo if possible.")
    if blur_score < 35.0:
        warnings.append("Image appears blurry; hold the camera steady for sharper leaf details.")
    if brightness < 35.0:
        warnings.append("Image is quite dark; capture the leaf in brighter natural light.")
    elif brightness > 235.0:
        warnings.append("Image is overexposed; avoid harsh direct glare on the leaf.")

    return {
        "ok": len(warnings) == 0,
        "warnings": warnings,
        "metrics": {
            "width": w,
            "height": h,
            "blur_score": round(blur_score, 1),
            "brightness": round(brightness, 1),
        },
    }


def preprocess_for_classifier(bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize BGR image to (1, 3, size, size) float32 array normalized with ImageNet stats."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(norm.transpose(2, 0, 1)[None])
