"""Leaf/lesion segmentation + severity. Classical HSV method (no GPU needed);
also used as pseudo-labels to train the U-Net when no mask dataset is available."""
import cv2
import numpy as np
from scipy import ndimage as ndi


def classical_masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment leaf and lesion masks using HSV color thresholding + morphology."""
    bgr = cv2.resize(bgr, (256, 256))
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    healthy = (s > 70) & (v > 90) & (h >= 18) & (h <= 90)  # green + yellow tissue
    healthy = cv2.morphologyEx(healthy.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(healthy)
    if n < 2:
        return bgr, np.zeros((256, 256), bool), np.zeros((256, 256), bool)
    leaf = ndi.binary_fill_holes(lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    lesion = leaf & (((h < 22) & (s > 40)) | (v < 85))
    lesion = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    return bgr, leaf, lesion


def severity_from_masks(leaf: np.ndarray, lesion: np.ndarray) -> tuple[float, str]:
    """Compute affected leaf percentage and illustrative severity category."""
    pct = 100.0 * lesion.sum() / max(leaf.sum(), 1)
    # Illustrative project thresholds - calibrate per crop/disease before real use.
    return round(float(pct), 2), ("Low" if pct < 5 else "Moderate" if pct < 20 else "High")


def overlay(bgr: np.ndarray, lesion: np.ndarray) -> np.ndarray:
    """Highlight detected lesion regions on the leaf image."""
    out = bgr.copy()
    out[lesion] = (0.4 * out[lesion] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    cnts, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 255, 255), 1)
    return out


def estimate(bgr: np.ndarray, unet_predict=None) -> dict:
    """Estimate leaf area, lesion area, severity %, and visual overlay."""
    img, leaf, lesion = classical_masks(bgr)
    method = "classical_hsv"
    if unet_predict is not None:
        l2, d2 = unet_predict(img)
        if l2.sum() > 0:
            leaf, lesion = l2, d2 & l2
            method = "unet"
    pct, level = severity_from_masks(leaf, lesion)
    return {
        "severity_pct": pct,
        "severity_level": level,
        "leaf_pixels": int(leaf.sum()),
        "lesion_pixels": int(lesion.sum()),
        "segmentation_method": method,
        "overlay": overlay(img, lesion),
    }
