import cv2
import numpy as np
from .preprocessing import to_gray

def dice_iou(pred, truth):
    p, t = pred > 0, truth > 0
    inter, union = (p & t).sum(), (p | t).sum()
    if union == 0:
        return 1.0, 1.0
    return float(2 * inter / (p.sum() + t.sum())), float(inter / union)

def quality(img):
    g = to_gray(img)
    return {"Mean intensity (0-255)": float(g.mean()),
            "Contrast, SD of intensity": float(g.std()),
            "Sharpness, Laplacian variance": float(cv2.Laplacian(g, cv2.CV_64F).var()),
            "Saturated pixels (%)": float(((g <= 2) | (g >= 253)).mean() * 100)}

def measure(mask):
    """Pixel-only geometry of the mask."""
    m = (mask > 0).astype(np.uint8)
    area = int(m.sum())
    if not area:
        return {}
    dist = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return {"Mask area (px²)": area,
            "Image covered (%)": area / m.size * 100,
            "Equivalent circle diameter (px)": float(2 * np.sqrt(area / np.pi)),
            "Largest inscribed circle diameter, approx. (px)": float(2 * dist.max()),
            "Regions": len(contours),
            "Touches image border": bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())}
