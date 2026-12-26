"""Classical baseline (not a trained model) and checkpoint-gated U-Net inference."""
from pathlib import Path
import cv2
import numpy as np
from .preprocessing import to_gray

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "checkpoints" / "unet.pt"

def baseline_mask(img, seed_xy, threshold=70):
    """Keep the dark connected region under the user's seed point. seed_xy is (x, y) in 0..1."""
    g = cv2.GaussianBlur(to_gray(img), (5, 5), 0)
    binary = (g <= threshold).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels = cv2.connectedComponents(binary)
    h, w = g.shape
    label = labels[int(seed_xy[1] * (h - 1)), int(seed_xy[0] * (w - 1))]
    return ((labels == label) & (label != 0)).astype(np.uint8) * 255

def load_model(path=CHECKPOINT):
    """Return (model, metadata), or (None, reason) if inference must stay disabled."""
    path = Path(path)
    if not path.is_file():
        return None, "No trained checkpoint"
    try:
        import torch
        from models.unet import UNet
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = UNet(base=ck["meta"]["base"])
        model.load_state_dict(ck["state"])
        return model.eval(), ck["meta"]
    except ImportError:
        return None, "PyTorch is not installed"
    except Exception as e:
        return None, f"Invalid checkpoint ({type(e).__name__})"

def unet_mask(model, meta, img):
    import torch
    g = to_gray(img)
    x = cv2.resize(g, (meta["size"],) * 2).astype(np.float32) / 255
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(x)[None, None]))[0, 0].numpy()
    return (cv2.resize(p, (g.shape[1], g.shape[0])) > 0.5).astype(np.uint8) * 255
