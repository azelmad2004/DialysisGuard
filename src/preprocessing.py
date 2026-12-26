import io
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000

def load_upload(name: str, data: bytes) -> np.ndarray:
    """Validate an upload and return an RGB uint8 array. Raises ValueError."""
    if Path(name).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Use a PNG, JPG or JPEG file.")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("The file must be between 1 byte and 10 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in {"PNG", "JPEG"}:
            raise ValueError("The file content is not PNG or JPEG.")
        if img.width * img.height > MAX_PIXELS or min(img.size) < 32:
            raise ValueError("Image sides must be at least 32 px, with at most 25 megapixels.")
        img.load()
    except ValueError:
        raise
    except Exception as e:
        raise ValueError("The image is damaged or unreadable.") from e
    img = ImageOps.exif_transpose(img)
    if img.mode.startswith("I"):  # 16-bit PNG
        a = np.asarray(img, dtype=np.float32)
        img = Image.fromarray((a / max(a.max(), 1) * 255).astype(np.uint8))
    return np.array(img.convert("RGB"))

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img

def preprocess(img, grayscale=True, max_side=512, clahe=0.0, denoise="None", normalize=False):
    out = to_gray(img) if grayscale else img.copy()
    scale = max_side / max(out.shape[:2])
    if scale < 1:
        h, w = out.shape[:2]
        out = cv2.resize(out, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    if normalize:
        out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
    if denoise == "Median":
        out = cv2.medianBlur(out, 5)
    elif denoise == "Gaussian":
        out = cv2.GaussianBlur(out, (5, 5), 0)
    elif denoise == "Non-local means":
        out = (cv2.fastNlMeansDenoising(out, None, 10) if out.ndim == 2
               else cv2.fastNlMeansDenoisingColored(out, None, 10, 10))
    if clahe > 0:
        c = cv2.createCLAHE(clipLimit=clahe, tileGridSize=(8, 8))
        if out.ndim == 2:
            out = c.apply(out)
        else:
            lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
            lab[..., 0] = c.apply(lab[..., 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out

def phantom(seed=0, size=256):
    """Synthetic speckled image with one dark ellipse, plus its mask. Not patient data."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((size, size), np.uint8)
    center = tuple(int(v) for v in rng.integers(size * 2 // 5, size * 3 // 5, 2))
    axes = (int(rng.integers(size // 8, size // 5)), int(rng.integers(size // 10, size // 7)))
    cv2.ellipse(mask, center, axes, float(rng.integers(0, 180)), 0, 360, 255, -1)
    base = np.where(mask > 0, 30.0, 120.0)
    noisy = base * rng.gamma(12, 1 / 12, base.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), mask
