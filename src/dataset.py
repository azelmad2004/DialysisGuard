"""Pairs: root/images/<patient>_<id>.png and root/masks/<same name>."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

def find_pairs(root):
    root = Path(root)
    images = sorted((root / "images").glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No PNG images in {root / 'images'}. See data/README.md.")
    pairs = [(p, root / "masks" / p.name) for p in images]
    missing = [m.name for _, m in pairs if not m.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing masks: {missing[:5]}")
    return pairs

def split_by_patient(pairs, val=0.2, seed=0):
    ids = sorted({p.stem.split("_")[0] for p, _ in pairs})
    if len(ids) < 2:
        raise ValueError("Need at least 2 patients for a patient-level split.")
    np.random.default_rng(seed).shuffle(ids)
    held = set(ids[:max(1, round(len(ids) * val))])
    return ([x for x in pairs if x[0].stem.split("_")[0] not in held],
            [x for x in pairs if x[0].stem.split("_")[0] in held])

class PairDataset(Dataset):
    def __init__(self, pairs, size=256):
        self.pairs, self.size = pairs, size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        x, y = (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in self.pairs[i])
        x = cv2.resize(x, (self.size,) * 2)
        y = cv2.resize(y, (self.size,) * 2, interpolation=cv2.INTER_NEAREST)
        return (torch.from_numpy(x).float()[None] / 255, torch.from_numpy(y > 127).float()[None])
