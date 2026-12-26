"""Run on a held-out test set that was never used for training or checkpoint selection."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import pandas as pd
from src.dataset import find_pairs
from src.evaluation import dice_iou
from src.segmentation import load_model, unet_mask

a = argparse.ArgumentParser()
a.add_argument("--data", required=True)
a.add_argument("--checkpoint", default="models/checkpoints/unet.pt")
n = a.parse_args()
model, meta = load_model(n.checkpoint)
if model is None:
    sys.exit(meta)
rows = []
for img, mask in find_pairs(n.data):
    pred = unet_mask(model, meta, cv2.imread(str(img), 0))
    rows.append((img.name, *dice_iou(pred, cv2.imread(str(mask), 0) > 127)))
df = pd.DataFrame(rows, columns=["image", "dice", "iou"])
print(df.to_string(index=False))
print(df[["dice", "iou"]].agg(["mean", "std"]))
