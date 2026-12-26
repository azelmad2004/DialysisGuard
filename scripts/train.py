import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from models.unet import UNet
from src.dataset import PairDataset, find_pairs, split_by_patient

def loss_fn(logits, y):
    p = torch.sigmoid(logits)
    dice = (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, y) + 1 - dice.mean()

def train(data, out, dataset_name, epochs=30, size=256, base=16, batch=4):
    torch.manual_seed(0)
    tr, va = split_by_patient(find_pairs(data))
    model = UNet(base)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    best = -1.0
    for e in range(epochs):
        model.train()
        for x, y in DataLoader(PairDataset(tr, size), batch, shuffle=True):
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        model.eval()
        scores = []
        with torch.no_grad():
            for x, y in DataLoader(PairDataset(va, size)):
                p = model(x) > 0
                scores.append(float((2 * (p * y).sum() + 1e-6) / (p.sum() + y.sum() + 1e-6)))
        score = sum(scores) / len(scores)
        print(f"epoch {e + 1}: val dice {score:.3f}")
        if score > best:
            best = score
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": model.state_dict(), "meta": {
                "base": base, "size": size, "dataset": dataset_name, "val_dice": score}}, out)
    return best

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--dataset-name", required=True)
    a.add_argument("--out", default="models/checkpoints/unet.pt")
    a.add_argument("--epochs", type=int, default=30)
    n = a.parse_args()
    train(n.data, n.out, n.dataset_name, n.epochs)
