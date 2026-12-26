import cv2
import numpy as np
import pytest
from src.evaluation import dice_iou, measure
from src.preprocessing import phantom
from src.segmentation import baseline_mask, load_model
from src.visualization import overlay

def test_baseline_and_measure():
    img, truth = phantom(3)
    mask = baseline_mask(img, (0.5, 0.5))
    assert dice_iou(mask, truth)[0] > 0.85
    assert measure(mask)["Mask area (px²)"] > 0
    assert measure(np.zeros_like(mask)) == {}

def test_overlay_changes_only_near_mask():
    img, mask = phantom(1)
    out = overlay(img, mask)
    assert out.shape == (256, 256, 3) and out[0, 0, 0] == img[0, 0]

def test_missing_and_bad_checkpoint(tmp_path):
    assert load_model(tmp_path / "none.pt")[0] is None
    (tmp_path / "bad.pt").write_bytes(b"bad")
    assert load_model(tmp_path / "bad.pt")[0] is None

def test_missing_dataset(tmp_path):
    pytest.importorskip("torch")
    from src.dataset import find_pairs
    with pytest.raises(FileNotFoundError):
        find_pairs(tmp_path)

def test_train_save_load_smoke(tmp_path):
    pytest.importorskip("torch")
    from scripts.train import train
    (tmp_path / "images").mkdir(); (tmp_path / "masks").mkdir()
    for i in range(4):
        img, mask = phantom(i, 64)
        cv2.imwrite(str(tmp_path / f"images/p{i}_0.png"), img)
        cv2.imwrite(str(tmp_path / f"masks/p{i}_0.png"), mask)
    out = tmp_path / "m.pt"
    train(tmp_path, out, "synthetic smoke test", epochs=1, size=64, base=4)
    model, meta = load_model(out)
    assert model is not None and meta["dataset"] == "synthetic smoke test"
