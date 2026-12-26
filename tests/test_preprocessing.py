import io
import pytest
from PIL import Image
from src.preprocessing import load_upload, phantom, preprocess

def png():
    b = io.BytesIO(); Image.new("RGB", (100, 80)).save(b, "PNG"); return b.getvalue()

def test_valid_upload():
    assert load_upload("a.PNG", png()).shape == (80, 100, 3)

@pytest.mark.parametrize("name,data", [("a.gif", png()), ("a.png", b"junk"), ("a.png", b""),
                                       ("a.png", b"0" * (10 * 1024 * 1024 + 1))])
def test_bad_upload(name, data):
    with pytest.raises(ValueError):
        load_upload(name, data)

@pytest.mark.parametrize("method", ["None", "Median", "Gaussian", "Non-local means"])
@pytest.mark.parametrize("gray", [True, False])
def test_preprocess(method, gray):
    rgb = load_upload("a.png", png())
    out = preprocess(rgb, grayscale=gray, max_side=50, clahe=2.0, denoise=method, normalize=True)
    assert out.shape[:2] == (40, 50) and out.ndim == (2 if gray else 3)
