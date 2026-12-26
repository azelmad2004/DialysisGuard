import io
import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

DISCLAIMER = ("Research and educational prototype. Not a medical device. Values are image "
              "properties in pixels, not clinical findings, diagnoses or treatment advice.")

def overlay(img, mask, alpha=0.4):
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    on = mask > 0
    base[on] = ((1 - alpha) * base[on] + alpha * np.array([0, 200, 230])).astype(np.uint8)
    contours, _ = cv2.findContours(on.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, (0, 230, 255), 1)
    return base

def _rows(info, values):
    return pd.DataFrame([(k, f"{v:.2f}" if isinstance(v, float) else str(v))
                         for k, v in {**info, **values}.items()], columns=["Property", "Value"])

def csv_report(info, values):
    return _rows({"Notice": DISCLAIMER, **info}, values).to_csv(index=False).encode("utf-8-sig")

def pdf_report(info, values, images):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = Figure(figsize=(8.27, 11.69))
        fig.suptitle("FistulaVision AI: research report", fontsize=16, color="#0B2545")
        for i, (title, im) in enumerate(images.items()):
            ax = fig.add_subplot(3, 2, i + 1)
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        ax = fig.add_axes([0.08, 0.08, 0.84, 0.27])
        ax.axis("off")
        t = ax.table(cellText=_rows(info, values).values, loc="upper center", cellLoc="left")
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        fig.text(0.5, 0.03, DISCLAIMER, ha="center", fontsize=7, wrap=True)
        pdf.savefig(fig)
    return buf.getvalue()
