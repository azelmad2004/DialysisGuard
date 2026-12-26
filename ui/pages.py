from datetime import datetime, timezone
from pathlib import Path
import cv2
import pandas as pd
import streamlit as st
from src.evaluation import measure, quality
from src.preprocessing import load_upload, phantom, preprocess
from src.segmentation import baseline_mask, load_model, unet_mask
from src.visualization import DISCLAIMER, csv_report, overlay, pdf_report

ROOT = Path(__file__).resolve().parents[1]

def home():
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.title("FistulaVision AI")
        st.subheader("AI-assisted ultrasound analysis for hemodialysis vascular access")
        st.write("An arteriovenous fistula (AVF) is a surgical connection between an artery and a vein "
                 "that gives hemodialysis access to the bloodstream. Ultrasound is used to follow it, "
                 "but reading it takes skill. This project studies whether software can help outline "
                 "the vessel consistently.")
    with b:
        img, mask = phantom(3)
        st.image(overlay(img, mask), caption="Synthetic test image with its known outline. Not a patient scan.",
                 use_container_width=True)
    st.warning(DISCLAIMER)
    st.header("Research objectives")
    st.markdown("- Build a transparent, reproducible ultrasound processing pipeline.\n"
                "- Compare a classical baseline with a U-Net once annotated AVF images are available.\n"
                "- Report only measurements that the image can support.")
    st.header("How it works")
    st.markdown("1. **Workspace:** upload and preprocess an image.\n"
                "2. **Segmentation:** choose a point inside a dark region to outline it.\n"
                "3. **Results:** review pixel measurements and export a report.")
    st.header("Technology")
    st.write("Python, Streamlit, OpenCV, NumPy, Pandas, Pillow, Matplotlib, PyTorch and Pytest. Runs on CPU.")

def workspace():
    st.title("Image workspace")
    st.caption("Remove names, IDs and dates burned into images before uploading. The app does not verify "
               "that an image is ultrasound or shows a fistula.")
    up = st.file_uploader("Ultrasound image (PNG or JPEG, up to 10 MB)", type=["png", "jpg", "jpeg"])
    s = st.session_state
    if up is not None:
        try:
            s.image, s.source = load_upload(up.name, up.getvalue()), "User upload"
        except ValueError as e:
            s.pop("image", None)
            s.pop("processed", None)
            st.error(str(e))
            return
    elif st.button("Use synthetic demo image"):
        s.image, s.source = phantom(3)[0], "Synthetic phantom"
    if "image" not in s:
        st.info("Upload an image or use the synthetic demo to begin.")
        return
    c = st.columns(3)
    opts = dict(grayscale=c[0].checkbox("Grayscale", True),
                normalize=c[0].checkbox("Normalize intensity range"),
                max_side=c[1].select_slider("Longest side (px)", [256, 384, 512, 768, 1024], 512),
                clahe=c[1].slider("Contrast enhancement (CLAHE)", 0.0, 5.0, 0.0, 0.5),
                denoise=c[2].selectbox("Noise reduction", ["None", "Median", "Gaussian", "Non-local means"]))
    s.processed, s.options = preprocess(s.image, **opts), opts
    a, b = st.columns(2)
    a.image(s.image, caption=f"Original, {s.image.shape[1]} × {s.image.shape[0]} px", use_container_width=True)
    b.image(s.processed, caption=f"Processed, {s.processed.shape[1]} × {s.processed.shape[0]} px",
            use_container_width=True)

def segmentation():
    st.title("Segmentation laboratory")
    s = st.session_state
    if "processed" not in s:
        st.info("Load an image in the Image workspace first.")
        return
    model, meta = load_model()
    methods = ["Classical baseline"] + (["Trained U-Net"] if model is not None else [])
    method = st.radio("Method", methods, horizontal=True)
    if model is None:
        st.caption(f"U-Net inference is off: {meta}.")
    if method == "Classical baseline":
        st.warning("Image processing, not a trained medical AI model. It outlines any dark region, "
                   "including shadows and artefacts.")
        t = st.slider("Darkness threshold", 1, 254, 70)
        x = st.slider("Seed point, left to right", 0.0, 1.0, 0.5)
        y = st.slider("Seed point, top to bottom", 0.0, 1.0, 0.5)
        mask = baseline_mask(s.processed, (x, y), t)
        name, params = "Threshold and connected region (not trained)", f"threshold={t}, seed=({x:.2f}, {y:.2f})"
    else:
        mask = unet_mask(model, meta, s.processed)
        name = f"U-Net, trained on {meta['dataset']} (experimental)"
        params = f"validation Dice={meta['val_dice']:.3f}, not a clinical validation"
    h, w = s.image.shape[:2]
    s.result = dict(mask=cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST),
                    model=name, params=params, processed=s.processed, original=s.image)
    shown = overlay(s.processed, mask)
    if method == "Classical baseline":
        ph, pw = mask.shape
        cv2.drawMarker(shown, (int(x * (pw - 1)), int(y * (ph - 1))), (255, 170, 0), cv2.MARKER_CROSS, 14, 2)
    a, b = st.columns(2)
    a.image(mask, caption="Binary mask", use_container_width=True)
    b.image(shown, caption="Overlay", use_container_width=True)
    if not mask.any():
        st.info("Nothing selected. Move the seed point into a dark region or raise the threshold.")

def results():
    st.title("Results")
    r = st.session_state.get("result")
    if not r or r["original"] is not st.session_state.get("image") or r["processed"] is not st.session_state.get("processed"):
        st.info("Run the Segmentation laboratory for the current image first.")
        return
    images = {"Original": r["original"], "Processed": r["processed"], "Mask": r["mask"],
              "Overlay": overlay(r["original"], r["mask"])}
    for col, (title, im) in zip(st.columns(4), images.items()):
        col.image(im, caption=title, use_container_width=True)
    m = measure(r["mask"])
    values = {**m, **quality(r["original"])}
    info = {"Created (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "Source": st.session_state.source, "Method": r["model"], "Settings": r["params"],
            "Preprocessing": ", ".join(f"{k}={v}" for k, v in st.session_state.options.items()),
            "Calibration": "None; original-image pixels only"}
    if not m:
        st.info("The mask is empty, so there are no vessel measurements.")
    st.table(pd.DataFrame({"Value": {k: f"{v:.2f}" if isinstance(v, float) else str(v)
                                     for k, v in {**info, **values}.items()}}))
    st.caption("A single image cannot establish stenosis. " + DISCLAIMER)
    a, b = st.columns(2)
    a.download_button("Download CSV", csv_report(info, values), "fistulavision_report.csv", "text/csv")
    b.download_button("Download PDF", pdf_report(info, values, images), "fistulavision_report.pdf",
                      "application/pdf")

def about():
    st.title("About and research")
    for f in ["docs/background.md", "docs/references.md", "DATASET_RESEARCH.md", "docs/limitations.md"]:
        with st.expander(f.split("/")[-1][:-3].replace("_", " ").capitalize(), expanded=f.endswith("background.md")):
            st.markdown((ROOT / f).read_text(encoding="utf-8"))
