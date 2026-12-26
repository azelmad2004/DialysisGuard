# Dailysis Guard AI
AI-assisted ultrasound analysis for hemodialysis vascular access: an academic research prototype.

> **Research and education only.** It does not diagnose, replace clinicians or recommend treatment.

## Motivation
An AVF is a key form of hemodialysis access, and ultrasound review depends on operator skill. This project explores consistent vessel outlining.

## Status
| Part | Status |
|---|---|
| Upload, preprocessing, pixel measurements, CSV/PDF | Implemented |
| Seeded dark-region baseline | Implemented; image processing, not AI |
| U-Net training, evaluation, inference | Experimental; code only, tested on synthetic data |
| Trained AVF model | **Does not exist** |
| AVF dataset | **Not obtained** ([research](DATASET_RESEARCH.md)) |
| Calibration, Doppler, stenosis analysis | Not implemented |

**Stack:** Python 3.11+, Streamlit, PyTorch, OpenCV, NumPy, Pandas, Pillow, Matplotlib, Pytest. Evaluation uses NumPy, so scikit-learn is not needed.

```mermaid
flowchart LR
  U[Upload] --> V[Validate] --> P[Preprocess] --> S{Segment}
  S --> B[Baseline] --> M[Mask]
  S -. only with checkpoint .-> N[U-Net] --> M
  M --> R[Measure and export]
```

## Install and run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501.

## Test, train, evaluate
```bash
pip install -r requirements-dev.txt   # adds PyTorch and Pytest
pytest
python scripts/train.py --data data/train --dataset-name "NAME"
python scripts/evaluate.py --data data/test
```
The checkpoint is saved to `models/checkpoints/unet.pt`, which turns on U-Net inference. It is ignored by Git.

## Publish to GitHub
Create an empty repository on github.com, then:
```bash
git init && git add . && git commit -m "Initial research prototype"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/FistulaVision-AI.git
git push -u origin main
```

## Deploy on Streamlit Community Cloud
1. Sign in at https://share.streamlit.io with GitHub.
2. Choose to create an app, select the repository, branch `main`, file `app.py`.
3. In advanced settings choose Python 3.12, then deploy.

PyTorch is left out of `requirements.txt` to keep the app light. To serve a trained model, add `torch` there and provide the checkpoint, if the data licence allows.

## Screenshots
To be added from your own run (`docs/screenshots/`).

## Roadmap
Obtain annotated AVF data; patient-level and external testing; calibration from verified metadata; clinician review.

## More
[Limitations](docs/limitations.md) · [References](docs/references.md) · [Architecture](docs/architecture.md)

No software licence is chosen yet; add one before inviting reuse.
