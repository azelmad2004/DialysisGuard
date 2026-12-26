# FistulaVision AI project report

**Question.** Can a transparent software pipeline support vessel outlining in AVF ultrasound images?

**Method.** Upload validation, OpenCV preprocessing, a seeded threshold baseline, pixel measurements, CSV/PDF export, and a U-Net pipeline (BCE + Dice loss, patient-level split, Dice and IoU).

**Results.** Software tests pass on synthetic data. There are **no results on real AVF images** and no accuracy claim.

**Data.** See DATASET_RESEARCH.md.

**Next.** Obtain annotated data, compare baseline and U-Net on a held-out set of unseen patients, report per-patient Dice and IoU with spread, and study failures with a clinician.
