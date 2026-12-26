# Dataset research (checked 26 December 2026)

**Result: no openly downloadable AVF ultrasound images with segmentation masks were found in these four sources. No AVF model has been trained.** This is not an exhaustive search.

| Source | Access | AVF ultrasound images | Masks | Clinical labels | Size | Licence | Use here |
|---|---|---|---|---|---|---|---|
| [AVF.SIM record](https://doi.org/10.5281/zenodo.5947158) | Restricted on Zenodo | Not verified. The record describes demographic, clinical and ultrasound data | None mentioned | Clinical data described; fields not verified | Not verified | Not verified | None until access is granted and contents inspected |
| [WuMRC/fistula](https://github.com/WuMRC/fistula) | Public repository | Contains DICOM, PNG and sample files; their content and provenance were not verified | None identified | None identified | Not a documented dataset | No licence file found, so no reuse permission is assumed | Reading only. No code or data copied |
| [RPA-UNet paper](https://doi.org/10.1016/j.bspc.2024.106453) | Abstract accessible | The study uses AVF ultrasound; no public download found | Segmentation study; masks not released as far as found | Not verified | Not verified | Publisher terms | Method reference only |
| [Open Kidney](https://rsingla.ca/kidneyUS/) ([project page](https://rsingla92.github.io/kidneyUS)) | Registration required | **No. Kidney B-mode images** | Expert polygon annotations (two sets) | View and kidney-type labels | 514 images reported in the paper | CC BY-NC-SA, non-commercial | Optional, separate pipeline experiments only. Not AVF training or testing |

## Next steps
1. Request access to the Zenodo record and ask whether it includes B-mode images.
2. Email the RPA-UNet authors about data sharing.
3. Or collect images with a clinical partner under ethics approval, with consent, de-identification and expert masks, split by patient.
