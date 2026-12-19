# Region-targeted certification for deepfake triage (MTAP-D-26-06072)

Code and per-image outputs for "How Many Labels Does a Deepfake Detector Need on a New Generator? Region-Targeted Certification for Multimedia Forensic Triage".

Archived at Zenodo: https://doi.org/10.5281/zenodo.25404217 (v1 = first submission; v2 = revision with Section 5.7).

- `code/prepare_sets.py`, `extract_and_score.py`, `train_probe.py`: data sets, features, detector scores (ResNet-50, EfficientNet-B0, CLIP ViT-L/14 probe).
- `code/budget_v2.py`: source rules, Cert-Bonf, Cert-LTT, Adapt+LTT (20 splits x 100 draws).
- `code/budget_v3.py`: region-targeted certification (RTC-src, RTC-q20, RTC-q40) and the ESS diagnostic.
- `code/rev_analysis.py`: revision analyses from per-image scores (proposal quality, random vs stratified split).
- `code/rev_hpc.py`: revision analyses that need features (feature-distance baseline, adaptation-fraction sweep).
- `results/per_image_*.csv.gz` (gzip-compressed CSV): split, label, fake-probability and image path for every image and detector (`A_cal`, `A_train`, `B*`, `C*`, `D*`, `E*`; `C2` is the 4000-image set called C in the paper).
- `results/q_diagnostics.csv`, `split_compare.csv`, `rev_ood_splits.csv`, `rev_split_sweep.csv`, `shift_diag.csv`: tables behind Section 5.6 and the diagnostic.

Run the scripts with `--out <dir>` where `<dir>` holds `per_image_*.csv.gz` (gzip-compressed CSV) (and `feats/<model>/*.npz` for the feature-based parts). Source datasets are not redistributed; see the paper for their links. Python 3.12, numpy, pandas, scipy, scikit-learn.
License: MIT (code); results are released under CC BY 4.0.


## Revision (v2): WebP/AVIF conditions and a DINOv2 probe (Section 5.7, Table 8)
- `code/rev2/make_codecs.py`: re-encodes the harmonised images of B, C (stored as `C2`), D and E as WebP (quality 75) and AVIF (quality 50).
- `code/rev2/extract_rev2.py`, `train_probe_dino.py`: features for the new conditions and the DINOv2 ViT-L/14 linear probe (lambda = 10).
- `code/rev2/append_per_image.py`: appends the per-image scores of the new conditions to `per_image_*.csv`, plus `per_image_dinov2.csv`.
- `code/rev2/rev2_analysis.py`, `run_rev2.sbatch`: certification rules on the new conditions and the fourth detector (Slurm job used on the authors' cluster).
- `results/rev2/rev2_summary.csv`, `rev2_diag.csv`, `summary_dino.json`: tables behind Table 8 and the text of Section 5.7.
- `results/per_image_dinov2.csv.gz`: per-image scores of the DINOv2 probe on all conditions. The WebP/AVIF rows of the three other detectors were appended to the authors' local `per_image_*.csv` and are not repeated in this repository (the repository's `per_image_*.csv` files are those of v1); `code/rev2/append_per_image.py` regenerates them from the extracted features.
