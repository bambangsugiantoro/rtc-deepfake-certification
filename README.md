# Region-targeted certification for deepfake triage (MTAP-D-26-06072)

Code and per-image outputs for "How Many Labels Does a Deepfake Detector Need on a New Generator? Region-Targeted Certification for Multimedia Forensic Triage".

Archived at Zenodo: https://doi.org/10.5281/zenodo.25404217 (v1).

- `code/prepare_sets.py`, `extract_and_score.py`, `train_probe.py`: data sets, features, detector scores (ResNet-50, EfficientNet-B0, CLIP ViT-L/14 probe).
- `code/budget_v2.py`: source rules, Cert-Bonf, Cert-LTT, Adapt+LTT (20 splits x 100 draws).
- `code/budget_v3.py`: region-targeted certification (RTC-src, RTC-q20, RTC-q40) and the ESS diagnostic.
- `code/rev_analysis.py`: revision analyses from per-image scores (proposal quality, random vs stratified split).
- `code/rev_hpc.py`: revision analyses that need features (feature-distance baseline, adaptation-fraction sweep).
- `results/per_image_*.csv.gz` (gzip-compressed CSV): split, label, fake-probability and image path for every image and detector (`A_cal`, `A_train`, `B*`, `C*`, `D*`, `E*`; `C2` is the 4000-image set called C in the paper).
- `results/q_diagnostics.csv`, `split_compare.csv`, `rev_ood_splits.csv`, `rev_split_sweep.csv`, `shift_diag.csv`: tables behind Section 5.6 and the diagnostic.

Run the scripts with `--out <dir>` where `<dir>` holds `per_image_*.csv.gz` (gzip-compressed CSV) (and `feats/<model>/*.npz` for the feature-based parts). Source datasets are not redistributed; see the paper for their links. Python 3.12, numpy, pandas, scipy, scikit-learn.
License: MIT (code); results are released under CC BY 4.0.
