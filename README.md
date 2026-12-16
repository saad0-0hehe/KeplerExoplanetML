# Kepler Exoplanet ML Pipeline

ML pipeline for classifying Kepler Objects of Interest (KOIs) from the **NASA Exoplanet Archive** cumulative table (`CONFIRMED` vs `FALSE POSITIVE`), then ranking unconfirmed `CANDIDATE` signals by predicted exoplanet probability.

## Overview
- **Live NASA data**: pulls the KOI cumulative table straight from NASA's TAP API and caches it in `data/kepler_koi.csv`.
- **No label leakage**: trains only on physical transit, orbital, and stellar measurements (`koi_period`, `koi_depth`, `koi_duration`, `koi_prad`, `koi_teq`, `koi_insol`, `koi_model_snr`, `koi_steff`, `koi_slogg`, `koi_srad`, etc.). NASA's Robovetter score (`koi_score`, `koi_pdisposition`) and false-positive flags (`koi_fpflag_*`) are excluded by default.
- **Star-grouped splits**: uses `StratifiedGroupKFold` grouped by star ID (`kepid`) for both CV and the holdout test set so planets orbiting the same star never leak across train and test.
- **Model selection**: compares Logistic Regression, Random Forest, HistGradientBoosting, and XGBoost via 5-fold CV, saves the best pipeline, and exports ROC, confusion matrix, and permutation feature importance plots.

## Results (Star-Grouped Holdout, Physical Features Only)
- **Best model**: `HistGradientBoostingClassifier`
- **Accuracy**: `94.73%`
- **ROC-AUC**: `0.9824` | **PR-AUC**: `0.9681`
- **CONFIRMED**: Precision `0.9320`, Recall `0.9218`, F1 `0.9269`

## Setup & Usage
```bash
pip install -r requirements.txt
python src/train.py
```

Optional flags:
- `--refresh-data` — re-download the latest KOI CSV from NASA
- `--include-fpflags` — include NASA's 4 false-positive vetting flags (`koi_fpflag_*`)

Score a CSV or a single KOI JSON record:
```bash
python src/predict.py --input-csv data/kepler_koi.csv --output-csv artifacts/scored_all.csv
python src/predict.py --json '{"koi_period": 11.09, "koi_duration": 3.4, "koi_depth": 450, "koi_prad": 2.1, "koi_teq": 780, "koi_model_snr": 32.5, "koi_steff": 5600, "koi_slogg": 4.45, "koi_srad": 0.98}'
```
