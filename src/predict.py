# Quick CLI to run inference with the saved Kepler model on a CSV or a single JSON object.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "artifacts" / "kepler_exoplanet_model.joblib"
)


def predict_dataframe(
    df: pd.DataFrame,
    model_path: Path = DEFAULT_MODEL_PATH,
    threshold: float | None = None,
) -> pd.DataFrame:
    bundle = joblib.load(model_path)
    model = bundle["model"]
    base_features = bundle["base_features"]
    thresh = bundle["threshold"] if threshold is None else threshold

    # Fill any missing columns with NaN so partial JSON inputs still work
    X = df.copy()
    for col in base_features:
        if col not in X.columns:
            X[col] = np.nan

    probs = model.predict_proba(X[base_features])[:, 1]
    out = df.copy()
    out["exoplanet_prob"] = probs
    out["predicted_label"] = np.where(probs >= thresh, "CONFIRMED", "FALSE POSITIVE")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score KOI records with the trained Kepler model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-csv", type=Path, help="CSV of KOI rows to score.")
    parser.add_argument("--output-csv", type=Path, help="Where to write predictions CSV.")
    parser.add_argument(
        "--json",
        dest="json_record",
        type=str,
        help="Single KOI JSON string, e.g. '{\"koi_period\": 10.5, \"koi_prad\": 2.1}'.",
    )
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    if args.json_record:
        record = json.loads(args.json_record)
        df = pd.DataFrame([record])
    elif args.input_csv:
        df = pd.read_csv(args.input_csv)
    else:
        raise SystemExit("Pass either --input-csv or --json.")

    scored = predict_dataframe(df, model_path=args.model, threshold=args.threshold)

    if args.output_csv:
        scored.to_csv(args.output_csv, index=False)
        print(f"Saved {len(scored)} predictions to {args.output_csv}")
    else:
        cols = [
            c
            for c in ["kepid", "kepoi_name", "exoplanet_prob", "predicted_label"]
            if c in scored.columns
        ]
        print(scored[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
