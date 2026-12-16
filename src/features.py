# Feature definitions and basic astrophysical transforms for Kepler KOIs.

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Stick to actual physical/observational measurements by default.
# Leaving out koi_score and koi_pdisposition on purpose since those are NASA's
# own Robovetter outputs and would leak the label.
PHYSICAL_FEATURES = [
    "koi_period",       # orbital period in days
    "koi_time0bk",      # transit epoch (BKJD)
    "koi_impact",       # impact parameter
    "koi_duration",     # transit duration in hours
    "koi_depth",        # transit depth in ppm
    "koi_prad",         # planet radius (Earth radii)
    "koi_teq",          # equilibrium temp (K)
    "koi_insol",        # insolation flux (Earth flux)
    "koi_model_snr",    # transit signal-to-noise
    "koi_tce_plnt_num", # planet index in the system
    "koi_steff",        # host star temp (K)
    "koi_slogg",        # host star surface gravity
    "koi_srad",         # host star radius (Solar radii)
    "ra",               # sky coords
    "dec",
    "koi_kepmag",       # Kepler-band magnitude
]

# Optional NASA false-positive vetting flags (off by default to avoid leakage).
FP_FLAG_FEATURES = [
    "koi_fpflag_nt",    # not transit-like
    "koi_fpflag_ss",    # stellar eclipse
    "koi_fpflag_co",    # centroid offset
    "koi_fpflag_ec",    # ephemeris match / contamination
]

ENGINEERED_FEATURES = [
    "log_period",
    "log_depth",
    "log_prad",
    "log_insol",
    "log_snr",
    "duration_to_period_ratio",
    "planet_to_star_radius_ratio",
    "depth_per_snr",
]


def get_base_features(include_fpflags: bool = False) -> list[str]:
    cols = list(PHYSICAL_FEATURES)
    if include_fpflags:
        cols.extend(FP_FLAG_FEATURES)
    return cols


class AstrophysicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds log transforms and a few transit/stellar ratios inside the sklearn pipeline."""

    def __init__(self, include_fpflags: bool = False) -> None:
        self.include_fpflags = include_fpflags

    def fit(self, X: pd.DataFrame, y=None):
        self.base_features_ = get_base_features(self.include_fpflags)
        self.feature_names_out_ = self.base_features_ + ENGINEERED_FEATURES
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        for col in self.base_features_:
            if col not in df.columns:
                df[col] = np.nan

        out = df[self.base_features_].apply(pd.to_numeric, errors="coerce")

        # These span several orders of magnitude, so log1p helps linear and tree models alike
        out["log_period"] = np.log1p(np.clip(out["koi_period"], a_min=0, a_max=None))
        out["log_depth"] = np.log1p(np.clip(out["koi_depth"], a_min=0, a_max=None))
        out["log_prad"] = np.log1p(np.clip(out["koi_prad"], a_min=0, a_max=None))
        out["log_insol"] = np.log1p(np.clip(out["koi_insol"], a_min=0, a_max=None))
        out["log_snr"] = np.log1p(np.clip(out["koi_model_snr"], a_min=0, a_max=None))

        # Fraction of the orbit spent in transit (duration is in hours, period in days)
        period_hours = out["koi_period"] * 24.0
        out["duration_to_period_ratio"] = np.where(
            period_hours > 0, out["koi_duration"] / period_hours, np.nan
        )

        # Rp / R* using 1 Solar radius ~= 109.076 Earth radii
        out["planet_to_star_radius_ratio"] = np.where(
            out["koi_srad"] > 0, out["koi_prad"] / (out["koi_srad"] * 109.076), np.nan
        )

        # Rough proxy for transit noise level
        out["depth_per_snr"] = np.where(
            out["koi_model_snr"] > 0, out["koi_depth"] / out["koi_model_snr"], np.nan
        )

        return out[self.feature_names_out_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)
