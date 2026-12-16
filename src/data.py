# Pulls the Kepler cumulative KOI table from NASA's TAP API and caches it locally
# so we don't hit their servers on every training run.

from __future__ import annotations

from pathlib import Path
import pandas as pd
import requests

NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# Only grab the columns we actually care about instead of all ~140 cols in the
# cumulative table (keeps the download around ~1.7 MB instead of timing out).
KOI_COLUMNS = [
    "kepid",
    "kepoi_name",
    "kepler_name",
    "koi_disposition",
    "koi_pdisposition",
    "koi_score",
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
    "koi_period",
    "koi_time0bk",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
    "koi_tce_plnt_num",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
    "ra",
    "dec",
    "koi_kepmag",
]

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "kepler_koi.csv"


def fetch_kepler_dataset(
    dest: Path = DEFAULT_DATA_PATH,
    refresh: bool = False,
    timeout: int = 60,
) -> Path:
    dest = Path(dest)
    if dest.exists() and not refresh:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    query = f"select {','.join(KOI_COLUMNS)} from cumulative"
    resp = requests.get(
        NASA_TAP_URL,
        params={"query": query, "format": "csv"},
        timeout=timeout,
    )
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def load_kepler_dataset(
    path: Path = DEFAULT_DATA_PATH,
    refresh: bool = False,
) -> pd.DataFrame:
    csv_path = fetch_kepler_dataset(dest=path, refresh=refresh)
    return pd.read_csv(csv_path)
