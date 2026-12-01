"""First-look checks on Starlink GP (TLE) history: cadence, gaps, altitude and burns.

This is a feasibility check for the Starlink Drag Index (SDI), not the SDI.
Semi-major axis a = (mu / n^2)^(1/3) from mean motion n. These are SGP4 mean
elements, so use changes and trends, not absolute altitude.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
GP_PATH = REPO / "data" / "starlink" / "gp_history.parquet"
MU = 398600.4418          # km^3/s^2
R_EQ = 6378.137           # km, WGS-84 equatorial radius
NUM = ["MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "BSTAR", "MEAN_MOTION_DOT",
       "SEMIMAJOR_AXIS", "PERIAPSIS", "APOAPSIS"]
BURN_DA_KM = 0.3          # a rise bigger than this between epochs = thrust (drag only lowers a)


def load_gp(path: Path = GP_PATH) -> pd.DataFrame:
    gp = pd.read_parquet(path)
    gp.columns = [c.upper() for c in gp.columns]
    for c in NUM:
        if c in gp:
            gp[c] = pd.to_numeric(gp[c], errors="coerce")
    gp["EPOCH"] = pd.to_datetime(gp["EPOCH"], utc=False)
    gp["NORAD_CAT_ID"] = pd.to_numeric(gp["NORAD_CAT_ID"]).astype(int)
    n_raw = len(gp)
    gp = gp.drop_duplicates(["NORAD_CAT_ID", "EPOCH"]).sort_values(["NORAD_CAT_ID", "EPOCH"])
    n_rad = gp["MEAN_MOTION"] * 2 * np.pi / 86400.0               # rev/day -> rad/s
    gp["a_km"] = (MU / n_rad**2) ** (1 / 3)
    gp["alt_km"] = gp["a_km"] - R_EQ
    gp.attrs["duplicates_dropped"] = n_raw - len(gp)
    return gp.reset_index(drop=True)


def cadence(gp: pd.DataFrame) -> pd.DataFrame:
    """Per-satellite epoch spacing and gaps."""
    def one(g):
        dt = g["EPOCH"].diff().dt.total_seconds().dropna() / 3600
        return pd.Series({
            "n_epochs": len(g),
            "first": g["EPOCH"].iloc[0], "last": g["EPOCH"].iloc[-1],
            "median_dt_h": dt.median(), "p95_dt_h": dt.quantile(0.95),
            "max_gap_days": dt.max() / 24, "gaps_gt_2d": int((dt > 48).sum()),
            "epochs_per_day": len(g) / max((g["EPOCH"].iloc[-1] - g["EPOCH"].iloc[0]).days, 1),
        })
    return gp.groupby("NORAD_CAT_ID").apply(one, include_groups=False)


def add_deltas(gp: pd.DataFrame) -> pd.DataFrame:
    """Add da (km) and da/dt (km/day) between consecutive epochs, and a burn flag."""
    gp = gp.copy()
    g = gp.groupby("NORAD_CAT_ID")
    gp["dt_day"] = g["EPOCH"].diff().dt.total_seconds() / 86400
    gp["da_km"] = g["a_km"].diff()
    gp["dadt_km_day"] = gp["da_km"] / gp["dt_day"]
    gp["burn"] = gp["da_km"] > BURN_DA_KM
    return gp


def daily_decay(gp: pd.DataFrame) -> pd.DataFrame:
    """Per satellite-day: median a, decay rate from a linear fit, and whether any burn occurred."""
    gp = gp.copy()
    gp["day"] = gp["EPOCH"].dt.floor("D")
    d = gp.groupby(["NORAD_CAT_ID", "day"]).agg(a_km=("a_km", "median"),
                                                 burn=("burn", "any"), n=("a_km", "size")).reset_index()
    g = d.groupby("NORAD_CAT_ID")
    d["dadt_km_day"] = g["a_km"].diff() / (g["day"].diff().dt.total_seconds() / 86400)
    d["burn_any"] = d["burn"] | g["burn"].shift(-1, fill_value=False)
    d["coasting"] = ~d["burn_any"] & (d["dadt_km_day"] < 0.05)
    return d


def constellation_decay(daily: pd.DataFrame) -> pd.DataFrame:
    """Median decay rate across coasting satellites per day (crude SDI precursor)."""
    c = daily[daily["coasting"]]
    return c.groupby("day")["dadt_km_day"].agg(
        median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75),
        n_sats="size").reset_index()
