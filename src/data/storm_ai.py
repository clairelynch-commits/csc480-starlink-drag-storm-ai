"""STORM-AI sample index and per-sample loaders.

The data layout comes from the MIT ARCLab STORM-AI dataset (prior work):
  data/extracted/phase_1/{initial_states,omni2,sat_density}/
  data/extracted/private_eval/<set name>/{*initial_states*.csv,omni2,sat_density}/
  data/extracted/private_eval/initial_states/initial_states_phase_1_{1,2}.csv,
      initial_states_private_eval.csv   (lists of the scored File IDs)

One sample = one File ID: an initial orbit state at t0, 60 days of hourly
OMNI2 (NASA's hourly solar-wind and geomagnetic data) before t0, and 432
orbit-mean densities (10-minute cadence, 72 h) after t0.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "extracted"

DENS_COL = "Orbit Mean Density (kg/m^3)"
STATE_COLS = {
    "Semi-major Axis (km)": "sma_km",
    "Eccentricity": "ecc",
    "Inclination (deg)": "inc_deg",
    "RAAN (deg)": "raan_deg",
    "Argument of Perigee (deg)": "argp_deg",
    "True Anomaly (deg)": "ta_deg",
    "Latitude (deg)": "lat_deg",
    "Longitude (deg)": "lon_deg",
    "Altitude (km)": "alt_km",
}
SAT_PREFIX = {
    "champ_": "CHAMP", "grace1": "GRACE-1", "grace2": "GRACE-2",
    "gr-of1": "GRACE-FO1", "swarma": "Swarm-A", "swarmb": "Swarm-B",
    "swarmc": "Swarm-C",
}
_DENS_RE = re.compile(r"^(?P<prefix>.+?)-(?P<fid>\d{5})-(?P<start>\d{8})_to_(?P<end>\d{8})\.csv$")
_OMNI_RE = re.compile(r"^omni2-(?P<fid>\d{5})-.*\.csv$")

T0_TRACK_B_START = pd.Timestamp("2019-01-01")  # Starlink TLE history begins Nov 2019
BUFFER = pd.Timedelta(days=7)                    # train/test gap for blocked splits
# Cleaning options (defaults Claire approved). Change these to experiment;
# build_index(drop_gap_train=...) and load_density(target_rows=..., trim=...) also override them.
TARGET_ROWS = 432                        # official 72 h window at 10-minute cadence
TARGET_HORIZON = pd.Timedelta(hours=72)
DROP_GAP_FROM_TRAIN = True               # drop gap-flagged samples from train only; keep in eval/test
QC_PATH = REPO / "data" / "interim" / "sample_qc.parquet"


def _read_states(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.rename(columns={"File ID": "file_id", "Timestamp": "t0", **STATE_COLS})
    df["t0"] = pd.to_datetime(df["t0"])
    # Placeholders (~9.99e32) also appear in lat/lon/alt of some initial states.
    num = list(STATE_COLS.values())
    bad = df[num].abs() > 1e20
    df["state_placeholder"] = bad.any(axis=1)
    df[num] = df[num].mask(bad)
    # Some eval state files store altitude in metres, not km (seen: values ~4e5).
    df["alt_units_fixed"] = df["alt_km"] > 5_000
    df.loc[df["alt_units_fixed"], "alt_km"] /= 1000.0
    # Rough mean altitude from the semi-major axis (mean Earth radius 6371 km),
    # usable where alt_km is a placeholder.
    df["alt_from_sma_km"] = df["sma_km"] - 6371.0
    return df


def _scan_set(set_dir: Path, source: str, set_name: str) -> pd.DataFrame:
    rows = []
    for p in sorted((set_dir / "sat_density").glob("*.csv")):
        m = _DENS_RE.match(p.name)
        if not m:
            continue
        rows.append({
            "file_id": int(m["fid"]),
            "satellite": SAT_PREFIX.get(m["prefix"], m["prefix"]),
            "source": source,
            "set_name": set_name,
            "density_path": str(p),
            "dens_file_start": pd.Timestamp(m["start"]),
        })
    dens = pd.DataFrame(rows)
    omni = {int(_OMNI_RE.match(p.name)["fid"]): str(p)
            for p in (set_dir / "omni2").glob("omni2-*.csv") if _OMNI_RE.match(p.name)}
    dens["omni2_path"] = dens["file_id"].map(omni)
    # initial states shipped with this set
    state_files = list(set_dir.glob("*initial_states*.csv")) + list((set_dir / "initial_states").glob("*.csv"))
    states = pd.concat([_read_states(f) for f in state_files], ignore_index=True)
    states = states.drop_duplicates("file_id")
    return dens.merge(states, on="file_id", how="left")


def build_index(data_dir: Path = DATA, drop_gap_train: bool | None = None,
                qc_path: Path | None = None) -> pd.DataFrame:
    """Return one row per sample with satellite, t0, split flags, initial state and paths.

    If drop_gap_train is True (default: DROP_GAP_FROM_TRAIN) and the QC table from
    run_qc() is present, gap-flagged samples are given role 'dropped_gap' in train
    only; eval/test rows are left unchanged. Pass drop_gap_train=False to keep them.
    """
    if drop_gap_train is None:
        drop_gap_train = DROP_GAP_FROM_TRAIN
    parts = [_scan_set(data_dir / "phase_1", "phase_1", "phase_1 training")]
    pe = data_dir / "private_eval"
    for d in sorted(pe.iterdir()):
        if d.is_dir() and (d / "sat_density").exists():
            parts.append(_scan_set(d, "private_eval", d.name))
    idx = pd.concat(parts, ignore_index=True)

    # A few density files reuse another sample's File ID (seen: 23 in 2021-2024
    # GRACE-FO 1). The one whose start date matches the state's t0 owns the
    # inputs; the other has no OMNI2/state of its own -> flag as orphan.
    dup = idx["file_id"].duplicated(keep=False)
    idx["orphan_density"] = dup & (idx["dens_file_start"] != idx["t0"].dt.normalize())

    # Scored ID lists (from the private_eval initial_states folder)
    lists = {}
    for name in ["phase_1_1", "phase_1_2", "private_eval"]:
        f = pe / "initial_states" / f"initial_states_{name}.csv"
        lists[name] = set(_read_states(f)["file_id"]) if f.exists() else set()
    idx["in_list_phase_1_1"] = idx["file_id"].isin(lists["phase_1_1"])
    idx["in_list_phase_1_2"] = idx["file_id"].isin(lists["phase_1_2"])
    idx["in_list_private_eval"] = idx["file_id"].isin(lists["private_eval"])
    idx["is_training"] = idx["source"].eq("phase_1")
    # Scored = Phase 1.2 (Swarm-B/C 2014-2020) + final private eval (2003 and 2024)
    idx["is_scored"] = idx["in_list_phase_1_2"] | idx["in_list_private_eval"]

    idx["year"] = idx["t0"].dt.year
    idx["t_end"] = idx["t0"] + pd.Timedelta(hours=72)
    idx["has_omni2"] = idx["omni2_path"].notna()
    idx["has_state"] = idx["sma_km"].notna()

    # Track A: official training -> test on scored sets (Phase 1.2 + private eval, incl. 2003)
    idx["trackA_role"] = np.select(
        [idx["orphan_density"], idx["is_training"], idx["is_scored"]],
        ["orphan", "train", "test"], default="unused")

    # Track B (fusion): t0 >= 2019; hold out all Swarm-C and all of 2024
    post = idx["t0"] >= T0_TRACK_B_START
    test_b = post & ((idx["satellite"] == "Swarm-C") | (idx["year"] == 2024))
    idx["trackB_role"] = np.select([idx["orphan_density"], test_b, post],
                                   ["orphan", "test", "train"], default="unused")
    # 7-day buffer before the 2024 block (Swarm-C overlap is handled in leakage checks)
    near_2024 = (idx["trackB_role"] == "train") & (idx["t_end"] > pd.Timestamp("2024-01-01") - BUFFER)
    idx.loc[near_2024, "trackB_role"] = "buffer"

    # Drop gap-flagged samples from training only (eval/test stay, so official scores stay comparable).
    if drop_gap_train:
        path = Path(qc_path) if qc_path is not None else QC_PATH
        if path.exists():
            qc = pd.read_parquet(path, columns=["file_id", "flag_any"])
            flagged = set(qc.loc[qc["flag_any"].astype(bool), "file_id"])
            gap = idx["file_id"].isin(flagged)
            idx.loc[gap & idx["trackA_role"].eq("train"), "trackA_role"] = "dropped_gap"
            idx.loc[gap & idx["trackB_role"].eq("train"), "trackB_role"] = "dropped_gap"
    return idx.sort_values(["t0", "file_id"]).reset_index(drop=True)


def load_omni2(row_or_path, parse_time: bool = True) -> pd.DataFrame:
    """Load one sample's 60-day hourly OMNI2 lookback (raw values, fills not yet cleaned)."""
    path = row_or_path["omni2_path"] if not isinstance(row_or_path, (str, Path)) else row_or_path
    df = pd.read_csv(path)
    if parse_time:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


def trim_density(dens: pd.DataFrame, t0, target_rows: int = TARGET_ROWS) -> pd.DataFrame:
    """Keep the official target window: rows after t0 through t0+72 h, at most target_rows."""
    t0 = pd.Timestamp(t0)
    out = dens.loc[(dens["Timestamp"] > t0) & (dens["Timestamp"] <= t0 + TARGET_HORIZON)]
    return out.sort_values("Timestamp").iloc[:target_rows].reset_index(drop=True)


def load_density(row_or_path, t0=None, target_rows: int = TARGET_ROWS, trim: bool = True) -> pd.DataFrame:
    """Load one sample's orbit-mean density target (raw, placeholders not yet cleaned).

    By default, trims to the official 432-row window after t0 (t0 < t <= t0+72 h).
    Pass trim=False for the raw file, or set target_rows to change the length.
    t0 is taken from the sample row when one is passed.
    """
    path = row_or_path["density_path"] if not isinstance(row_or_path, (str, Path)) else row_or_path
    if t0 is None and not isinstance(row_or_path, (str, Path)):
        t0 = row_or_path["t0"]
    df = pd.read_csv(path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df[DENS_COL] = pd.to_numeric(df[DENS_COL], errors="coerce")
    if trim and t0 is not None:
        df = trim_density(df, t0, target_rows=target_rows)
    return df


if __name__ == "__main__":
    idx = build_index()
    print(idx.groupby(["source", "set_name", "satellite"]).size())
    print("orphan density files:", idx.orphan_density.sum())
    print("missing omni2:", (~idx.has_omni2).sum(), " missing state:", (~idx.has_state).sum())
