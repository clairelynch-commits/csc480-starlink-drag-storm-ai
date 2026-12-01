"""Cleaning rules for STORM-AI inputs and targets (rules from the proposal, Sec. 2).

1. OMNI2 fill values (999.9-style, all-nines) -> NaN. The fill is detected per
   column from the data, never assumed: a column's fill is its maximum value
   if that value is all nines (e.g. 9.999, 99.99, 999.9, 9999, 9999999) and no
   genuine value lies within 5% below it.
2. Density inf, NaN and ~1e32 placeholders (any value > 1e-5 kg/m^3, far above
   any physical density at 250-550 km) -> NaN; non-positive values -> NaN.
3. Samples with too many gaps are flagged (thresholds below). When
   DROP_GAP_FROM_TRAIN is True (the default; set it in src/data/storm_ai.py
   or pass drop_gap_train= to build_index), flagged samples are excluded
   from training only and kept in eval/test so official scores stay comparable.
4. Density targets are trimmed to TARGET_ROWS (default 432: the official
   72 h window at 10-minute cadence, t0 < t <= t0+72 h). Set TARGET_ROWS
   in src/data/storm_ai.py, or pass target_rows=/trim= to load_density.
5. Every rule reports how many values/samples it touched.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.data.storm_ai import DENS_COL, REPO, TARGET_ROWS, build_index, trim_density

INTERIM = REPO / "data" / "interim"
NON_DATA_COLS = {"YEAR", "DOY", "Hour", "Timestamp", "Bartels_rotation_number", "Flux_FLAG"}
KEY_DRIVERS = ["Kp_index", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM",
               "SW_Plasma_Speed_km_s", "SW_Proton_Density_N_cm3", "AE_index_nT"]
# AE is entirely missing from 2020 on, so it is tracked but not used for gap flags.
GAP_DRIVERS = [c for c in KEY_DRIVERS if c != "AE_index_nT"]
DENS_PLACEHOLDER = 1e-5           # kg/m^3; real values here are ~1e-14 .. 1e-11
OMNI_GAP_60D = 0.25               # flag if a key driver is >25% missing over 60 days
OMNI_GAP_7D = 0.10                # ...or >10% missing over the last 7 days before t0
DENS_GAP = 0.10                   # flag if >10% of the 432 targets are missing
DENS_RUN = 36                     # ...or any run of >=36 missing steps (6 h)
_NINES = re.compile(r"^9+$")


def is_all_nines(v: float) -> bool:
    if not np.isfinite(v) or v <= 0:
        return False
    s = repr(float(v)).rstrip("0").rstrip(".").replace(".", "")
    return bool(_NINES.match(s)) and len(s) >= 2


def detect_fill_values(omni: pd.DataFrame) -> dict[str, float]:
    """Detect each column's fill value from a (large) OMNI2 frame."""
    fills = {}
    for c in omni.columns:
        if c in NON_DATA_COLS or not pd.api.types.is_numeric_dtype(omni[c]):
            continue
        v = omni[c].to_numpy(dtype=float)
        m = np.nanmax(v)
        if is_all_nines(m):
            below = v[(v < m) & (v >= 0.95 * m)]
            if below.size == 0:
                fills[c] = float(m)
    return fills


def clean_omni2(omni: pd.DataFrame, fills: dict[str, float]):
    """Replace detected fills with NaN. Returns (clean frame, per-column fill counts)."""
    out = omni.copy()
    counts = {}
    for c, f in fills.items():
        if c in out:
            mask = np.isclose(out[c].to_numpy(dtype=float), f)
            counts[c] = int(mask.sum())
            out[c] = out[c].astype(float).mask(mask)
    if "Kp_index" in out:                    # OMNI2 stores Kp x10 (e.g. 37 = 3.7, "4-")
        out["Kp"] = out["Kp_index"] / 10.0
    return out, counts


def clean_density(dens: pd.DataFrame):
    """Return (clean frame, counts of inf / placeholder / nan / non-positive)."""
    out = dens.copy()
    v = pd.to_numeric(out[DENS_COL], errors="coerce").to_numpy(dtype=float, copy=True)
    counts = {
        "nan_raw": int(np.isnan(v).sum()),
        "inf": int(np.isinf(v).sum()),
        "placeholder_1e32": int((np.isfinite(v) & (v > DENS_PLACEHOLDER)).sum()),
        "non_positive": int((np.isfinite(v) & (v <= 0)).sum()),
    }
    bad = ~np.isfinite(v) | (v > DENS_PLACEHOLDER) | (v <= 0)
    v[bad] = np.nan
    out[DENS_COL] = v
    return out, counts


def longest_nan_run(x: np.ndarray) -> int:
    best = run = 0
    for b in np.isnan(x):
        run = run + 1 if b else 0
        best = max(best, run)
    return best


# --------------------------------------------------------------------- QC pass
def _qc_one(args):
    row, fills = args
    res = {"file_id": row["file_id"], "density_path": row["density_path"]}
    t0 = pd.Timestamp(row["t0"])
    # density
    d = pd.read_csv(row["density_path"])
    d["Timestamp"] = pd.to_datetime(d["Timestamp"])
    d, dc = clean_density(d)
    d = trim_density(d, t0, target_rows=TARGET_ROWS)
    v = d[DENS_COL].to_numpy()
    res.update({f"dens_{k}": n for k, n in dc.items()})
    ok = np.isfinite(v)
    res.update({
        "dens_rows": len(d),
        "dens_first_offset_min": (d["Timestamp"].iloc[0] - t0).total_seconds() / 60 if len(d) else np.nan,
        "dens_nan_frac": float(1 - ok.sum() / 432) if len(d) <= 432 else float(np.isnan(v[:432]).mean()),
        "dens_longest_nan_run": longest_nan_run(v) if len(d) else 432,
        "dens_median": float(np.nanmedian(v)) if ok.any() else np.nan,
        "dens_max_over_min": float(np.nanmax(v) / np.nanmin(v)) if ok.sum() > 1 else np.nan,
    })
    # omni2
    o = pd.read_csv(row["omni2_path"])
    o["Timestamp"] = pd.to_datetime(o["Timestamp"])
    o, oc = clean_omni2(o, fills)
    res["omni_rows"] = len(o)
    res["omni_first_h_before_t0"] = (t0 - o["Timestamp"].iloc[0]).total_seconds() / 3600
    res["omni_last_h_before_t0"] = (t0 - o["Timestamp"].iloc[-1]).total_seconds() / 3600
    res["omni_fill_total"] = int(sum(oc.values()))
    last7 = o["Timestamp"] > t0 - pd.Timedelta(days=7)
    for c in KEY_DRIVERS:
        res[f"miss60_{c}"] = float(o[c].isna().mean())
        res[f"miss7_{c}"] = float(o.loc[last7, c].isna().mean())
    res["kp_max_60d"] = float(o["Kp"].max())
    res["kp_max_7d"] = float(o.loc[last7, "Kp"].max())
    res["dst_min_7d"] = float(o.loc[last7, "Dst_index_nT"].min())
    f = o["f10.7_index"].dropna()
    res["f107_last"] = float(f.iloc[-1]) if len(f) else np.nan
    res["f107_mean_60d"] = float(f.mean()) if len(f) else np.nan
    res["_fill_counts"] = json.dumps(oc)
    keep = ["Timestamp", "Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM",
            "SW_Plasma_Speed_km_s", "AE_index_nT"]
    return res, o[keep]


def run_qc(idx: pd.DataFrame | None = None, workers: int = 6, sample_files: int = 1500):
    """Detect fills, clean every sample, save QC table + a de-duplicated hourly OMNI2 timeline."""
    INTERIM.mkdir(parents=True, exist_ok=True)
    idx = build_index() if idx is None else idx
    use = idx[~idx["orphan_density"]].reset_index(drop=True)

    # 1) detect fills on a reproducible random subset of files spanning all sets
    sub = use.sample(min(sample_files, len(use)), random_state=0)
    big = pd.concat([pd.read_csv(p) for p in sub["omni2_path"]], ignore_index=True)
    fills = detect_fill_values(big)
    (INTERIM / "omni2_fill_values.json").write_text(json.dumps(fills, indent=1))

    # 2) clean every sample
    rows = use[["file_id", "t0", "density_path", "omni2_path"]].to_dict("records")
    qc, tl = [], []
    with ProcessPoolExecutor(workers) as ex:
        for r, o in ex.map(_qc_one, [(r, fills) for r in rows], chunksize=32):
            qc.append(r)
            tl.append(o)
    qc = pd.DataFrame(qc)
    fill_counts = pd.DataFrame([json.loads(s) for s in qc.pop("_fill_counts")]).sum()

    # 3) gap flags
    m60 = qc[[f"miss60_{c}" for c in GAP_DRIVERS]].max(axis=1)
    m7 = qc[[f"miss7_{c}" for c in GAP_DRIVERS]].max(axis=1)
    qc["flag_omni_gappy"] = (m60 > OMNI_GAP_60D) | (m7 > OMNI_GAP_7D)
    qc["flag_dens_gappy"] = (qc["dens_nan_frac"] > DENS_GAP) | (qc["dens_longest_nan_run"] >= DENS_RUN)
    qc["flag_dens_short"] = qc["dens_rows"] < 432
    qc["flag_any"] = qc[["flag_omni_gappy", "flag_dens_gappy", "flag_dens_short"]].any(axis=1)
    qc.to_parquet(INTERIM / "sample_qc.parquet")

    # 4) hourly timeline (every lookback is a slice of the same OMNI2 record)
    timeline = pd.concat(tl, ignore_index=True)
    n_raw = len(timeline)
    nun = timeline.groupby("Timestamp")[["Kp", "Dst_index_nT"]].nunique()
    conflicts = int((nun > 1).any(axis=1).sum())
    timeline = timeline.drop_duplicates("Timestamp").sort_values("Timestamp").reset_index(drop=True)
    timeline.to_parquet(INTERIM / "omni2_timeline.parquet")

    report = {
        "samples_checked": int(len(qc)),
        "orphan_density_files_skipped": int(idx["orphan_density"].sum()),
        "omni2_fill_values_detected": fills,
        "omni2_fill_counts_by_column": {k: int(v) for k, v in fill_counts.items()},
        "density_inf": int(qc["dens_inf"].sum()),
        "density_placeholder_1e32": int(qc["dens_placeholder_1e32"].sum()),
        "density_nan_raw": int(qc["dens_nan_raw"].sum()),
        "density_non_positive": int(qc["dens_non_positive"].sum()),
        "samples_with_any_placeholder": int((qc["dens_placeholder_1e32"] > 0).sum()),
        "flag_omni_gappy": int(qc["flag_omni_gappy"].sum()),
        "flag_dens_gappy": int(qc["flag_dens_gappy"].sum()),
        "flag_dens_short": int(qc["flag_dens_short"].sum()),
        "flag_any": int(qc["flag_any"].sum()),
        "timeline_hours": int(len(timeline)),
        "timeline_rows_before_dedup": int(n_raw),
        "timeline_hours_with_kp_or_dst_conflicts": conflicts,
    }
    (INTERIM / "clean_report.json").write_text(json.dumps(report, indent=1))
    return qc, timeline, report


if __name__ == "__main__":
    _, _, rep = run_qc()
    print(json.dumps(rep, indent=1))
