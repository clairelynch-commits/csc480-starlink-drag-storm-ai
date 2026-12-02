"""Diagnose why the 7-day Starlink Drag Index added no Track B skill.

Checks, all forecast-valid at t0 / bin end:

1. Altitude mismatch (Starlink shell 530-565 km vs Swarm/GRACE-FO).
2. TLE latency (age of the newest TLE in the 7-day window; lag of SDI vs Kp).
3. Maneuver-mask rate in storm vs quiet, and by mask component.
4. Partial correlation of SDI with the density residual given OMNI2 at t0.
5. Alternative feature forms (MSIS-scaled SDI, quiet/MSIS anomaly, lags).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.splits import make_track_split
from src.data.storm_ai import REPO, build_index
from src.models.lgbm_track_a import TIMELINE_PATH, build_omni_feature_frame, lookup_omni_at_t0
from src.models.lgbm_track_b import build_sdi_feature_frame, lookup_sdi_at_t0
from src.physics.msis_prior import CACHE_PATH, previous_day_f107, trailing_f107a
from src.starlink.inspect import load_gp
from src.starlink.sdi import (
    BASELINE_DAYS,
    OUT_PATH as SDI_PATH,
    QUIET_KP,
    SHELL_ALT_KM,
    SLOPE_DAYS,
    _to_naive,
    mask_maneuvers,
)

NUMBERS_PATH = REPO / "reports" / "data_numbers.json"
H_STARLINK = 547.0
H_COMPARE = (460.0, 490.0, 510.0, 547.0)


def _partial_corr(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> float:
    """Pearson correlation of residuals of y and x after OLS on Z (with intercept)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    Z = np.asarray(Z, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(Z).all(axis=1)
    if ok.sum() < 30:
        return float("nan")
    y, x, Z = y[ok], x[ok], Z[ok]
    A = np.column_stack([np.ones(len(Z)), Z])
    by, *_ = np.linalg.lstsq(A, y, rcond=None)
    bx, *_ = np.linalg.lstsq(A, x, rcond=None)
    ry, rx = y - A @ by, x - A @ bx
    if ry.std() == 0 or rx.std() == 0:
        return float("nan")
    return float(np.corrcoef(ry, rx)[0, 1])


def _corr(a: pd.Series, b: pd.Series) -> dict:
    x = pd.concat([a, b], axis=1).dropna()
    if len(x) < 10:
        return {"pearson": float("nan"), "spearman": float("nan"), "n": int(len(x))}
    return {
        "pearson": float(x.iloc[:, 0].corr(x.iloc[:, 1], method="pearson")),
        "spearman": float(x.iloc[:, 1].corr(x.iloc[:, 0], method="spearman") if False else x.iloc[:, 0].corr(x.iloc[:, 1], method="spearman")),
        "n": int(len(x)),
    }


def _msis_density_daily(timeline: pd.DataFrame, alts=H_COMPARE, lat: float = 0.0, lon: float = 0.0) -> pd.DataFrame:
    """Forecast-valid daily MSIS density at fixed height(s), noon UTC, for ratios."""
    import pymsis

    t = timeline.copy()
    t["Timestamp"] = pd.to_datetime(t["Timestamp"])
    t = t.sort_values("Timestamp")
    daily_f107 = t.set_index("Timestamp")["f10.7_index"].resample("1D").median()
    days = pd.date_range("2019-12-24", "2024-12-31", freq="D")
    f107 = np.array([previous_day_f107(daily_f107, d + pd.Timedelta(hours=12)) for d in days])
    f107a = np.array([trailing_f107a(daily_f107, d + pd.Timedelta(hours=12)) for d in days])
    # daily ap (mean of previous day is past-only at noon)
    ap_daily = t.set_index("Timestamp")["ap_index_nT"].resample("1D").mean()
    ap = np.array([
        float(ap_daily.loc[ap_daily.index < d + pd.Timedelta(hours=12)].iloc[-1])
        if (ap_daily.index < d + pd.Timedelta(hours=12)).any() else np.nan
        for d in days
    ])
    ok = np.isfinite(f107) & np.isfinite(f107a) & np.isfinite(ap)
    dates = (days[ok] + pd.Timedelta(hours=12)).to_numpy().astype("datetime64[s]")
    rows = {"day": days[ok]}
    for h in alts:
        # 7-element ap array; daily ap in every slot is enough for a height-ratio diagnostic
        aps7 = np.repeat(ap[ok, None], 7, axis=1)
        out = pymsis.calculate(
            dates,
            np.full(ok.sum(), lon),
            np.full(ok.sum(), lat),
            np.full(ok.sum(), h),
            f107s=f107[ok],
            f107as=f107a[ok],
            aps=aps7,
            version=2.0,
        )
        rows[f"rho_{int(h)}"] = np.asarray(out[..., pymsis.Variable.MASS_DENSITY]).reshape(-1)
    return pd.DataFrame(rows)


def tle_ages(gp: pd.DataFrame, bins: pd.DatetimeIndex, slope_days: float = SLOPE_DAYS) -> pd.DataFrame:
    """Median / min TLE age (days) at each bin end, shell unmasked and all-shell."""
    s = gp.copy()
    s["EPOCH"] = _to_naive(s["EPOCH"])
    lo, hi = SHELL_ALT_KM
    s = s.loc[(s["alt_km"] >= lo) & (s["alt_km"] <= hi)]
    t_days0 = bins  # DatetimeIndex
    rows = []
    # all sats concatenated? per-sat searchsorted is fine (150 sats)
    origin = pd.Timestamp("2000-01-01")
    t_days = (bins - origin).total_seconds().to_numpy() / 86400.0
    ages_all = []
    ages_clean = []
    n_all = np.zeros(len(bins), dtype=int)
    med_all = np.full(len(bins), np.nan)
    med_clean = np.full(len(bins), np.nan)
    # collect ages per bin
    from collections import defaultdict
    acc_all = [[] for _ in range(len(bins))]
    acc_clean = [[] for _ in range(len(bins))]
    for norad, g in s.groupby("NORAD_CAT_ID", sort=False):
        g = g.sort_values("EPOCH")
        ep = (g["EPOCH"] - origin).dt.total_seconds().to_numpy() / 86400.0
        clean = ~g["masked"].to_numpy()
        left = np.searchsorted(ep, t_days - slope_days, side="right")
        right = np.searchsorted(ep, t_days, side="right")
        for i, (lo_i, hi_i) in enumerate(zip(left, right)):
            if hi_i <= lo_i:
                continue
            age = t_days[i] - ep[hi_i - 1]
            if age < -1e-12:
                raise RuntimeError("TLE epoch after bin end")
            acc_all[i].append(age)
            cidx = np.flatnonzero(clean[lo_i:hi_i])
            if cidx.size:
                acc_clean[i].append(t_days[i] - ep[lo_i + cidx[-1]])
    for i in range(len(bins)):
        med_all[i] = np.median(acc_all[i]) if acc_all[i] else np.nan
        med_clean[i] = np.median(acc_clean[i]) if acc_clean[i] else np.nan
        n_all[i] = len(acc_all[i])
    return pd.DataFrame({
        "t": bins,
        "tle_age_med_day": med_all,
        "tle_age_clean_med_day": med_clean,
        "tle_age_n": n_all,
    })


def run() -> dict:
    print("loading index, SDI, OMNI2, MSIS cache, GP ...", flush=True)
    idx = build_index()
    sdi = pd.read_parquet(SDI_PATH)
    timeline = pd.read_parquet(TIMELINE_PATH)
    cache = pd.read_parquet(CACHE_PATH)
    split = make_track_split(idx, "B", drop_same_day_swarm_a=False)
    train_ids, test_ids = set(split["roles"]["train"]), set(split["roles"]["test"])
    used = idx.loc[idx["file_id"].isin(train_ids | test_ids) & ~idx["orphan_density"]].copy()

    out: dict = {
        "sdi_diag_shell_km": list(SHELL_ALT_KM),
        "sdi_diag_starlink_ref_km": H_STARLINK,
    }

    # --- 1. altitudes ---
    print("1. altitude mismatch ...", flush=True)
    alt_tbl = used.groupby(["trackB_role", "satellite"])["alt_km"].agg(["count", "mean", "median"]).reset_index()
    print(alt_tbl.to_string(index=False), flush=True)
    out["sdi_diag_alt_by_sat"] = {
        f"{r.trackB_role}_{r.satellite}": {"n": int(r.count), "mean_km": float(r.mean), "median_km": float(r.median)}
        for r in alt_tbl.itertuples()
    }
    print("  computing daily MSIS densities at 460/490/510/547 km (forecast-valid drivers) ...", flush=True)
    msis_d = _msis_density_daily(timeline)
    for h in (460, 490, 510):
        ratio = msis_d[f"rho_{h}"] / msis_d["rho_547"]
        out[f"sdi_diag_msis_ratio_{h}_over_547"] = {
            "median": float(ratio.median()),
            "q10": float(ratio.quantile(0.1)),
            "q90": float(ratio.quantile(0.9)),
            "gannon": float(ratio.loc[(msis_d.day >= "2024-05-10") & (msis_d.day < "2024-05-17")].median()),
        }
        print(f"  rho({h})/rho(547) median {ratio.median():.2f}  "
              f"q10-q90 {ratio.quantile(0.1):.2f}-{ratio.quantile(0.9):.2f}  "
              f"Gannon {out[f'sdi_diag_msis_ratio_{h}_over_547']['gannon']:.2f}", flush=True)

    # attach SDI + OMNI2 + early residual + alt-scaled SDI at t0
    sdi_feat = build_sdi_feature_frame(sdi)
    omni_feat = build_omni_feature_frame(timeline)
    omni_at = lookup_omni_at_t0(omni_feat, used["t0"])
    sdi_at = lookup_sdi_at_t0(sdi_feat, used["t0"])
    if sdi_at["t"].notna().any():
        late = pd.to_datetime(sdi_at["t"]).to_numpy() > pd.to_datetime(used["t0"]).to_numpy()
        late = late & sdi_at["t"].notna().to_numpy()
        if late.any():
            raise RuntimeError(f"{int(late.sum())} SDI bins after t0")
    samp = used[["file_id", "satellite", "t0", "alt_km", "year", "trackB_role"]].reset_index(drop=True)
    samp = pd.concat([samp, omni_at.reset_index(drop=True),
                      sdi_at.drop(columns=["t"]).reset_index(drop=True)], axis=1)
    samp["sdi_t"] = sdi_at["t"].to_numpy()
    # early-lead and full-horizon median residual
    cache = cache.merge(used[["file_id", "t0"]], on="file_id", how="inner")
    cache["dt_h"] = (pd.to_datetime(cache["Timestamp"]) - pd.to_datetime(cache["t0"])).dt.total_seconds() / 3600.0
    y_early = cache.loc[cache["dt_h"] <= 6].groupby("file_id")["y_log_resid"].median()
    y_all = cache.groupby("file_id")["y_log_resid"].median()
    samp["y_early"] = samp["file_id"].map(y_early)
    samp["y_all"] = samp["file_id"].map(y_all)
    # MSIS ratio at the sample's altitude vs 547, from daily table (asof backward on t0 day)
    msis_d = msis_d.sort_values("day")
    samp["day"] = pd.to_datetime(samp["t0"]).dt.normalize()
    samp = samp.merge(msis_d, on="day", how="left")
    # interpolate ratio in height between tabulated alts
    def _ratio_at_h(row):
        h = float(row["alt_km"])
        if not np.isfinite(h) or not np.isfinite(row.get("rho_547", np.nan)):
            return np.nan
        pts = [(460.0, row["rho_460"]), (490.0, row["rho_490"]),
               (510.0, row["rho_510"]), (547.0, row["rho_547"])]
        # linear in log-density vs height
        hs = np.array([p[0] for p in pts])
        logs = np.log(np.array([p[1] for p in pts], dtype=float))
        if np.any(~np.isfinite(logs)):
            return np.nan
        logrho_h = np.interp(h, hs, logs)
        return float(np.exp(logrho_h) / row["rho_547"])
    samp["msis_ratio_h_over_547"] = samp.apply(_ratio_at_h, axis=1)
    samp["sdi_alt_scaled"] = samp["sdi"] * samp["msis_ratio_h_over_547"]
    samp["sdi_msis_anom"] = samp["sdi"] / samp["rho_547"]   # drag per unit MSIS density at 547
    # normalize by median for a comparable scale, but correlation is scale-invariant

    omni_cols = ["Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM", "SW_Plasma_Speed_km_s"]
    Z = samp[omni_cols + ["alt_km"]].to_numpy()
    Z_sw = samp[omni_cols].to_numpy()

    print("  correlations vs early (0-6 h) and all-horizon median y:", flush=True)
    for col in ["sdi", "sdi_raw", "sdi_minus_quiet", "sdi_alt_scaled", "sdi_msis_anom", "sdi_mean24h", "sdi_max72h"]:
        if col not in samp.columns:
            continue
        for ycol, yname in (("y_early", "early"), ("y_all", "all")):
            c = _corr(samp[col], samp[ycol])
            pc = _partial_corr(samp[ycol].to_numpy(), samp[col].to_numpy(), Z_sw)
            pc_alt = _partial_corr(samp[ycol].to_numpy(), samp[col].to_numpy(), Z)
            key = f"sdi_diag_corr_{col}_{yname}"
            out[key] = {**c, "partial_omni": pc, "partial_omni_alt": pc_alt}
            print(f"    {col:16s} {yname:5s}  r={c['pearson']:+.3f}  rs={c['spearman']:+.3f}  "
                  f"partial(OMNI2)={pc:+.3f}  n={c['n']}", flush=True)

    print("  by satellite (sdi vs y_early, partial given OMNI2):", flush=True)
    for sat, g in samp.groupby("satellite"):
        c = _corr(g["sdi"], g["y_early"])
        pc = _partial_corr(g["y_early"].to_numpy(), g["sdi"].to_numpy(), g[omni_cols].to_numpy())
        pcs = _partial_corr(g["y_early"].to_numpy(), g["sdi_alt_scaled"].to_numpy(), g[omni_cols].to_numpy())
        out[f"sdi_diag_by_sat_{sat}"] = {**c, "partial_omni": pc, "partial_omni_alt_scaled": pcs,
                                         "alt_median": float(g["alt_km"].median())}
        print(f"    {sat:10s} alt~{g['alt_km'].median():.0f}  r={c['pearson']:+.3f}  "
              f"partial={pc:+.3f}  partial(scaled)={pcs:+.3f}  n={c['n']}", flush=True)

    # train vs test
    for role, ids in (("train", train_ids), ("test", test_ids)):
        g = samp.loc[samp["file_id"].isin(ids)]
        pc = _partial_corr(g["y_early"].to_numpy(), g["sdi"].to_numpy(), g[omni_cols].to_numpy())
        out[f"sdi_diag_partial_{role}"] = pc
        print(f"  {role} partial(sdi, y_early | OMNI2) = {pc:+.3f}  n={int(g['sdi'].notna().sum())}", flush=True)

    # --- 2. TLE latency ---
    print("2. TLE latency and lag vs Kp ...", flush=True)
    gp = mask_maneuvers(load_gp())
    bins = pd.DatetimeIndex(pd.to_datetime(sdi["t"]))
    ages = tle_ages(gp, bins)
    ages = ages.merge(sdi[["t", "sdi", "sdi_unmasked", "kp_max", "dst_min"]], on="t", how="left")
    def _age_stats(mask, name):
        w = ages.loc[mask, "tle_age_clean_med_day"]
        d = {"median": float(w.median()), "q90": float(w.quantile(0.9)), "mean": float(w.mean()), "n": int(w.notna().sum())}
        out[f"sdi_diag_tle_age_{name}"] = d
        print(f"  TLE age {name}: median {d['median']:.3f} d  q90 {d['q90']:.3f} d  n={d['n']}", flush=True)
        return d
    _age_stats(ages["kp_max"] < 4, "quiet")
    _age_stats(ages["kp_max"] >= 5, "kp5")
    _age_stats((ages["t"] >= "2024-05-10") & (ages["t"] < "2024-05-17"), "gannon")
    _age_stats(ages["t"].notna(), "all")

    # daily lag: SDI vs Kp, and tle-age vs Kp
    daily = ages.copy()
    daily["day"] = pd.to_datetime(daily["t"]).dt.floor("D")
    d = daily.groupby("day").agg(sdi=("sdi", "median"), kp=("kp_max", "max"),
                                 age=("tle_age_clean_med_day", "median")).dropna()
    lags = list(range(-7, 8))
    lag_corr = {}
    for lag in lags:
        # corr(SDI(t), Kp(t-lag)); positive lag => SDI lags Kp (Kp earlier)
        a, b = d["sdi"], d["kp"].shift(lag)
        lag_corr[str(lag)] = _corr(a, b)
    out["sdi_diag_sdi_kp_lag_pearson"] = {k: v["pearson"] for k, v in lag_corr.items()}
    best = max(lag_corr.items(), key=lambda kv: (kv[1]["pearson"] if np.isfinite(kv[1]["pearson"]) else -9))
    print(f"  corr(SDI, Kp shifted by lag days); best lag={best[0]} r={best[1]['pearson']:+.3f}", flush=True)
    print("   lag  " + "  ".join(f"{l:+d}" for l in lags), flush=True)
    print("   r    " + "  ".join(f"{lag_corr[str(l)]['pearson']:+.3f}" for l in lags), flush=True)

    # B* lag: median bstar from sdi if present - we have sdi_bstar
    if "sdi_bstar" in sdi.columns:
        bstar_d = sdi.copy()
        bstar_d["day"] = pd.to_datetime(bstar_d["t"]).dt.floor("D")
        bd = bstar_d.groupby("day").agg(bstar=("sdi_bstar", "median"), kp=("kp_max", "max")).dropna()
        b_lag = {}
        for lag in lags:
            b_lag[str(lag)] = _corr(bd["bstar"], bd["kp"].shift(lag))["pearson"]
        out["sdi_diag_bstar_kp_lag_pearson"] = b_lag
        bestb = max(b_lag.items(), key=lambda kv: (kv[1] if np.isfinite(kv[1]) else -9))
        print(f"  corr(sdi_bstar, Kp lag) best lag={bestb[0]} r={bestb[1]:+.3f}", flush=True)

    # --- 3. masking ---
    print("3. maneuver mask storm vs quiet ...", flush=True)
    lo, hi = SHELL_ALT_KM
    shell = gp.loc[(gp["alt_km"] >= lo) & (gp["alt_km"] <= hi)].copy()
    shell["EPOCH"] = _to_naive(shell["EPOCH"])
    shell["day"] = shell["EPOCH"].dt.floor("D")
    daily_kp = timeline.copy()
    daily_kp["day"] = pd.to_datetime(daily_kp["Timestamp"]).dt.floor("D")
    daily_kp = daily_kp.groupby("day")["Kp"].max().rename("kp_max")
    shell = shell.merge(daily_kp, on="day", how="left")
    comps = ["mask_burn", "mask_rise", "mask_bstar_sign", "mask_bstar_out", "masked"]
    for name, m in (("quiet", shell["kp_max"] < 4), ("kp5", shell["kp_max"] >= 5),
                    ("gannon", (shell["day"] >= "2024-05-10") & (shell["day"] < "2024-05-17"))):
        w = shell.loc[m]
        rates = {c: float(w[c].mean()) if c in w.columns else float("nan") for c in comps}
        out[f"sdi_diag_mask_rate_{name}"] = {**rates, "n": int(len(w))}
        print(f"  {name} n={len(w):,}  masked={rates['masked']:.3f}  burn={rates['mask_burn']:.3f}  "
              f"rise={rates['mask_rise']:.3f}  bstar_sign={rates['mask_bstar_sign']:.3f}  "
              f"bstar_out={rates['mask_bstar_out']:.3f}", flush=True)
    # correlation of masked vs unmasked SDI with Kp and with y_early
    daily_sdi = sdi.copy()
    daily_sdi["day"] = pd.to_datetime(daily_sdi["t"]).dt.floor("D")
    dd = daily_sdi.groupby("day").agg(sdi=("sdi", "median"), unmasked=("sdi_unmasked", "median"),
                                      kp=("kp_max", "max")).dropna()
    out["sdi_diag_corr_sdi_kp"] = _corr(dd["sdi"], dd["kp"])
    out["sdi_diag_corr_unmasked_kp"] = _corr(dd["unmasked"], dd["kp"])
    print(f"  daily corr vs Kp: masked r={out['sdi_diag_corr_sdi_kp']['pearson']:+.3f}  "
          f"unmasked r={out['sdi_diag_corr_unmasked_kp']['pearson']:+.3f}", flush=True)
    # sample-level unmasked last value
    # (sdi_unmasked is on the sdi frame; add to features via asof)
    un_at = lookup_sdi_at_t0(sdi[["t", "sdi_unmasked"]].rename(columns={"sdi_unmasked": "sdi"}).assign(sdi_raw=np.nan),
                             used["t0"]) if False else None
    # simpler asof
    un = sdi[["t", "sdi_unmasked"]].dropna().sort_values("t")
    left = pd.DataFrame({"t0": pd.to_datetime(used["t0"].to_numpy()), "_i": np.arange(len(used))}).sort_values("t0")
    joined = pd.merge_asof(left, un, left_on="t0", right_on="t", direction="backward")
    joined = joined.sort_values("_i")
    samp["sdi_unmasked"] = joined["sdi_unmasked"].to_numpy()
    c_u = _corr(samp["sdi_unmasked"], samp["y_early"])
    pc_u = _partial_corr(samp["y_early"].to_numpy(), samp["sdi_unmasked"].to_numpy(), Z_sw)
    out["sdi_diag_corr_unmasked_y_early"] = {**c_u, "partial_omni": pc_u}
    print(f"  unmasked vs y_early r={c_u['pearson']:+.3f}  partial={pc_u:+.3f}", flush=True)

    # --- 5. lags of SDI at t0 ---
    print("5. lag-0 / lag-12 h / lag-24 h of SDI vs y_early (partial given OMNI2) ...", flush=True)
    feat = sdi_feat.sort_values("t")
    for lag_h, name in ((0, "lag0"), (12, "lag12h"), (24, "lag24h"), (48, "lag48h")):
        left = pd.DataFrame({"t0": pd.to_datetime(used["t0"].to_numpy()), "_i": np.arange(len(used))}).sort_values("t0")
        left["key"] = left["t0"] - pd.Timedelta(hours=lag_h)
        j = pd.merge_asof(left, feat[["t", "sdi"]].sort_values("t"), left_on="key", right_on="t", direction="backward")
        if (j["t"].notna() & (j["t"] > j["key"])).any():
            raise RuntimeError(f"lag {name} used a future bin")
        j = j.sort_values("_i")
        col = f"sdi_{name}"
        samp[col] = j["sdi"].to_numpy()
        c = _corr(samp[col], samp["y_early"])
        pc = _partial_corr(samp["y_early"].to_numpy(), samp[col].to_numpy(), Z_sw)
        out[f"sdi_diag_corr_{name}"] = {**c, "partial_omni": pc}
        print(f"  {name:7s} r={c['pearson']:+.3f}  partial={pc:+.3f}  n={c['n']}", flush=True)

    # also lag of alt-scaled
    for lag_h, name in ((0, "scaled_lag0"), (12, "scaled_lag12h"), (24, "scaled_lag24h")):
        # scale uses t0 MSIS ratio (allowed: drivers at t0) times lagged SDI (past)
        c = _corr(samp[f"sdi_{name.replace('scaled_','')}"] * samp["msis_ratio_h_over_547"], samp["y_early"]) if f"sdi_{name.replace('scaled_','')}" in samp.columns else None
        x = (samp[f"sdi_{name.replace('scaled_','')}"] * samp["msis_ratio_h_over_547"]).to_numpy()
        pc = _partial_corr(samp["y_early"].to_numpy(), x, Z_sw)
        out[f"sdi_diag_corr_{name}"] = {"partial_omni": pc, "n": int(np.isfinite(x).sum())}
        print(f"  {name:16s} partial={pc:+.3f}", flush=True)

    path = Path(NUMBERS_PATH)
    N = json.loads(path.read_text()) if path.exists() else {}
    N.update(out)
    path.write_text(json.dumps(N, indent=1, default=str) + "\n")
    print(f"updated {path}", flush=True)
    return out


if __name__ == "__main__":
    run()
