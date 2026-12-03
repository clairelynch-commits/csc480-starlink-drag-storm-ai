"""Compare SDI estimators: lag, storm response, quiet noise, redundancy with OMNI2.

For every estimator series (src/starlink/sdi_estimators.py, plus the
original data/interim/sdi.parquet as `ols7_orig`):

1. Lag vs geomagnetic activity: Pearson r of daily-median SDI against
   daily-max Kp shifted by -7..+7 days (as sdi_diagnose), and of the 12 h
   SDI against 12 h mean ap shifted by -5..+5 days in 12 h steps.
2. Storm response: Gannon (2024-05-10..17) and Feb 2022 (2022-02-03..10)
   peak minus quiet-window median (m/day), and the time of the SDI peak
   minus the time of the hourly Kp peak (h).
3. Quiet noise: std and robust std (1.4826 MAD) of the 12 h SDI in bins
   whose trailing 72 h Kp stayed below 3; signal-to-noise = Gannon
   amplitude / quiet std.
4. Redundancy: partial correlation of the SDI at t0 (last bin end <= t0)
   with the early density residual y_early = median(log rho_obs - log
   rho_msis) over the first 6 h, controlling for six OMNI2 values at t0
   (as sdi_diagnose), on Track B train, test and both, with a 95% cluster
   (calendar-week) bootstrap interval.

Writes results/sdi_estimators_metrics.csv and the lag curves.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.splits import make_track_split
from src.data.storm_ai import REPO, build_index
from src.models.lgbm_track_a import CACHE_PATH, TIMELINE_PATH, build_omni_feature_frame, lookup_omni_at_t0
from src.starlink.sdi import OUT_PATH as SDI_ORIG_PATH
from src.starlink.sdi_estimators import ESTIMATORS, OUT_DIR, _to_naive

METRICS_PATH = REPO / "results" / "sdi_estimators_metrics.csv"
LAGS_PATH = REPO / "results" / "sdi_estimators_lags.csv"
SEA_PATH = REPO / "results" / "sdi_estimators_superposed.csv"
OMNI_COLS = ["Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM", "SW_Plasma_Speed_km_s"]
EVENTS = {
    "gannon": ((pd.Timestamp("2024-05-10"), pd.Timestamp("2024-05-17")),
               (pd.Timestamp("2024-04-26"), pd.Timestamp("2024-05-10"))),
    "feb2022": ((pd.Timestamp("2022-02-03"), pd.Timestamp("2022-02-10")),
                (pd.Timestamp("2022-01-20"), pd.Timestamp("2022-02-03"))),
}


def partial_corr(y, x, Z) -> float:
    """Pearson r of OLS residuals of y and x on Z (with intercept)."""
    y, x, Z = np.asarray(y, float), np.asarray(x, float), np.asarray(Z, float)
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(Z).all(axis=1)
    if ok.sum() < 30:
        return float("nan")
    y, x, Z = y[ok], x[ok], Z[ok]
    A = np.column_stack([np.ones(len(Z)), Z])
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    if ry.std() == 0 or rx.std() == 0:
        return float("nan")
    return float(np.corrcoef(ry, rx)[0, 1])


def cluster_bootstrap_pc(y, x, Z, clusters, n_boot=1000, seed=480):
    """95% interval for the partial correlation, resampling whole clusters."""
    y, x, Z = np.asarray(y, float), np.asarray(x, float), np.asarray(Z, float)
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(Z).all(axis=1)
    y, x, Z, c = y[ok], x[ok], Z[ok], np.asarray(clusters)[ok]
    uniq = np.unique(c)
    members = [np.flatnonzero(c == u) for u in uniq]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ix = np.concatenate([members[p] for p in pick])
        vals[b] = partial_corr(y[ix], x[ix], Z[ix])
    lo, hi = np.nanquantile(vals, [0.025, 0.975])
    return float(lo), float(hi), int(ok.sum())


def lag_curves(sdi: pd.DataFrame, timeline: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = sdi[["t", "sdi"]].copy()
    d["day"] = pd.to_datetime(d["t"]).dt.floor("D")
    tl = timeline.copy()
    tl["Timestamp"] = _to_naive(tl["Timestamp"]).astype("datetime64[ns]")
    tl["day"] = tl["Timestamp"].dt.floor("D")
    kp_day = tl.groupby("day")["Kp"].max()
    daily = d.groupby("day")["sdi"].median().to_frame().join(kp_day, how="inner").dropna()
    daily = daily.asfreq("D")
    rows = []
    for lag in range(-7, 8):
        r = daily["sdi"].corr(daily["Kp"].shift(lag))
        rows.append({"lag_days": lag, "r": float(r)})
    # 12 h: ap mean over (t-12h, t]
    ap = tl.set_index("Timestamp")["ap_index_nT"].sort_index().rolling("12h", closed="right").mean()
    s = sdi.set_index(pd.to_datetime(sdi["t"]).astype("datetime64[ns]"))["sdi"]
    ap_b = ap.reindex(s.index, method="ffill")
    rows12 = []
    for k in range(-10, 11):
        rows12.append({"lag_hours": 12 * k, "r": float(s.corr(ap_b.shift(k)))})
    return pd.DataFrame(rows), pd.DataFrame(rows12)


def storm_events(timeline: pd.DataFrame, kp_min: float = 6.0, sep_days: float = 7.0,
                 span=(pd.Timestamp("2020-02-01"), pd.Timestamp("2024-12-20"))) -> list[pd.Timestamp]:
    """Kp peaks >= kp_min, at least sep_days apart (greedy by Kp), inside the SDI span."""
    tl = timeline.copy()
    tl["Timestamp"] = _to_naive(tl["Timestamp"]).astype("datetime64[ns]")
    tl = tl.loc[(tl["Timestamp"] >= span[0]) & (tl["Timestamp"] <= span[1])]
    cand = tl.loc[tl["Kp"] >= kp_min].sort_values(["Kp", "Timestamp"], ascending=[False, True])
    picked: list[pd.Timestamp] = []
    for ts in cand["Timestamp"]:
        if all(abs((ts - p).total_seconds()) > sep_days * 86400 for p in picked):
            picked.append(ts)
    # first hour of each event's maximum
    out = []
    for p in picked:
        w = tl.loc[(tl["Timestamp"] >= p - pd.Timedelta(days=2)) & (tl["Timestamp"] <= p + pd.Timedelta(days=2))]
        out.append(w.loc[w["Kp"].idxmax(), "Timestamp"])
    return sorted(out)


def superposed_epoch(sdi: pd.DataFrame, events: list[pd.Timestamp], before_bins: int = 6,
                     after_bins: int = 14) -> pd.DataFrame:
    """SDI around each Kp peak (12 h bins), minus its own pre-storm median ([-3 d, -0.5 d])."""
    s = sdi.set_index(pd.to_datetime(sdi["t"]).astype("datetime64[ns]"))["sdi"].sort_index()
    rows = []
    for e in events:
        anchor = e.ceil("12h")   # first bin end at or after the peak hour
        ks = np.arange(-before_bins, after_bins + 1)
        ts = anchor + pd.to_timedelta(12 * ks, unit="h")
        v = s.reindex(ts).to_numpy()
        pre = v[ks <= -1]
        base = np.nanmedian(pre) if np.isfinite(pre).sum() >= 3 else np.nan
        for k, val in zip(ks, v):
            rows.append({"event": str(e), "hours": 12 * int(k), "value": val - base})
    return pd.DataFrame(rows)


def sea_summary(sea: pd.DataFrame) -> dict:
    m = sea.groupby("hours")["value"].agg(["mean", "median", "count"])
    m = m.loc[m["count"] >= 3]
    if m.empty or m["mean"].isna().all():
        return {"sea_peak_h": np.nan, "sea_peak": np.nan, "sea_half_h": np.nan, "sea_n_events": 0}
    peak_h = int(m["mean"].idxmax())
    peak = float(m["mean"].max())
    after = m.loc[m.index >= 0]
    half = after.loc[after["mean"] >= 0.5 * peak]
    return {"sea_peak_h": peak_h, "sea_peak": peak,
            "sea_half_h": int(half.index[0]) if len(half) else np.nan,
            "sea_n_events": int(sea.loc[sea["value"].notna(), "event"].nunique())}


def storm_response(sdi: pd.DataFrame, timeline: pd.DataFrame) -> dict:
    out = {}
    tl = timeline.copy()
    tl["Timestamp"] = _to_naive(tl["Timestamp"]).astype("datetime64[ns]")
    t = pd.to_datetime(sdi["t"])
    for name, ((s0, s1), (q0, q1)) in EVENTS.items():
        w = sdi.loc[(t >= s0) & (t <= s1)]
        q = sdi.loc[(t >= q0) & (t < q1), "sdi"]
        kw = tl.loc[(tl["Timestamp"] >= s0) & (tl["Timestamp"] <= s1)]
        kp_peak_t = kw.loc[kw["Kp"].idxmax(), "Timestamp"] if len(kw) else pd.NaT
        if w["sdi"].notna().any():
            i = w["sdi"].idxmax()
            peak, peak_t = float(w.loc[i, "sdi"]), pd.Timestamp(w.loc[i, "t"])
        else:
            peak, peak_t = np.nan, pd.NaT
        qm = float(q.median()) if q.notna().any() else np.nan
        # first bin after the Kp peak where the SDI exceeds half its event amplitude
        half_t = pd.NaT
        if np.isfinite(peak) and np.isfinite(qm):
            after = w.loc[pd.to_datetime(w["t"]) >= kp_peak_t - pd.Timedelta(hours=24)]
            hit = after.loc[after["sdi"] >= qm + 0.5 * (peak - qm)]
            if len(hit):
                half_t = pd.Timestamp(hit["t"].iloc[0])
        out[f"{name}_amp"] = peak - qm
        out[f"{name}_peak_minus_kp_h"] = (peak_t - kp_peak_t).total_seconds() / 3600 if pd.notna(peak_t) else np.nan
        out[f"{name}_half_minus_kp_h"] = (half_t - kp_peak_t).total_seconds() / 3600 if pd.notna(half_t) else np.nan
        out[f"{name}_kp_peak_t"] = str(kp_peak_t)
    return out


def quiet_noise(sdi: pd.DataFrame, timeline: pd.DataFrame) -> dict:
    tl = timeline.copy()
    tl["Timestamp"] = _to_naive(tl["Timestamp"]).astype("datetime64[ns]")
    kp72 = tl.set_index("Timestamp")["Kp"].sort_index().rolling("72h", closed="right").max()
    s = sdi.set_index(pd.to_datetime(sdi["t"]).astype("datetime64[ns]"))["sdi"]
    k = kp72.reindex(s.index, method="ffill")
    q = s[(k < 3)].dropna()
    dq = s.diff()[(k < 3)].dropna()
    return {
        "quiet_std": float(q.std()),
        "quiet_robust_std": float(1.4826 * (q - q.median()).abs().median()),
        "quiet_diff_robust_std": float(1.4826 * (dq - dq.median()).abs().median()),
        "quiet_n": int(len(q)),
    }


def sample_frame() -> tuple[pd.DataFrame, set, set]:
    """Track B samples with OMNI2 at t0, y_early (first 6 h) and the satellite/time labels."""
    idx = build_index()
    split = make_track_split(idx, "B", drop_same_day_swarm_a=False)
    tr, te = set(split["roles"]["train"]), set(split["roles"]["test"])
    used = idx.loc[idx["file_id"].isin(tr | te) & ~idx["orphan_density"]].copy().reset_index(drop=True)
    timeline = pd.read_parquet(TIMELINE_PATH)
    omni = lookup_omni_at_t0(build_omni_feature_frame(timeline), used["t0"])
    samp = pd.concat([used[["file_id", "satellite", "t0", "year"]].reset_index(drop=True),
                      omni[OMNI_COLS].reset_index(drop=True)], axis=1)
    cache = pd.read_parquet(CACHE_PATH, columns=["file_id", "Timestamp", "y_log_resid"])
    cache = cache.loc[cache["file_id"].isin(set(used["file_id"]))]
    cache = cache.merge(used[["file_id", "t0"]], on="file_id")
    dt_h = (pd.to_datetime(cache["Timestamp"]) - pd.to_datetime(cache["t0"])).dt.total_seconds() / 3600
    samp["y_early"] = samp["file_id"].map(cache.loc[dt_h <= 6].groupby("file_id")["y_log_resid"].median())
    samp["week"] = pd.to_datetime(samp["t0"]).dt.to_period("W").astype(str)
    tl = timeline.set_index(pd.to_datetime(timeline["Timestamp"])).sort_index()
    samp["kp_fwd_max"] = [float(tl.loc[t: t + pd.Timedelta(hours=71), "Kp"].max()) for t in pd.to_datetime(samp["t0"])]
    samp["role"] = np.where(samp["file_id"].isin(te), "test", "train")
    return samp, tr, te


def attach_at_t0(samp: pd.DataFrame, sdi: pd.DataFrame, col: str = "sdi") -> np.ndarray:
    left = pd.DataFrame({"t0": pd.to_datetime(samp["t0"]).astype("datetime64[ns]"), "_i": np.arange(len(samp))})
    right = sdi[["t", col]].copy()
    right["t"] = pd.to_datetime(right["t"]).astype("datetime64[ns]")
    # like lookup_sdi_at_t0: the last bin <= t0 even if its value is NaN (no back-fill)
    right = right.dropna(subset=["t"]).sort_values("t")
    j = pd.merge_asof(left.sort_values("t0"), right, left_on="t0", right_on="t", direction="backward")
    if (j["t"].notna() & (j["t"] > j["t0"])).any():
        raise RuntimeError("SDI bin after t0")
    return j.sort_values("_i")[col].to_numpy()


def load_series(name: str) -> pd.DataFrame:
    if name == "ols7_orig":
        d = pd.read_parquet(SDI_ORIG_PATH)
        d["t"] = pd.to_datetime(d["t"]).astype("datetime64[ns]")
        return d
    return pd.read_parquet(Path(OUT_DIR) / f"sdi_{name}.parquet")


def evaluate(names: list[str] | None = None, n_boot: int = 1000) -> pd.DataFrame:
    names = names or ["ols7_orig", *[n for n in ESTIMATORS if (Path(OUT_DIR) / f"sdi_{n}.parquet").exists()],
                      *sorted(p.stem[4:] for p in Path(OUT_DIR).glob("sdi_*.parquet")
                              if p.stem[4:] not in ESTIMATORS)]
    timeline = pd.read_parquet(TIMELINE_PATH)
    print("building Track B sample frame ...", flush=True)
    samp, _, _ = sample_frame()
    events = storm_events(timeline)
    print(f"superposed-epoch storms (Kp >= 6, >= 7 d apart): {len(events)}", flush=True)
    sea_rows = []
    Z = samp[OMNI_COLS].to_numpy()
    rows, lag_rows = [], []
    for n in names:
        sdi = load_series(n)
        lag_d, lag_h = lag_curves(sdi, timeline)
        best_d = lag_d.loc[lag_d["r"].idxmax()]
        best_h = lag_h.loc[lag_h["r"].idxmax()]
        row = {"estimator": n,
               "kp_lag_best_days": int(best_d["lag_days"]), "kp_r_best": float(best_d["r"]),
               "kp_r_lag0": float(lag_d.loc[lag_d["lag_days"] == 0, "r"].iloc[0]),
               "ap_lag_best_h": int(best_h["lag_hours"]), "ap_r_best": float(best_h["r"]),
               "ap_r_lag0": float(lag_h.loc[lag_h["lag_hours"] == 0, "r"].iloc[0])}
        row.update(storm_response(sdi, timeline))
        row.update(quiet_noise(sdi, timeline))
        sea = superposed_epoch(sdi, events)
        row.update(sea_summary(sea))
        sea["estimator"] = n
        sea_rows.append(sea)
        row["gannon_snr"] = row["gannon_amp"] / row["quiet_std"] if row["quiet_std"] else np.nan
        x = attach_at_t0(samp, sdi)
        for role, m in (("all", np.ones(len(samp), bool)), ("train", samp["role"].eq("train").to_numpy()),
                        ("test", samp["role"].eq("test").to_numpy()),
                        ("storm", (samp["kp_fwd_max"] >= 5).to_numpy())):
            row[f"raw_r_{role}"] = float(pd.Series(x[m]).corr(samp.loc[m, "y_early"].reset_index(drop=True)))
            row[f"partial_{role}"] = partial_corr(samp.loc[m, "y_early"], x[m], Z[m])
            lo, hi, nn = cluster_bootstrap_pc(samp.loc[m, "y_early"], x[m], Z[m], samp.loc[m, "week"], n_boot=n_boot)
            row[f"partial_{role}_lo"], row[f"partial_{role}_hi"], row[f"n_{role}"] = lo, hi, nn
        rows.append(row)
        for _, r in lag_d.iterrows():
            lag_rows.append({"estimator": n, "kind": "kp_daily", "lag": r["lag_days"], "r": r["r"]})
        for _, r in lag_h.iterrows():
            lag_rows.append({"estimator": n, "kind": "ap_12h", "lag": r["lag_hours"], "r": r["r"]})
        print(f"{n:12s} lag {row['kp_lag_best_days']:+d} d (r {row['kp_r_best']:.3f}; lag0 {row['kp_r_lag0']:.3f})  "
              f"ap {row['ap_lag_best_h']:+d} h  Gannon amp {row['gannon_amp']:.2f} @ {row['gannon_peak_minus_kp_h']:+.0f} h "
              f"(half {row['gannon_half_minus_kp_h']:+.0f} h)  SEA peak {row['sea_peak_h']:+} h amp {row['sea_peak']:.2f}  noise {row['quiet_std']:.2f}  SNR {row['gannon_snr']:.1f}  "
              f"partial all {row['partial_all']:+.3f} [{row['partial_all_lo']:+.3f},{row['partial_all_hi']:+.3f}] "
              f"train {row['partial_train']:+.3f} test {row['partial_test']:+.3f} storm {row['partial_storm']:+.3f}",
              flush=True)
    out = pd.DataFrame(rows)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(METRICS_PATH, index=False)
    pd.DataFrame(lag_rows).to_csv(LAGS_PATH, index=False)
    pd.concat(sea_rows).to_csv(SEA_PATH, index=False)
    print(f"wrote {METRICS_PATH} and {LAGS_PATH}", flush=True)
    return out


# ------------------------------------------------- storm-time context (analysis only)

MANEUVER_SEA_PATH = REPO / "results" / "sdi_maneuver_superposed.csv"
DENSITY_SEA_PATH = REPO / "results" / "density_superposed.csv"


def maneuver_superposed(events: list[pd.Timestamp] | None = None) -> pd.DataFrame:
    """Shell-epoch maneuver-mask rates and median epoch-to-epoch decay, by day relative to each Kp peak."""
    from src.starlink.inspect import load_gp
    from src.starlink.sdi import SHELL_ALT_KM, mask_maneuvers
    timeline = pd.read_parquet(TIMELINE_PATH)
    events = events or storm_events(timeline)
    gp = mask_maneuvers(load_gp())
    s = gp.loc[(gp["alt_km"] >= SHELL_ALT_KM[0]) & (gp["alt_km"] <= SHELL_ALT_KM[1])].copy()
    s["EPOCH"] = _to_naive(s["EPOCH"]).astype("datetime64[ns]")
    parts = []
    for e in events:
        w = s.loc[(s["EPOCH"] >= e - pd.Timedelta(days=4)) & (s["EPOCH"] < e + pd.Timedelta(days=8))].copy()
        w["day"] = np.floor((w["EPOCH"] - e).dt.total_seconds() / 86400).astype(int)
        w["event"] = str(e)
        parts.append(w)
    w = pd.concat(parts)
    g = w.groupby("day")
    out = pd.DataFrame({
        "masked": g["masked"].mean(), "burn": g["mask_burn"].mean(), "rise": g["mask_rise"].mean(),
        "bstar_sign": g["mask_bstar_sign"].mean(), "bstar_out": g["mask_bstar_out"].mean(),
        "maneuver": g.apply(lambda x: float((x["mask_burn"] | x["mask_rise"]).mean())),
        "median_decay_all_m_day": g["drag_m_day"].median(),
        "median_decay_clean_m_day": w.loc[~w["masked"]].groupby("day")["drag_m_day"].median(),
        "n_epochs": g.size(), "n_events": g["event"].nunique(),
    }).reset_index()
    # per-event spread of the masked fraction
    pe = w.groupby(["event", "day"])["masked"].mean().unstack("day")
    out["masked_event_q25"] = out["day"].map(pe.quantile(0.25))
    out["masked_event_q75"] = out["day"].map(pe.quantile(0.75))
    out.to_csv(MANEUVER_SEA_PATH, index=False)
    return out


def density_superposed(events: list[pd.Timestamp] | None = None) -> pd.DataFrame:
    """Observed MSIS error log(rho_obs/rho_msis) around the same storms (median over all STORM-AI rows per 12 h)."""
    timeline = pd.read_parquet(TIMELINE_PATH)
    events = events or storm_events(timeline)
    c = pd.read_parquet(CACHE_PATH, columns=["Timestamp", "y_log_resid"])
    c["Timestamp"] = pd.to_datetime(c["Timestamp"]).astype("datetime64[ns]")
    c = c.loc[c["Timestamp"] >= pd.Timestamp("2020-01-01")]
    c["t"] = c["Timestamp"].dt.ceil("12h")
    series = c.groupby("t")["y_log_resid"].median().rename("sdi").reset_index()   # reuse SEA code
    sea = superposed_epoch(series, events)
    sea.to_csv(DENSITY_SEA_PATH, index=False)
    return sea


MODEL_RESID_PATH = REPO / "results" / "sdi_estimators_model_resid.csv"


def model_residual_corr(names: list[str] | None = None, n_boot: int = 1000) -> pd.DataFrame:
    """Correlation of each SDI at t0 with what the no-SDI LightGBM gets wrong on the Track B test set.

    e_early = median over the first 6 h of (y - y_hat), averaged over the five
    no-SDI seeds (results/track_b_nosdi_early_error.csv, official split). If an
    SDI carried information the model lacks, it should correlate with e_early.
    """
    err = pd.read_csv(REPO / "results" / "track_b_nosdi_early_error.csv")
    err = err.loc[err["split"] == "official"].groupby("file_id")["e_early"].mean()
    samp, _, _ = sample_frame()
    samp = samp.loc[samp["role"] == "test"].reset_index(drop=True)
    samp["e_early"] = samp["file_id"].map(err)
    Z = samp[OMNI_COLS].to_numpy()
    names = names or list(pd.read_csv(METRICS_PATH)["estimator"])
    rows = []
    for n in names:
        x = attach_at_t0(samp, load_series(n))
        row = {"estimator": n}
        for role, m in (("test", np.ones(len(samp), bool)), ("test_storm", (samp["kp_fwd_max"] >= 5).to_numpy()),
                        ("test_2024", (samp["year"] == 2024).to_numpy())):
            xs, es = pd.Series(x[m]), samp.loc[m, "e_early"].reset_index(drop=True)
            ok = xs.notna() & es.notna()
            row[f"r_model_err_{role}"] = float(xs[ok].corr(es[ok]))
            # CI for r: partial on an empty control set = plain r; reuse the cluster bootstrap
            lo, hi, nn = cluster_bootstrap_pc(es, x[m], np.zeros((m.sum(), 0)), samp.loc[m, "week"], n_boot=n_boot)
            row[f"r_model_err_{role}_lo"], row[f"r_model_err_{role}_hi"], row[f"n_{role}"] = lo, hi, nn
        rows.append(row)
        print(f"{n:16s} r(model err, test) {row['r_model_err_test']:+.3f} [{row['r_model_err_test_lo']:+.3f},"
              f"{row['r_model_err_test_hi']:+.3f}]  storm {row['r_model_err_test_storm']:+.3f}  "
              f"2024 {row['r_model_err_test_2024']:+.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(MODEL_RESID_PATH, index=False)
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="*", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--context", action="store_true", help="only the maneuver and density superposed epochs")
    p.add_argument("--model-resid", action="store_true", help="only the no-SDI model-error correlations")
    a = p.parse_args()
    if a.model_resid:
        model_residual_corr(a.names, a.n_boot)
    elif a.context:
        print(maneuver_superposed().round(3).to_string(index=False))
        print(density_superposed().groupby("hours")["value"].agg(["mean", "median", "count"]).round(3).to_string())
    else:
        evaluate(a.names, a.n_boot)
