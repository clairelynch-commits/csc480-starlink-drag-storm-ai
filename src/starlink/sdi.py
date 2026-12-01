"""Starlink Drag Index (SDI) from public TLE / GP history.

Forecast-valid: a value at time t uses only TLE epochs <= t. Maneuvers are
masked (SMA rises, non-negative da/dt, non-physical B*). The epoch *after*
a burn may also be dropped (past-valid once both TLEs exist); the epoch
*before* a burn is kept, because masking it would use a future TLE.
Each satellite is normalized to a trailing 27-day quiet baseline
(rolling closed="left") before the constellation median is taken.

Drag at each 12 h bin end is the 7-day trailing OLS slope of semi-major
axis (m/day, sign flipped so decay is positive). That window is much
less noisy than epoch-to-epoch da/dt, but it lags storms by a few days,
so event response is reported as the week *peak* as well as the week
median. The Feb 2022 failed Starlinks were near insertion (~210 km), not
in this 530-565 km shell; the operational-shell response is expected to
be weaker than Gannon.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.starlink.inspect import GP_PATH, REPO, add_deltas, load_gp

TIMELINE_PATH = REPO / "data" / "interim" / "omni2_timeline.parquet"
CACHE_PATH = REPO / "data" / "interim" / "msis_prior.parquet"
OUT_PATH = REPO / "data" / "interim" / "sdi.parquet"
FIG_PATH = REPO / "reports" / "figures" / "starlink_sdi.png"
NUMBERS_PATH = REPO / "reports" / "data_numbers.json"

# Config (override on the CLI or function call)
BURN_DA_KM = 0.3
RISE_DADT_KM_DAY = 0.05          # station-keeping / orbit raising
BSTAR_MIN = 0.0
BSTAR_MAD_K = 8.0                # per-satellite robust B* outlier
SHELL_ALT_KM = (530.0, 565.0)
MIN_DT_DAY = 0.1                 # ignore tiny epoch gaps (noisy da/dt)
BIN = "12h"
SLOPE_DAYS = 7                   # trailing linear fit of a; epoch-to-epoch da/dt is too noisy
SLOPE_MIN_POINTS = 4
QUIET_KP = 4.0
BASELINE_DAYS = 27
ADJACENT_MASK = True             # also mask epochs next to a burn
GANNON = (pd.Timestamp("2024-05-10"), pd.Timestamp("2024-05-17"))
GANNON_QUIET = (pd.Timestamp("2024-04-26"), pd.Timestamp("2024-05-10"))
FEB2022 = (pd.Timestamp("2022-02-03"), pd.Timestamp("2022-02-10"))
FEB2022_QUIET = (pd.Timestamp("2022-01-20"), pd.Timestamp("2022-02-03"))


def _to_naive(ts: pd.Series) -> pd.Series:
    t = pd.to_datetime(ts)
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    return t


def mask_maneuvers(gp: pd.DataFrame, burn_da_km: float = BURN_DA_KM,
                   rise_dadt: float = RISE_DADT_KM_DAY, bstar_min: float = BSTAR_MIN,
                   bstar_mad_k: float = BSTAR_MAD_K, min_dt_day: float = MIN_DT_DAY,
                   adjacent: bool = ADJACENT_MASK) -> pd.DataFrame:
    """Add boolean mask columns. `masked` is True where the epoch should be dropped."""
    g = add_deltas(gp)
    # robust per-satellite B* outliers (positive tail and non-physical sign)
    med = g.groupby("NORAD_CAT_ID")["BSTAR"].transform("median")
    mad = g.groupby("NORAD_CAT_ID")["BSTAR"].transform(lambda s: (s - s.median()).abs().median())
    mad = mad.replace(0, np.nan)
    g["mask_burn"] = g["da_km"] > burn_da_km
    g["mask_rise"] = g["dadt_km_day"] >= rise_dadt
    g["mask_bstar_sign"] = g["BSTAR"] <= bstar_min
    g["mask_bstar_out"] = (g["BSTAR"] - med).abs() > (bstar_mad_k * 1.4826 * mad)
    g["mask_short_dt"] = g["dt_day"].notna() & (g["dt_day"] < min_dt_day)
    core = g["mask_burn"] | g["mask_rise"] | g["mask_bstar_sign"] | g["mask_bstar_out"]
    if adjacent:
        # shift(1) = previous epoch was a burn (already observed).
        # Do not shift(-1): that would drop a pre-burn TLE using a future epoch.
        grp = g.groupby("NORAD_CAT_ID")
        core = core | grp["mask_burn"].shift(1, fill_value=False)
    g["masked"] = core | g["mask_short_dt"] | g["dadt_km_day"].isna()
    # drag rate: positive when the orbit is decaying, in m/day
    g["drag_m_day"] = -g["dadt_km_day"] * 1000.0
    return g


def _daily_kp_dst(timeline: pd.DataFrame) -> pd.DataFrame:
    t = timeline.copy()
    t["Timestamp"] = _to_naive(t["Timestamp"])
    t["day"] = t["Timestamp"].dt.floor("D")
    return t.groupby("day").agg(kp_max=("Kp", "max"), dst_min=("Dst_index_nT", "min")).reset_index()


def _days_since(ts: pd.Series | pd.DatetimeIndex, origin: pd.Timestamp) -> np.ndarray:
    """UTC-naive timestamps as float days since origin (no timezone conversion)."""
    delta = pd.to_datetime(ts) - pd.Timestamp(origin)
    return delta.dt.total_seconds().to_numpy() / 86400.0 if hasattr(delta, "dt") else delta.total_seconds().to_numpy() / 86400.0


def _window_slopes(ep_days: np.ndarray, a_km: np.ndarray, t_days: np.ndarray,
                   window_days: float, min_points: int, min_span_days: float = 1.5):
    """OLS slope of a (km/day) on (t-window, t] for every bin end. Forecast-valid by construction."""
    slopes = np.full(len(t_days), np.nan)
    npts = np.zeros(len(t_days), dtype=np.int32)
    # searchsorted: left is first epoch > t-window; right is first epoch > t, so slice is (t-w, t]
    left = np.searchsorted(ep_days, t_days - window_days, side="right")
    right = np.searchsorted(ep_days, t_days, side="right")
    for i, (lo, hi) in enumerate(zip(left, right)):
        # hi is an exclusive index into a sorted epoch array; every epoch in [lo, hi) is <= t
        n = hi - lo
        npts[i] = n
        if n < min_points:
            continue
        x = ep_days[lo:hi] - t_days[i]
        y = a_km[lo:hi]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < min_points:
            continue
        x, y = x[ok], y[ok]
        if (x.max() - x.min()) < min_span_days:
            continue
        x0 = x - x.mean()
        den = float(np.dot(x0, x0))
        if den <= 0:
            continue
        slopes[i] = float(np.dot(x0, y - y.mean()) / den)
        # last check: no point in the window is after the bin end (floating-point guard)
        if x.max() > 1e-12:
            raise RuntimeError("forecast-validity violation: epoch after bin end")
    return slopes, npts


def _window_medians(ep_days: np.ndarray, values: np.ndarray, t_days: np.ndarray,
                   window_days: float) -> np.ndarray:
    out = np.full(len(t_days), np.nan)
    left = np.searchsorted(ep_days, t_days - window_days, side="right")
    right = np.searchsorted(ep_days, t_days, side="right")
    for i, (lo, hi) in enumerate(zip(left, right)):
        y = values[lo:hi]
        y = y[np.isfinite(y)]
        if y.size:
            out[i] = float(np.median(y))
    return out


def _sat_bin_series(gp: pd.DataFrame, bin_size: str = BIN,
                    shell_alt: tuple[float, float] = SHELL_ALT_KM,
                    slope_days: float = SLOPE_DAYS,
                    min_points: int = SLOPE_MIN_POINTS) -> pd.DataFrame:
    """One row per satellite and time bin. Bin label is the bin *end* (forecast-valid).

    Drag rate is the trailing `slope_days`-day OLS slope of semi-major axis
    (epochs in (t-window, t] only). Epoch-to-epoch da/dt is too noisy for a
    constellation index (daily IQR was ~±20 m/day in the first-look check).
    """
    s = gp.copy()
    s["EPOCH"] = _to_naive(s["EPOCH"])
    lo, hi = shell_alt
    s = s.loc[(s["alt_km"] >= lo) & (s["alt_km"] <= hi)]
    origin = pd.Timestamp("2000-01-01")
    parts = []
    for norad, g in s.groupby("NORAD_CAT_ID", sort=False):
        g = g.sort_values("EPOCH")
        t0, t1 = g["EPOCH"].iloc[0].ceil(bin_size), g["EPOCH"].iloc[-1].ceil(bin_size)
        times = pd.date_range(t0, t1, freq=bin_size)
        t_days = _days_since(times, origin)
        ep_days = _days_since(g["EPOCH"], origin)
        a = g["a_km"].to_numpy(dtype=float)
        bstar = g["BSTAR"].to_numpy(dtype=float)
        alt = g["alt_km"].to_numpy(dtype=float)
        clean = ~g["masked"].to_numpy(dtype=bool)
        # masked-out slope (SDI) and all-epoch slope (ablation), same window
        slope_c, n_c = _window_slopes(ep_days[clean], a[clean], t_days, slope_days, min_points)
        slope_u, n_u = _window_slopes(ep_days, a, t_days, slope_days, min_points)
        parts.append(pd.DataFrame({
            "NORAD_CAT_ID": np.int32(norad),
            "t": times,
            "drag_clean": np.where(np.isfinite(slope_c), -slope_c * 1000.0, np.nan),
            "drag_m_day": np.where(np.isfinite(slope_u), -slope_u * 1000.0, np.nan),
            "bstar_clean": _window_medians(ep_days[clean], bstar[clean], t_days, slope_days),
            "alt_km": _window_medians(ep_days[clean], alt[clean], t_days, slope_days),
            "n_unmasked": n_c,
            "n_epochs": n_u,
        }))
    out = pd.concat(parts, ignore_index=True)
    out["usable"] = out["n_unmasked"] >= min_points
    return out


def _add_quiet_baseline(sat_bin: pd.DataFrame, daily_sw: pd.DataFrame,
                        baseline_days: int = BASELINE_DAYS, quiet_kp: float = QUIET_KP) -> pd.DataFrame:
    """Trailing quiet baseline per satellite, using only past bins (closed='left')."""
    out = sat_bin.sort_values(["NORAD_CAT_ID", "t"]).copy()
    out["day"] = out["t"].dt.floor("D")
    out = out.merge(daily_sw, on="day", how="left")
    out["quiet"] = out["usable"] & (out["kp_max"] < quiet_kp)
    win = f"{baseline_days}D"

    def _roll(g: pd.DataFrame) -> pd.DataFrame:
        g = g.set_index("t")
        drag = g["drag_clean"].where(g["quiet"])
        bstar = g["bstar_clean"].where(g["quiet"])
        # fallback: any unmasked past values if quiet window is empty
        drag_any = g["drag_clean"].where(g["usable"])
        bstar_any = g["bstar_clean"].where(g["usable"])
        g["drag_base"] = drag.rolling(win, closed="left", min_periods=4).median()
        g["bstar_base"] = bstar.rolling(win, closed="left", min_periods=4).median()
        fb_d = drag_any.rolling(win, closed="left", min_periods=4).median()
        fb_b = bstar_any.rolling(win, closed="left", min_periods=4).median()
        g["drag_base"] = g["drag_base"].fillna(fb_d)
        g["bstar_base"] = g["bstar_base"].fillna(fb_b)
        g["drag_anom"] = g["drag_clean"] - g["drag_base"]
        g["bstar_anom"] = g["bstar_clean"] - g["bstar_base"]
        return g.reset_index()

    parts = [_roll(g) for _, g in out.groupby("NORAD_CAT_ID", sort=False)]
    return pd.concat(parts, ignore_index=True)


def aggregate_sdi(sat_bin: pd.DataFrame) -> pd.DataFrame:
    """Constellation SDI at each bin end, with and without maneuver masking."""
    def _agg(df: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
        g = df.groupby("t")[col]
        a = g.agg(median="median",
                  q25=lambda x: x.quantile(0.25),
                  q75=lambda x: x.quantile(0.75),
                  n="size").reset_index()
        a.columns = ["t", f"{prefix}", f"{prefix}_q25", f"{prefix}_q75", f"{prefix}_n"]
        return a

    clean = sat_bin.loc[sat_bin["usable"]]
    raw = sat_bin.copy()  # includes masked bins (uses all-epoch median drag)
    out = _agg(clean, "drag_anom", "sdi")
    out = out.merge(_agg(clean, "drag_clean", "sdi_raw"), on="t", how="outer")
    out = out.merge(_agg(clean, "bstar_anom", "sdi_bstar"), on="t", how="outer")
    # unmasked: every shell satellite-bin, no maneuver filter (shows why masking matters)
    # drag_m_day is the all-epoch median in the bin (includes burns)
    un = _agg(raw, "drag_m_day", "sdi_unmasked")
    out = out.merge(un, on="t", how="outer")
    # attach space weather at the bin
    sw = sat_bin.drop_duplicates("t")[["t", "kp_max", "dst_min"]]
    out = out.merge(sw, on="t", how="left")
    return out.sort_values("t").reset_index(drop=True)


def _storm_ai_daily(cache: pd.DataFrame, idx: pd.DataFrame) -> pd.DataFrame:
    m = cache.merge(idx[["file_id", "satellite"]], on="file_id", how="left")
    m = m.loc[m["satellite"].isin(["Swarm-A", "Swarm-B", "Swarm-C", "GRACE-FO1"])]
    m["day"] = _to_naive(m["Timestamp"]).dt.floor("D")
    m["ratio"] = m["rho_obs"] / m["rho_msis"]
    rows = []
    for sat, g in m.groupby("satellite"):
        d = g.groupby("day").agg(y_med=("y_log_resid", "median"),
                                 ratio_med=("ratio", "median"),
                                 n=("file_id", "size")).reset_index()
        d["satellite"] = sat
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _corr(a: pd.Series, b: pd.Series) -> dict:
    x = pd.concat([a, b], axis=1).dropna()
    if len(x) < 10:
        return {"pearson": np.nan, "spearman": np.nan, "n": int(len(x))}
    return {
        "pearson": float(x.iloc[:, 0].corr(x.iloc[:, 1], method="pearson")),
        "spearman": float(x.iloc[:, 0].corr(x.iloc[:, 1], method="spearman")),
        "n": int(len(x)),
    }


def _window_median(sdi: pd.DataFrame, col: str, start: pd.Timestamp, end: pd.Timestamp) -> float:
    w = sdi.loc[(sdi["t"] >= start) & (sdi["t"] < end), col]
    return float(w.median()) if w.notna().any() else np.nan


def _window_peak(sdi: pd.DataFrame, col: str, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Max in [start, end], inclusive of the week-end bin label."""
    w = sdi.loc[(sdi["t"] >= start) & (sdi["t"] <= end), col]
    return float(w.max()) if w.notna().any() else np.nan


def validate(sdi: pd.DataFrame, dens_daily: pd.DataFrame) -> dict:
    """Correlations and storm-window response, with vs without maneuver masking."""
    d = sdi.copy()
    d["day"] = d["t"].dt.floor("D")
    daily = d.groupby("day").agg(sdi=("sdi", "median"), sdi_raw=("sdi_raw", "median"),
                                 sdi_unmasked=("sdi_unmasked", "median"),
                                 sdi_bstar=("sdi_bstar", "median"),
                                 kp_max=("kp_max", "max"), dst_min=("dst_min", "min"),
                                 n=("sdi_n", "median")).reset_index()
    weekly = daily.set_index("day").resample("7D").median(numeric_only=True)
    storm = daily.loc[daily["kp_max"] >= 5]
    out = {
        "sdi_corr_kp": _corr(daily["sdi"], daily["kp_max"]),
        "sdi_corr_dst": _corr(daily["sdi"], daily["dst_min"]),
        "sdi_corr_kp_weekly": _corr(weekly["sdi"], weekly["kp_max"]),
        "sdi_corr_dst_weekly": _corr(weekly["sdi"], weekly["dst_min"]),
        "sdi_corr_kp_stormdays": _corr(storm["sdi"], storm["kp_max"]),
        "sdi_corr_dst_stormdays": _corr(storm["sdi"], storm["dst_min"]),
        "sdi_unmasked_corr_kp": _corr(daily["sdi_unmasked"], daily["kp_max"]),
        "sdi_unmasked_corr_dst": _corr(daily["sdi_unmasked"], daily["dst_min"]),
        "sdi_unmasked_corr_kp_weekly": _corr(weekly["sdi_unmasked"], weekly["kp_max"]),
        "sdi_bstar_corr_kp": _corr(daily["sdi_bstar"], daily["kp_max"]),
        "sdi_gannon_storm_m_day": _window_median(sdi, "sdi", *GANNON),
        "sdi_gannon_quiet_m_day": _window_median(sdi, "sdi", *GANNON_QUIET),
        "sdi_gannon_peak_m_day": _window_peak(sdi, "sdi", *GANNON),
        "sdi_gannon_unmasked_storm_m_day": _window_median(sdi, "sdi_unmasked", *GANNON),
        "sdi_gannon_unmasked_quiet_m_day": _window_median(sdi, "sdi_unmasked", *GANNON_QUIET),
        "sdi_gannon_unmasked_peak_m_day": _window_peak(sdi, "sdi_unmasked", *GANNON),
        "sdi_feb2022_storm_m_day": _window_median(sdi, "sdi", *FEB2022),
        "sdi_feb2022_quiet_m_day": _window_median(sdi, "sdi", *FEB2022_QUIET),
        "sdi_feb2022_peak_m_day": _window_peak(sdi, "sdi", *FEB2022),
        "sdi_feb2022_unmasked_storm_m_day": _window_median(sdi, "sdi_unmasked", *FEB2022),
        "sdi_feb2022_unmasked_quiet_m_day": _window_median(sdi, "sdi_unmasked", *FEB2022_QUIET),
        "sdi_feb2022_unmasked_peak_m_day": _window_peak(sdi, "sdi_unmasked", *FEB2022),
    }
    # density: daily SDI vs daily median residual / ratio, by satellite family
    if dens_daily is not None and len(dens_daily):
        dens_daily = dens_daily.copy()
        dens_daily["day"] = pd.to_datetime(dens_daily["day"])
        family = dens_daily.copy()
        family["family"] = np.where(family["satellite"].str.startswith("Swarm"), "Swarm", "GRACE-FO")
        for name, g in family.groupby("family"):
            med = g.groupby("day").agg(y=("y_med", "median"), ratio=("ratio_med", "median"))
            j = daily.set_index("day").join(med, how="inner")
            out[f"sdi_corr_{name}_y"] = _corr(j["sdi"], j["y"])
            out[f"sdi_corr_{name}_ratio"] = _corr(j["sdi"], j["ratio"])
            out[f"sdi_unmasked_corr_{name}_y"] = _corr(j["sdi_unmasked"], j["y"])
        for sat, g in dens_daily.groupby("satellite"):
            med = g.groupby("day")["y_med"].median()
            j = daily.set_index("day").join(med.rename("y"), how="inner")
            out[f"sdi_corr_{sat}_y"] = _corr(j["sdi"], j["y"])
    # masking impact
    def _amp(storm, quiet):
        if storm is None or quiet is None or not np.isfinite(storm) or not np.isfinite(quiet):
            return np.nan
        return float(storm - quiet)
    # Week-median amplitude understates a lagged 7-day index; peak-minus-quiet is the event metric.
    out["sdi_gannon_median_amplitude_m_day"] = _amp(out["sdi_gannon_storm_m_day"], out["sdi_gannon_quiet_m_day"])
    out["sdi_gannon_amplitude_m_day"] = _amp(out["sdi_gannon_peak_m_day"], out["sdi_gannon_quiet_m_day"])
    out["sdi_gannon_unmasked_median_amplitude_m_day"] = _amp(out["sdi_gannon_unmasked_storm_m_day"],
                                                            out["sdi_gannon_unmasked_quiet_m_day"])
    out["sdi_gannon_unmasked_amplitude_m_day"] = _amp(out["sdi_gannon_unmasked_peak_m_day"],
                                                     out["sdi_gannon_unmasked_quiet_m_day"])
    out["sdi_feb2022_median_amplitude_m_day"] = _amp(out["sdi_feb2022_storm_m_day"], out["sdi_feb2022_quiet_m_day"])
    out["sdi_feb2022_amplitude_m_day"] = _amp(out["sdi_feb2022_peak_m_day"], out["sdi_feb2022_quiet_m_day"])
    out["sdi_feb2022_unmasked_median_amplitude_m_day"] = _amp(out["sdi_feb2022_unmasked_storm_m_day"],
                                                             out["sdi_feb2022_unmasked_quiet_m_day"])
    out["sdi_feb2022_unmasked_amplitude_m_day"] = _amp(out["sdi_feb2022_unmasked_peak_m_day"],
                                                      out["sdi_feb2022_unmasked_quiet_m_day"])
    return out, daily


def plot_sdi(sdi: pd.DataFrame, daily: pd.DataFrame, stats: dict, path: Path = FIG_PATH) -> Path:
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)

    def _panel(ax, start, end, title, ylim=None):
        w = sdi.loc[(sdi["t"] >= start) & (sdi["t"] <= end)]
        ax.plot(w["t"], w["sdi"], color="C0", lw=1.4, label="SDI (masked, quiet-normalized)")
        ax.plot(w["t"], w["sdi_unmasked"], color="C1", lw=1.0, alpha=0.7, label="Unmasked decay (m/day)")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_ylabel("m/day")
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax2 = ax.twinx()
        dw = daily.loc[(daily["day"] >= start) & (daily["day"] <= end)]
        ax2.plot(dw["day"], dw["kp_max"], color="0.35", lw=0.8, ls="--", label="Kp max")
        ax2.set_ylabel("Kp")
        ax2.set_ylim(0, 9.5)
        return ax, ax2

    # Unmasked burns reach |drag| of 10^3 m/day and would squash the overview.
    # Clip to a robust SDI range; storm panels keep autoscale.
    sdi_lo, sdi_hi = np.nanpercentile(sdi["sdi"].to_numpy(), [0.5, 99.5])
    pad = 0.15 * max(1.0, sdi_hi - sdi_lo)
    _panel(axes[0], pd.Timestamp("2020-01-01"), pd.Timestamp("2025-01-01"),
           "Starlink Drag Index (12 h, shell 530–565 km)",
           ylim=(sdi_lo - pad, sdi_hi + pad))
    _panel(axes[1], pd.Timestamp("2024-04-20"), pd.Timestamp("2024-05-25"),
           "Gannon storm (May 2024)")
    axes[1].axvspan(GANNON[0], GANNON[1], color="C3", alpha=0.12, label="Gannon week")
    _panel(axes[2], pd.Timestamp("2022-01-15"), pd.Timestamp("2022-02-20"),
           "February 2022 storm")
    axes[2].axvspan(FEB2022[0], FEB2022[1], color="C3", alpha=0.12, label="Feb 2022 week")

    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[0].right_ax.get_legend_handles_labels() if hasattr(axes[0], "right_ax") else ([], [])
    # twinx doesn't store right_ax; collect from the twin
    # just label panel 0
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    # annotate amplitudes
    g_txt = (f"Gannon peak−quiet: {stats.get('sdi_gannon_amplitude_m_day', np.nan):.1f} m/day  "
             f"(unmasked {stats.get('sdi_gannon_unmasked_amplitude_m_day', np.nan):.1f}; "
             f"week-median Δ {stats.get('sdi_gannon_median_amplitude_m_day', np.nan):.1f})")
    f_txt = (f"Feb 2022 peak−quiet: {stats.get('sdi_feb2022_amplitude_m_day', np.nan):.1f} m/day  "
             f"(unmasked {stats.get('sdi_feb2022_unmasked_amplitude_m_day', np.nan):.1f}; "
             f"week-median Δ {stats.get('sdi_feb2022_median_amplitude_m_day', np.nan):.1f})")
    axes[1].text(0.01, 0.92, g_txt, transform=axes[1].transAxes, fontsize=8, va="top")
    axes[2].text(0.01, 0.92, f_txt, transform=axes[2].transAxes, fontsize=8, va="top")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_sdi(gp_path: Path = GP_PATH, out_path: Path = OUT_PATH,
              fig_path: Path = FIG_PATH, bin_size: str = BIN) -> tuple[pd.DataFrame, dict]:
    print("loading GP history and OMNI2 timeline ...", flush=True)
    gp = load_gp(gp_path)
    n_raw_attr = int(gp.attrs.get("duplicates_dropped", 0))
    gp = mask_maneuvers(gp)
    in_shell = (gp["alt_km"] >= SHELL_ALT_KM[0]) & (gp["alt_km"] <= SHELL_ALT_KM[1])
    frac_masked = float(gp.loc[in_shell, "masked"].mean()) if in_shell.any() else np.nan
    print(f"  {len(gp):,} unique epochs, {n_raw_attr:,} duplicates dropped, "
          f"{gp.NORAD_CAT_ID.nunique()} sats, shell mask rate {frac_masked:.3f}", flush=True)

    timeline = pd.read_parquet(TIMELINE_PATH)
    daily_sw = _daily_kp_dst(timeline)
    sat_bin = _sat_bin_series(gp, bin_size=bin_size)
    sat_bin = _add_quiet_baseline(sat_bin, daily_sw)
    sdi = aggregate_sdi(sat_bin)

    dens_daily = pd.DataFrame()
    if CACHE_PATH.exists():
        from src.data.storm_ai import build_index
        print("correlating with STORM-AI residuals ...", flush=True)
        dens_daily = _storm_ai_daily(pd.read_parquet(CACHE_PATH), build_index())
    stats, daily = validate(sdi, dens_daily)
    stats.update({
        "sdi_bin": bin_size,
        "sdi_slope_days": SLOPE_DAYS,
        "sdi_rows": int(len(sdi)),
        "sdi_sats": int(gp.NORAD_CAT_ID.nunique()),
        "sdi_epochs": int(len(gp)),
        "sdi_dupes_dropped": n_raw_attr,
        "sdi_shell_mask_frac": frac_masked,
        "sdi_shell_frac": float(in_shell.mean()),
        "sdi_usable_bin_frac": float(sat_bin["usable"].mean()),
        "sdi_t_start": str(sdi["t"].min()),
        "sdi_t_end": str(sdi["t"].max()),
    })
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sdi.to_parquet(out_path, index=False)
    fig = plot_sdi(sdi, daily, stats, fig_path)
    print(f"wrote {out_path}  ({len(sdi)} bins) and {fig}", flush=True)
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("_")}, indent=1, default=str), flush=True)
    return sdi, stats


def update_numbers(stats: dict, path: Path = NUMBERS_PATH) -> None:
    path = Path(path)
    N = json.loads(path.read_text()) if path.exists() else {}

    def _flat(prefix, d):
        if not isinstance(d, dict):
            N[prefix] = d
            return
        if set(d) <= {"pearson", "spearman", "n"}:
            N[prefix] = d
            return
        for k, v in d.items():
            N[k] = v

    for k, v in stats.items():
        N[k] = v
    path.write_text(json.dumps(N, indent=1, default=str) + "\n")
    print(f"updated {path}", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", default=BIN)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--fig", type=Path, default=FIG_PATH)
    args = p.parse_args(argv)
    _, stats = build_sdi(out_path=args.out, fig_path=args.fig, bin_size=args.bin)
    update_numbers(stats)


if __name__ == "__main__":
    main()
