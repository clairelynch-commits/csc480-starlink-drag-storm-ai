"""Alternative drag-rate estimators for the Starlink Drag Index (SDI).

The original SDI (src/starlink/sdi.py) estimates each satellite's decay
rate as the OLS slope of semi-major axis over a trailing 7-day window.
OLS assumes the rate is constant inside the window, so a storm that
starts near the window end tilts the line only slightly and the index
peaks ~2 days late. The estimators here treat the rate as time-varying.

Every estimator is causal: the value at a bin end t uses only TLE epochs
<= t (and maneuver flags computed from epochs <= t). Output is a decay
rate in m/day (positive = orbit decaying).

  ols       trailing-window OLS slope (the original estimator)
  ewls      exponentially weighted least-squares slope (half-life h)
  hinge     continuous piecewise-linear fit with one break in the window;
            the most recent segment's slope (BIC picks break vs line)
  quad      local quadratic fit; derivative at the window end
  kalman    local-linear-trend Kalman filter on irregular epochs
            (state: a, da/dt), filtered (not smoothed) rate
  kalman3   as kalman with an acceleration state (a, da/dt, d2a/dt2)
  pair      median of consecutive-TLE rates da/dt in a short window
  ndot      rate implied by the TLE mean-motion derivative field

Per-satellite rates are normalized by a trailing quiet baseline (27 days,
closed-left, quiet bins only) and aggregated with the constellation
median, exactly as in the original SDI, except that the quiet flag uses
Kp only up to the bin end (the original used the bin's calendar-day Kp
maximum, which can include up to 12 h after the bin end).
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.starlink.inspect import REPO, load_gp
from src.starlink.sdi import (
    BASELINE_DAYS,
    BIN,
    QUIET_KP,
    SHELL_ALT_KM,
    TIMELINE_PATH,
    _to_naive,
    _window_slopes,
    mask_maneuvers,
)

ORIGIN = pd.Timestamp("2000-01-01")
OUT_DIR = REPO / "data" / "interim" / "sdi_estimators"
MAX_AGE_DAYS = 2.0          # no rate if the newest usable epoch is older than this
KF_GAP_RESET_DAYS = 5.0     # re-initialize a filter after a data gap this long
KF_BURN_IN = 6              # epochs after (re)initialization before a rate is reported
KF_GATE_SIGMA = 5.0         # innovations beyond this are treated as maneuvers / outliers
KF_LEVEL_INFLATE_KM2 = 1.0  # level variance added at a detected maneuver
MU = 398600.4418


# ---------------------------------------------------------------- helpers

def days_since(ts) -> np.ndarray:
    ts = pd.to_datetime(ts)
    d = (ts - ORIGIN)
    if hasattr(d, "dt"):
        return d.dt.total_seconds().to_numpy() / 86400.0
    return np.asarray(d.total_seconds(), dtype=float) / 86400.0


def _window_bounds(ep: np.ndarray, t: np.ndarray, window: float):
    """Index slices (t-window, t] into sorted epochs; hi is exclusive."""
    lo = np.searchsorted(ep, t - window, side="right")
    hi = np.searchsorted(ep, t, side="right")
    return lo, hi


# ------------------------------------------------------- window estimators

def ols_rate(ep, a, t, window=7.0, min_points=4):
    """Original estimator: OLS slope (km/day) on (t-window, t]."""
    s, _ = _window_slopes(ep, a, t, window, min_points)
    return s


def ewls_rate(ep, a, t, half_life=1.0, window=None, min_points=4, min_span=0.75):
    """Exponentially weighted LS slope, weight 2^(-(t - t_i)/half_life)."""
    window = float(window if window is not None else 4.0 * half_life)
    out = np.full(len(t), np.nan)
    lo, hi = _window_bounds(ep, t, window)
    lam = math.log(2.0) / half_life
    for i in range(len(t)):
        l, h = lo[i], hi[i]
        if h - l < min_points:
            continue
        x = ep[l:h] - t[i]
        if x.max() - x.min() < min_span:
            continue
        y = a[l:h]
        w = np.exp(lam * x)  # x <= 0
        sw = w.sum()
        xm, ym = (w * x).sum() / sw, (w * y).sum() / sw
        den = (w * (x - xm) ** 2).sum()
        if den <= 0:
            continue
        out[i] = (w * (x - xm) * (y - ym)).sum() / den
    return out


def quad_rate(ep, a, t, window=7.0, min_points=6, min_span=2.0):
    """Local quadratic a = c0 + c1 x + c2 x^2 (x = epoch - t); rate = c1 at x = 0."""
    out = np.full(len(t), np.nan)
    lo, hi = _window_bounds(ep, t, window)
    for i in range(len(t)):
        l, h = lo[i], hi[i]
        if h - l < min_points:
            continue
        x = ep[l:h] - t[i]
        if x.max() - x.min() < min_span:
            continue
        y = a[l:h] - a[l:h].mean()
        X = np.column_stack([np.ones_like(x), x, x * x])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[i] = coef[1]
    return out


def hinge_rate(ep, a, t, window=7.0, min_points=6, min_seg_days=1.0, step_days=0.5,
               min_seg_points=3, return_break=False):
    """Continuous piecewise-linear fit with one break tau in the window.

    Model: a = c + s x + d min(x - tau, 0), x = epoch - t <= 0. For x >= tau
    the slope is s (the recent segment), before tau it is s + d. tau is
    chosen by least squares on a 0.5-day grid; the break is kept only if
    BIC prefers it over a single line (k = 4 vs 2), otherwise the OLS slope
    is returned. The most recent segment uses only past epochs: causal.
    """
    out = np.full(len(t), np.nan)
    brk = np.full(len(t), np.nan)
    lo, hi = _window_bounds(ep, t, window)
    taus = -np.arange(min_seg_days, window - min_seg_days + 1e-9, step_days)
    for i in range(len(t)):
        l, h = lo[i], hi[i]
        n = h - l
        if n < min_points:
            continue
        x = ep[l:h] - t[i]
        if x.max() - x.min() < 2.0:
            continue
        y = a[l:h] - a[l:h].mean()
        X1 = np.column_stack([np.ones_like(x), x])
        c1, *_ = np.linalg.lstsq(X1, y, rcond=None)
        sse1 = float(((y - X1 @ c1) ** 2).sum())
        best = (np.inf, None, None)
        for tau in taus:
            right = (x >= tau).sum()
            if right < min_seg_points or (n - right) < min_seg_points:
                continue
            X = np.column_stack([np.ones_like(x), x, np.minimum(x - tau, 0.0)])
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            sse = float(((y - X @ c) ** 2).sum())
            if sse < best[0]:
                best = (sse, c, tau)
        slope = c1[1]
        if best[1] is not None:
            eps = 1e-12
            bic1 = n * math.log(sse1 / n + eps) + 2 * math.log(n)
            bic2 = n * math.log(best[0] / n + eps) + 4 * math.log(n)
            if bic2 < bic1:
                slope = best[1][1]
                brk[i] = best[2]
        out[i] = slope
    return (out, brk) if return_break else out


def pair_rate(ep, a, t, window=1.0, min_dt=0.1, max_dt=2.0, pair_ok=None):
    """Median of consecutive-epoch rates (a_k - a_{k-1}) / dt whose later epoch is in (t-window, t]."""
    out = np.full(len(t), np.nan)
    if len(ep) < 2:
        return out
    dt = np.diff(ep)
    r = np.diff(a) / np.where(dt > 0, dt, np.nan)
    ok = (dt >= min_dt) & (dt <= max_dt) & np.isfinite(r)
    if pair_ok is not None:
        ok &= pair_ok
    end = ep[1:][ok]
    r = r[ok]
    lo, hi = _window_bounds(end, t, window)
    for i in range(len(t)):
        if hi[i] > lo[i]:
            out[i] = float(np.median(r[lo[i]:hi[i]]))
    return out


def last_value(ep, v, t, max_age=MAX_AGE_DAYS):
    """Most recent value with epoch <= t, if no older than max_age days."""
    out = np.full(len(t), np.nan)
    j = np.searchsorted(ep, t, side="right") - 1
    ok = j >= 0
    jj = np.where(ok, j, 0)
    age = t - ep[jj]
    ok &= age <= max_age
    out[ok] = v[jj[ok]]
    return out


# --------------------------------------------------------------- Kalman

def kalman_filter(ep, a, q, r, flags=None, mode="mask", order=2, gate=KF_GATE_SIGMA,
                  gap_reset=KF_GAP_RESET_DAYS, inflate=KF_LEVEL_INFLATE_KM2):
    """Local-trend Kalman filter on irregular epochs (scalar code for speed).

    order=2: state (a, adot), white-noise acceleration with spectral density q.
    order=3: state (a, adot, addot), white-noise jerk with density q.
    r: measurement variance of a (km^2). Filtered states only (causal).

    mode="mask":    caller passes clean epochs; innovations beyond `gate`
                    sigma skip the update (outlier rejection).
    mode="inflate": all epochs are used; at an epoch flagged as a maneuver
                    (flags, known from the previous epoch) or with a gated
                    innovation, `inflate` km^2 is added to the level variance
                    so the jump is absorbed by the level, not the rate.

    Returns (rate km/day, accel km/day^2, rate_std, valid, loglik, n_used).
    """
    n = len(ep)
    rate = np.full(n, np.nan)
    acc = np.full(n, np.nan)
    rstd = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    if flags is None:
        flags = np.zeros(n, dtype=bool)
    ll = 0.0
    nll = 0
    k_since = 0
    init = False
    t_prev = 0.0
    for k in range(n):
        tk, z = ep[k], a[k]
        if not np.isfinite(z):
            continue
        if (not init) or (tk - t_prev) > gap_reset:
            x0, x1, x2 = z, -0.01, 0.0
            if order == 2:
                P = [[r, 0.0], [0.0, 0.02 ** 2]]
            else:
                P = [[r, 0.0, 0.0], [0.0, 0.02 ** 2, 0.0], [0.0, 0.0, 0.01 ** 2]]
            init, k_since, t_prev = True, 0, tk
            continue
        dt = tk - t_prev
        t_prev = tk
        if order == 2:
            # predict
            x0 = x0 + dt * x1
            p00, p01, p11 = P[0][0], P[0][1], P[1][1]
            n00 = p00 + 2 * dt * p01 + dt * dt * p11 + q * dt ** 3 / 3.0
            n01 = p01 + dt * p11 + q * dt * dt / 2.0
            n11 = p11 + q * dt
            S = n00 + r
            nu = z - x0
            bad = abs(nu) > gate * math.sqrt(S)
            if mode == "inflate" and (flags[k] or bad):
                n00 += inflate
                S = n00 + r
                bad = False
            elif mode == "mask" and bad:
                P = [[n00, n01], [n01, n11]]
                continue
            else:
                ll += -0.5 * (math.log(2 * math.pi * S) + nu * nu / S)
                nll += 1
            k0, k1 = n00 / S, n01 / S
            x0 += k0 * nu
            x1 += k1 * nu
            P = [[(1 - k0) * n00, (1 - k0) * n01],
                 [(1 - k0) * n01, n11 - k1 * n01]]
            k_since += 1
            rate[k] = x1
            rstd[k] = math.sqrt(max(P[1][1], 0.0))
            acc[k] = 0.0
        else:
            F = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
            Q = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                              [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                              [dt ** 3 / 6, dt ** 2 / 2, dt]])
            xv = F @ np.array([x0, x1, x2])
            Pm = F @ np.asarray(P) @ F.T + Q
            S = Pm[0, 0] + r
            nu = z - xv[0]
            bad = abs(nu) > gate * math.sqrt(S)
            if mode == "inflate" and (flags[k] or bad):
                Pm[0, 0] += inflate
                S = Pm[0, 0] + r
            elif mode == "mask" and bad:
                x0, x1, x2 = xv
                P = Pm
                continue
            else:
                ll += -0.5 * (math.log(2 * math.pi * S) + nu * nu / S)
                nll += 1
            K = Pm[:, 0] / S
            xv = xv + K * nu
            Pm = Pm - np.outer(K, Pm[0, :])
            x0, x1, x2 = xv
            P = Pm
            k_since += 1
            rate[k] = x1
            acc[k] = x2
            rstd[k] = math.sqrt(max(Pm[1, 1], 0.0))
        valid[k] = k_since >= KF_BURN_IN
    return rate, acc, rstd, valid, ll, nll


def kalman_rate_at(ep, a, t, q, r, flags=None, mode="mask", order=2, max_age=MAX_AGE_DAYS):
    """Filtered rate at bin ends: state after the last epoch <= t, propagated to t.

    For order 2 the predicted rate equals the filtered rate; for order 3
    it is rate + accel * (t - t_k). No epoch after t is touched.
    """
    rate, acc, _, valid, _, _ = kalman_filter(ep, a, q, r, flags=flags, mode=mode, order=order)
    use = valid & np.isfinite(rate)
    e, rr, aa = ep[use], rate[use], acc[use]
    out = np.full(len(t), np.nan)
    if len(e) == 0:
        return out
    j = np.searchsorted(e, t, side="right") - 1
    ok = j >= 0
    jj = np.where(ok, j, 0)
    age = t - e[jj]
    ok &= age <= max_age
    pred = rr[jj] + (aa[jj] * age if order == 3 else 0.0)
    out[ok] = pred[ok]
    return out


def tune_kalman(sats: list[tuple[np.ndarray, np.ndarray, np.ndarray]], q_grid, r_grid,
                mode="mask", order=2):
    """Grid search (q, r) by total innovation log-likelihood (no density targets used)."""
    rows = []
    for q in q_grid:
        for r in r_grid:
            ll, nn = 0.0, 0
            for ep, a, fl in sats:
                *_, l, m = kalman_filter(ep, a, q, r, flags=fl, mode=mode, order=order)
                ll += l
                nn += m
            rows.append({"q": q, "r": r, "loglik": ll, "n": nn, "loglik_per_obs": ll / max(nn, 1)})
    return pd.DataFrame(rows)


# ---------------------------------------- constellation-level state space

def constellation_filter(y, R, q, order=1, x0=0.0, p0=100.0):
    """Kalman filter on the 12 h constellation series (regular bins).

    order=1: local level (random-walk rate): x_t = x_{t-1} + w, w ~ N(0, q).
    order=2: local linear trend (rate and its change per bin), w on the change.
    y_t = x_t + v, v ~ N(0, R_t), R_t = the sampling variance of the
    cross-satellite median in that bin (known from the data). NaN y_t:
    predict only. Filtered (causal) means, variances and log-likelihood.
    """
    n = len(y)
    xf = np.full(n, np.nan)
    pf = np.full(n, np.nan)
    ll, nll = 0.0, 0
    if order == 1:
        x, P = x0, p0
        for i in range(n):
            P = P + q
            if np.isfinite(y[i]) and np.isfinite(R[i]):
                S = P + R[i]
                nu = y[i] - x
                ll += -0.5 * (math.log(2 * math.pi * S) + nu * nu / S)
                nll += 1
                K = P / S
                x, P = x + K * nu, (1 - K) * P
            xf[i], pf[i] = x, P
    else:
        x = np.array([x0, 0.0])
        P = np.diag([p0, 1.0])
        F = np.array([[1.0, 1.0], [0.0, 1.0]])
        Q = q * np.array([[1 / 3, 1 / 2], [1 / 2, 1.0]])
        for i in range(n):
            x = F @ x
            P = F @ P @ F.T + Q
            if np.isfinite(y[i]) and np.isfinite(R[i]):
                S = P[0, 0] + R[i]
                nu = y[i] - x[0]
                ll += -0.5 * (math.log(2 * math.pi * S) + nu * nu / S)
                nll += 1
                K = P[:, 0] / S
                x = x + K * nu
                P = P - np.outer(K, P[0, :])
            xf[i], pf[i] = x[0], P[0, 0]
    return xf, pf, ll, nll


CONST_Q_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]  # (m/day)^2 per 12 h bin
CONST_R0_GRID = [0.0, 1.0, 4.0, 16.0, 64.0, 256.0]   # common-mode measurement variance (m/day)^2


def _median_and_var(g: pd.core.groupby.SeriesGroupBy) -> pd.DataFrame:
    med = g.median()
    mad = g.apply(lambda v: float(np.median(np.abs(v - np.median(v)))) if len(v) else np.nan)
    n = g.count()
    # sampling variance of a median ~ (1.2533 sigma)^2 / n, sigma = 1.4826 MAD
    var = (1.2533 * 1.4826 * mad) ** 2 / n.clip(lower=1)
    return pd.DataFrame({"y": med, "R": var, "n": n})


def build_constellation_series(name: str, sats: dict, bins: pd.DatetimeIndex, kp_bins: pd.DataFrame,
                               order: int, window: float = 0.5, min_sats: int = 20,
                               tune_span=None, out_dir: Path | None = None) -> pd.DataFrame:
    """State-space SDI: per-satellite consecutive-TLE rates in (t - 12 h, t], quiet-normalized,
    cross-satellite median with its sampling variance, then a constellation Kalman filter.
    q is chosen by innovation likelihood on 2020-2022 only (no density targets)."""
    tune_span = tune_span or TUNE_SPAN
    t_days = days_since(bins)
    parts = []
    for norad, sat in sats.items():
        first, last = sat["ep"][0], sat["ep"][-1]
        m = (t_days >= first) & (t_days <= last + MAX_AGE_DAYS)
        if not m.any():
            continue
        clean = ~sat["masked"]
        r = pair_rate(sat["ep"][clean], sat["a"][clean], t_days[m], window=window)
        parts.append(pd.DataFrame({"NORAD_CAT_ID": norad, "t": bins[m], "drag": -r * 1000.0}))
    sb = pd.concat(parts, ignore_index=True)
    sb = sb.loc[np.isfinite(sb["drag"])]
    sb = quiet_normalize(sb, kp_bins)
    meas = _median_and_var(sb.groupby("t")["drag_anom"])
    meas_raw = _median_and_var(sb.groupby("t")["drag"])
    full = pd.DataFrame({"t": bins}).set_index("t")
    meas = full.join(meas)
    meas_raw = full.join(meas_raw)
    ok = meas["n"] >= min_sats
    y = meas["y"].where(ok).to_numpy(dtype=float)
    R = meas["R"].where(ok).to_numpy(dtype=float)
    yr = meas_raw["y"].where(ok).to_numpy(dtype=float)
    Rr = meas_raw["R"].where(ok).to_numpy(dtype=float)
    tt = pd.DatetimeIndex(bins)
    span = (tt >= tune_span[0]) & (tt < tune_span[1])
    rows = []
    for q in CONST_Q_GRID:
        for r0 in CONST_R0_GRID:
            *_, l, nn = constellation_filter(np.where(span, y, np.nan), R + r0, q, order=order)
            rows.append({"estimator": name, "q": q, "r0": r0, "loglik": l, "n": nn})
    tab = pd.DataFrame(rows)
    best = tab.loc[tab["loglik"].idxmax()]
    q_best, r0_best = float(best["q"]), float(best["r0"])
    print(f"  {name}: q={q_best} r0={r0_best} (m/day)^2 per bin "
          f"(q grid {CONST_Q_GRID[0]}..{CONST_Q_GRID[-1]}, r0 grid ..{CONST_R0_GRID[-1]})", flush=True)
    R = R + r0_best
    Rr = Rr + r0_best
    if out_dir is not None:
        tab.to_csv(Path(out_dir) / f"{name}_tuning.csv", index=False)
    xf, pf, _, _ = constellation_filter(y, R, q_best, order=order)
    xr, _, _, _ = constellation_filter(yr, Rr, q_best, order=order, x0=float(np.nanmedian(yr)))
    out = pd.DataFrame({"t": bins, "sdi": xf, "sdi_raw": xr, "sdi_std": np.sqrt(pf),
                        "sdi_meas": y, "sdi_meas_raw": yr, "sdi_meas_R": R, "sdi_n": meas["n"].to_numpy(),
                        "q": q_best, "r0": r0_best})
    # no value before the first measurement
    first = np.argmax(np.isfinite(y))
    out.loc[: first - 1, ["sdi", "sdi_raw"]] = np.nan
    out = out.merge(kp_bins, on="t", how="left")
    out["estimator"] = name
    return out


CONSTELLATION = {"const_ll": 1, "const_llt": 2}


# --------------------------------------------------- constellation index

ESTIMATORS = {
    # name: (kind, kwargs, uses_all_epochs)
    "ols7":      ("ols", {"window": 7.0}, False),
    "ols3":      ("ols", {"window": 3.0, "min_points": 4}, False),
    "ewls1":     ("ewls", {"half_life": 1.0}, False),
    "ewls2":     ("ewls", {"half_life": 2.0}, False),
    "hinge7":    ("hinge", {"window": 7.0}, False),
    "quad7":     ("quad", {"window": 7.0}, False),
    "kalman":    ("kalman", {"order": 2, "mode": "mask"}, False),
    "kalman_infl": ("kalman", {"order": 2, "mode": "inflate"}, True),
    "kalman3":   ("kalman", {"order": 3, "mode": "mask"}, False),
    # fixed-q sweep (r = (18 m)^2, the TLE scatter about a local line): lag vs noise trade-off
    "kalman_q1e-5": ("kalman", {"order": 2, "mode": "mask", "q": 1e-5, "r": 0.018 ** 2}, False),
    "kalman_q1e-4": ("kalman", {"order": 2, "mode": "mask", "q": 1e-4, "r": 0.018 ** 2}, False),
    "kalman_q1e-3": ("kalman", {"order": 2, "mode": "mask", "q": 1e-3, "r": 0.018 ** 2}, False),
    "pair1":     ("pair", {"window": 1.0}, False),
    "ndot":      ("ndot", {}, False),
}
# Same estimators with the B*-outlier rule removed from the maneuver mask ("_nb").
# During storms B* rises because the fitted drag rises, so a robust B*-outlier
# rule removes storm-time epochs (see sdi_eval.maneuver_superposed). Thrust flags
# (burn, rise, adjacent-to-burn), non-physical B* <= 0 and short gaps are kept.
for _base in ("ols7", "ewls1", "ewls2", "hinge7", "kalman_q1e-4", "pair1", "ndot"):
    _k, _kw, _all = ESTIMATORS[_base]
    ESTIMATORS[f"{_base}_nb"] = (_k, {**_kw, "mask": "masked_nb"}, _all)


def add_mask_variants(gp: pd.DataFrame) -> pd.DataFrame:
    """`masked_nb`: the original mask without the robust B*-outlier rule (all parts causal)."""
    g = gp.sort_values(["NORAD_CAT_ID", "EPOCH"]).copy()
    adj = g.groupby("NORAD_CAT_ID")["mask_burn"].shift(1, fill_value=False).astype(bool)
    g["masked_nb"] = (g["mask_burn"] | g["mask_rise"] | g["mask_bstar_sign"] | adj
                      | g["mask_short_dt"] | g["dadt_km_day"].isna())
    return g


def shell_satellites(gp: pd.DataFrame, shell_alt=SHELL_ALT_KM):
    """Per-satellite arrays for in-shell epochs. Maneuver flags are causal (from mask_maneuvers)."""
    s = add_mask_variants(gp)
    s["EPOCH"] = _to_naive(s["EPOCH"])
    lo, hi = shell_alt
    s = s.loc[(s["alt_km"] >= lo) & (s["alt_km"] <= hi)].sort_values(["NORAD_CAT_ID", "EPOCH"])
    out = {}
    for norad, g in s.groupby("NORAD_CAT_ID", sort=False):
        ep = days_since(g["EPOCH"])
        # rate implied by the TLE's own mean-motion derivative (MEAN_MOTION_DOT = ndot/2, rev/day^2)
        n = g["MEAN_MOTION"].to_numpy(dtype=float)
        mmd = g["MEAN_MOTION_DOT"].to_numpy(dtype=float)
        a = g["a_km"].to_numpy(dtype=float)
        out[int(norad)] = {
            "ep": ep,
            "a": a,
            "masked": g["masked"].to_numpy(dtype=bool),
            "masked_nb": g["masked_nb"].to_numpy(dtype=bool),
            "maneuver": (g["mask_burn"] | g["mask_rise"]).to_numpy(dtype=bool),
            "ndot_rate": -(2.0 / 3.0) * a * (2.0 * mmd) / n,   # km/day, negative = decay
        }
    return out


def sat_rates(sat: dict, t: np.ndarray, kind: str, kw: dict, all_epochs: bool,
              kf_params: dict | None = None) -> np.ndarray:
    """da/dt (km/day) at bin ends for one satellite."""
    kw = dict(kw)
    clean = ~sat[kw.pop("mask", "masked")]
    ep_c, a_c = sat["ep"][clean], sat["a"][clean]
    if kind == "ols":
        return ols_rate(ep_c, a_c, t, **kw)
    if kind == "ewls":
        return ewls_rate(ep_c, a_c, t, **kw)
    if kind == "hinge":
        return hinge_rate(ep_c, a_c, t, **kw)
    if kind == "quad":
        return quad_rate(ep_c, a_c, t, **kw)
    if kind == "pair":
        return pair_rate(ep_c, a_c, t, **kw)
    if kind == "ndot":
        return last_value(ep_c, sat["ndot_rate"][clean], t, max_age=1.0)
    if kind == "kalman":
        p = {"q": kw["q"], "r": kw["r"]} if "q" in kw else (kf_params or {})[(kw["order"], kw["mode"])]
        if all_epochs:
            return kalman_rate_at(sat["ep"], sat["a"], t, p["q"], p["r"],
                                  flags=sat["maneuver"], mode=kw["mode"], order=kw["order"])
        return kalman_rate_at(ep_c, a_c, t, p["q"], p["r"], mode=kw["mode"], order=kw["order"])
    raise ValueError(kind)


def bin_kp(timeline: pd.DataFrame, bins: pd.DatetimeIndex, bin_hours: int = 12) -> pd.DataFrame:
    """Max Kp and min Dst over (t - bin, t] for each bin end t (no look-ahead past t)."""
    tl = timeline[["Timestamp", "Kp", "Dst_index_nT", "ap_index_nT"]].copy()
    tl["Timestamp"] = _to_naive(tl["Timestamp"]).astype("datetime64[ns]")
    tl = tl.sort_values("Timestamp").set_index("Timestamp")
    kp = tl["Kp"].rolling(f"{bin_hours}h", closed="right").max()
    dst = tl["Dst_index_nT"].rolling(f"{bin_hours}h", closed="right").min()
    ap = tl["ap_index_nT"].rolling(f"{bin_hours}h", closed="right").mean()
    f = pd.DataFrame({"kp_max": kp, "dst_min": dst, "ap_mean": ap})
    j = pd.merge_asof(pd.DataFrame({"t": pd.DatetimeIndex(bins).astype("datetime64[ns]")}), f.reset_index().rename(columns={"Timestamp": "ts"}),
                      left_on="t", right_on="ts", direction="backward")
    if (j["ts"] > j["t"]).any():
        raise RuntimeError("bin_kp used a timeline row after the bin end")
    return j.drop(columns=["ts"])


def quiet_normalize(sat_bin: pd.DataFrame, kp_bins: pd.DataFrame, baseline_days=BASELINE_DAYS,
                    quiet_kp=QUIET_KP) -> pd.DataFrame:
    """Per satellite: drag minus the median of its quiet bins in [t - 27 d, t) (closed-left)."""
    out = sat_bin.merge(kp_bins[["t", "kp_max"]], on="t", how="left")
    out = out.sort_values(["NORAD_CAT_ID", "t"])
    win = f"{int(baseline_days)}D"
    parts = []
    for _, g in out.groupby("NORAD_CAT_ID", sort=False):
        g = g.set_index("t")
        quiet = g["drag"].where(g["kp_max"] < quiet_kp)
        base = quiet.rolling(win, closed="left", min_periods=4).median()
        fb = g["drag"].rolling(win, closed="left", min_periods=4).median()
        g["drag_base"] = base.fillna(fb)
        g["drag_anom"] = g["drag"] - g["drag_base"]
        parts.append(g.reset_index())
    return pd.concat(parts, ignore_index=True)


def build_index_series(name: str, sats: dict, bins: pd.DatetimeIndex, kp_bins: pd.DataFrame,
                       kf_params: dict | None = None, min_sats: int = 20) -> pd.DataFrame:
    """Constellation SDI for one estimator on the bin-end grid.

    Columns match data/interim/sdi.parquet where used downstream:
    t, sdi (median quiet anomaly, m/day), sdi_raw (median rate), sdi_n, kp_max.
    """
    kind, kw, all_ep = ESTIMATORS[name]
    t_days = days_since(bins)
    parts = []
    for norad, sat in sats.items():
        # only bins inside this satellite's coverage
        first, last = sat["ep"][0], sat["ep"][-1]
        m = (t_days >= first) & (t_days <= last + MAX_AGE_DAYS)
        if not m.any():
            continue
        r = sat_rates(sat, t_days[m], kind, kw, all_ep, kf_params)
        parts.append(pd.DataFrame({"NORAD_CAT_ID": norad, "t": bins[m], "drag": -r * 1000.0}))
    sb = pd.concat(parts, ignore_index=True)
    sb = sb.loc[np.isfinite(sb["drag"])]
    sb = quiet_normalize(sb, kp_bins)
    g = sb.groupby("t")
    agg = pd.DataFrame({
        "sdi": g["drag_anom"].median(),
        "sdi_raw": g["drag"].median(),
        "sdi_q25": g["drag_anom"].quantile(0.25),
        "sdi_q75": g["drag_anom"].quantile(0.75),
        "sdi_n": g["drag_anom"].count(),
    }).reset_index()
    agg.loc[agg["sdi_n"] < min_sats, ["sdi", "sdi_raw", "sdi_q25", "sdi_q75"]] = np.nan
    full = pd.DataFrame({"t": bins}).merge(agg, on="t", how="left")
    full = full.merge(kp_bins, on="t", how="left")
    full["estimator"] = name
    return full


def default_bins(sats: dict, bin_size: str = BIN) -> pd.DatetimeIndex:
    lo = min(s["ep"][0] for s in sats.values())
    hi = max(s["ep"][-1] for s in sats.values())
    t0 = (ORIGIN + pd.Timedelta(days=lo)).ceil(bin_size)
    t1 = (ORIGIN + pd.Timedelta(days=hi)).ceil(bin_size)
    return pd.date_range(t0, t1, freq=bin_size).astype("datetime64[ns]")


KF_Q_GRID = [1e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]          # km^2/day^3 (order 2)
KF_Q3_GRID = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]                       # km^2/day^5 (order 3)
KF_R_GRID = [(m / 1000.0) ** 2 for m in (5, 8, 12, 18, 25, 35, 50, 70)]   # km^2
TUNE_SPAN = (pd.Timestamp("2020-01-01"), pd.Timestamp("2023-01-01"))


def tune_all(sats: dict, out_dir: Path) -> dict:
    """Fit (q, r) per filter variant by innovation likelihood on 2020-2022 TLEs only."""
    lo, hi = days_since(pd.DatetimeIndex([TUNE_SPAN[0]]))[0], days_since(pd.DatetimeIndex([TUNE_SPAN[1]]))[0]
    params = {}
    tables = []
    for order, mode, qg in ((2, "mask", KF_Q_GRID), (2, "inflate", KF_Q_GRID), (3, "mask", KF_Q3_GRID)):
        data = []
        for s in sats.values():
            w = (s["ep"] >= lo) & (s["ep"] < hi)
            if mode == "mask":
                w = w & ~s["masked"]
            if w.sum() < 20:
                continue
            data.append((s["ep"][w], s["a"][w], s["maneuver"][w]))
        tab = tune_kalman(data, qg, KF_R_GRID, mode=mode, order=order)
        tab["order"], tab["mode"] = order, mode
        best = tab.loc[tab["loglik_per_obs"].idxmax()]
        params[(order, mode)] = {"q": float(best["q"]), "r": float(best["r"])}
        print(f"  KF order={order} mode={mode}: q={best['q']:.1e} r=({math.sqrt(best['r'])*1000:.0f} m)^2 "
              f"loglik/obs={best['loglik_per_obs']:.4f}", flush=True)
        tables.append(tab)
    pd.concat(tables).to_csv(out_dir / "kalman_tuning.csv", index=False)
    return params


def build_all(names: list[str] | None = None, out_dir: Path = OUT_DIR) -> dict[str, pd.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = names or [*ESTIMATORS, *CONSTELLATION]
    print("loading GP history ...", flush=True)
    gp = mask_maneuvers(load_gp())
    sats = shell_satellites(gp)
    bins = default_bins(sats)
    timeline = pd.read_parquet(TIMELINE_PATH)
    kp_bins = bin_kp(timeline, bins)
    kf_params = None
    if any(n in ESTIMATORS and ESTIMATORS[n][0] == "kalman" for n in names):
        print("tuning Kalman filters (2020-2022 TLEs, innovation likelihood) ...", flush=True)
        kf_params = tune_all(sats, out_dir)
        pd.DataFrame([{"order": k[0], "mode": k[1], **v} for k, v in kf_params.items()]).to_csv(
            out_dir / "kalman_params.csv", index=False)
    res = {}
    for n in names:
        t0 = time.time()
        if n in CONSTELLATION:
            d = build_constellation_series(n, sats, bins, kp_bins, CONSTELLATION[n], out_dir=out_dir)
        else:
            d = build_index_series(n, sats, bins, kp_bins, kf_params)
        d.to_parquet(out_dir / f"sdi_{n}.parquet", index=False)
        res[n] = d
        print(f"  {n:12s} {int(d['sdi'].notna().sum())} bins  {time.time() - t0:.0f}s", flush=True)
    return res


def load_estimator(name: str, out_dir: Path = OUT_DIR) -> pd.DataFrame:
    return pd.read_parquet(Path(out_dir) / f"sdi_{name}.parquet")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--names", nargs="*", default=None)
    args = p.parse_args(argv)
    build_all(args.names)


if __name__ == "__main__":
    main()
