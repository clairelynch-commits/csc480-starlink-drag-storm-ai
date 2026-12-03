"""Synthetic test of the drag-rate estimators with a known storm.

150 satellites, irregular TLE-like epochs (6-14 h apart), Gaussian
semi-major-axis noise sigma = 18 m (the raw scatter of clean shell TLEs
about a local line; the robust value is 9 m), a quiet decay of 10 m/day
(the shell median consecutive-TLE rate is 10.8 m/day) and a storm that
adds up to 40 m/day: linear rise over 6 h from t = 0, then exponential
recovery with a 1-day e-folding time. No maneuvers, no B* effects: this
isolates what each estimator does to a clean, known rate.

Each estimator is run per satellite on the causal bin grid and combined
with the cross-satellite median, minus the true quiet rate, exactly like
the SDI. Writes results/sdi_window_simulation.csv (time series) and
results/sdi_window_simulation_summary.csv (peak time, peak value, quiet
noise).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.storm_ai import REPO
from src.starlink import sdi_estimators as E

OUT = REPO / "results" / "sdi_window_simulation.csv"
SUMMARY = REPO / "results" / "sdi_window_simulation_summary.csv"
QUIET = 10.0        # m/day
PEAK = 40.0         # m/day excess
RISE = 0.25         # days
TAU = 1.0           # days
SIGMA_M = 18.0


def true_rate(t):
    """Decay rate in m/day (positive = decaying) at t days from storm onset."""
    t = np.asarray(t, float)
    ex = np.where(t < 0, 0.0, np.where(t < RISE, PEAK * t / RISE, PEAK * np.exp(-(t - RISE) / TAU)))
    return QUIET + ex


def true_a(t, a0=6920.0, t_start=-20.0):
    """Semi-major axis (km): a0 minus the integral of the decay rate from t_start."""
    grid = np.linspace(t_start, max(np.max(t), t_start + 1), 200001)
    r = true_rate(grid) / 1000.0
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(grid))])
    return a0 - np.interp(t, grid, cum)


def epochs(rng, t_start=-20.0, t_end=10.0):
    out = [t_start + rng.uniform(0, 0.5)]
    while out[-1] < t_end:
        out.append(out[-1] + rng.uniform(0.25, 0.583))
    return np.array(out)


METHODS = {
    "ols7": lambda ep, a, t: E.ols_rate(ep, a, t, window=7.0),
    "ewls1": lambda ep, a, t: E.ewls_rate(ep, a, t, half_life=1.0),
    "ewls2": lambda ep, a, t: E.ewls_rate(ep, a, t, half_life=2.0),
    "hinge7": lambda ep, a, t: E.hinge_rate(ep, a, t, window=7.0),
    "quad7": lambda ep, a, t: E.quad_rate(ep, a, t, window=7.0),
    "kalman_q1e-4": lambda ep, a, t: E.kalman_rate_at(ep, a, t, q=1e-4, r=(SIGMA_M / 1000) ** 2),
    "pair1": lambda ep, a, t: E.pair_rate(ep, a, t, window=1.0),
}


def simulate(n_sat=150, seed=480, step_h=3):
    rng = np.random.default_rng(seed)
    t = np.arange(-12.0, 8.0 + 1e-9, step_h / 24)
    res = {m: [] for m in METHODS}
    for _ in range(n_sat):
        ep = epochs(rng)
        a = true_a(ep) + rng.normal(0, SIGMA_M / 1000, len(ep))
        for m, f in METHODS.items():
            res[m].append(-f(ep, a, t) * 1000.0)
    df = pd.DataFrame({"t_days": t, "true": true_rate(t) - QUIET})
    for m in METHODS:
        df[m] = np.nanmedian(np.vstack(res[m]), axis=0) - QUIET
    return df


def summarize(df):
    rows = []
    for m in ["true", *METHODS]:
        post = df.loc[(df["t_days"] >= 0) & (df["t_days"] <= 7)]
        i = post[m].idxmax()
        quiet = df.loc[df["t_days"] < -1, m]
        # first time the estimate reaches half the true peak excess
        half = post.loc[post[m] >= 0.5 * PEAK, "t_days"]
        rows.append({"method": m, "peak_m_day": float(post.loc[i, m]), "peak_time_h": float(post.loc[i, "t_days"] * 24),
                     "peak_frac_of_true": float(post.loc[i, m] / PEAK),
                     "half_true_time_h": float(half.iloc[0] * 24) if len(half) else np.nan,
                     "quiet_std_m_day": float(quiet.std()),
                     "rmse_0_3d": float(np.sqrt(np.mean((df.loc[(df.t_days >= 0) & (df.t_days <= 3), m]
                                                         - df.loc[(df.t_days >= 0) & (df.t_days <= 3), "true"]) ** 2)))})
    return pd.DataFrame(rows)


def main():
    df = simulate()
    df.to_csv(OUT, index=False)
    s = summarize(df)
    s.to_csv(SUMMARY, index=False)
    print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
