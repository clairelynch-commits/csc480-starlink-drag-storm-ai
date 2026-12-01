"""First-pass NRLMSIS 2.0 prior along a sample's orbit (via pymsis, prior work).

Orbit: two-body Kepler propagation from the initial state plus J2 secular drift
of RAAN and argument of perigee. No drag, so altitude errors grow over 72 h;
good enough for a first look, not for final residual targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MU = 398600.4418
RE = 6378.137
J2 = 1.08263e-3
F_WGS84 = 1 / 298.257223563


def _gmst_rad(t: pd.DatetimeIndex) -> np.ndarray:
    jd = t.to_julian_date().to_numpy()
    d = jd - 2451545.0
    return np.deg2rad((280.46061837 + 360.98564736629 * d) % 360)


def propagate(state: pd.Series, times: pd.DatetimeIndex) -> pd.DataFrame:
    a, e = state["sma_km"], state["ecc"]
    i, raan0, w0, nu0 = np.deg2rad([state["inc_deg"], state["raan_deg"],
                                    state["argp_deg"], state["ta_deg"]])
    n = np.sqrt(MU / a**3)
    p = a * (1 - e**2)
    raan_dot = -1.5 * n * J2 * (RE / p) ** 2 * np.cos(i)
    w_dot = 0.75 * n * J2 * (RE / p) ** 2 * (5 * np.cos(i) ** 2 - 1)
    E0 = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu0 / 2), np.sqrt(1 + e) * np.cos(nu0 / 2))
    M0 = E0 - e * np.sin(E0)
    dt = (times - pd.Timestamp(state["t0"])).total_seconds().to_numpy()
    M = M0 + n * dt
    E = M.copy()
    for _ in range(10):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = a * (1 - e * np.cos(E))
    raan, w = raan0 + raan_dot * dt, w0 + w_dot * dt
    u = w + nu
    x = r * (np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * np.cos(i))
    y = r * (np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * np.cos(i))
    z = r * np.sin(u) * np.sin(i)
    th = _gmst_rad(times)
    xe, ye = np.cos(th) * x + np.sin(th) * y, -np.sin(th) * x + np.cos(th) * y
    lat = np.arctan2(z, np.hypot(xe, ye))
    lon = np.rad2deg(np.arctan2(ye, xe))
    alt = r - RE * (1 - F_WGS84 * np.sin(lat) ** 2)
    return pd.DataFrame({"Timestamp": times, "lat": np.rad2deg(lat), "lon": lon, "alt_km": alt})


def msis_orbit_mean(state: pd.Series, target_times: pd.Series, version: float = 2.0,
                    step_s: int = 60, **space_weather) -> np.ndarray:
    """NRLMSIS mass density along the orbit, averaged over one orbital period
    centred on each target timestamp (to match 'orbit mean density')."""
    import pymsis

    # -1 = storm-time mode (3-hourly ap history) instead of the daily-ap step
    space_weather.setdefault("geomagnetic_activity", -1)
    period = 2 * np.pi * np.sqrt(state["sma_km"] ** 3 / MU)
    t_start = pd.Timestamp(target_times.min()) - pd.Timedelta(seconds=period)
    t_end = pd.Timestamp(target_times.max()) + pd.Timedelta(seconds=period)
    times = pd.date_range(t_start, t_end, freq=f"{step_s}s")
    trk = propagate(state, times)
    out = pymsis.calculate(trk["Timestamp"].to_numpy().astype("datetime64[s]"),
                           trk["lon"].to_numpy(), trk["lat"].to_numpy(), trk["alt_km"].to_numpy(),
                           version=version, **space_weather)
    rho = np.asarray(out[..., pymsis.Variable.MASS_DENSITY]).reshape(-1)
    s = pd.Series(rho, index=times)
    win = max(int(round(period / step_s)), 1)
    om = s.rolling(win, center=True, min_periods=win // 2).mean()
    return om.reindex(pd.DatetimeIndex(target_times), method="nearest").to_numpy()
