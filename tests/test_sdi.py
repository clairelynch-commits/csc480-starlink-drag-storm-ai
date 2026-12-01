"""Forecast-validity and slope-engine checks for the Starlink Drag Index."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.starlink.sdi import (
    _add_quiet_baseline,
    _days_since,
    _window_peak,
    _window_slopes,
    mask_maneuvers,
)


def _gp(epochs, a_km, norad=1, bstar=1e-5, alt_km=547.0):
    n = len(epochs)
    return pd.DataFrame({
        "NORAD_CAT_ID": np.full(n, norad, dtype=np.int32),
        "EPOCH": pd.to_datetime(epochs),
        "a_km": np.asarray(a_km, dtype=float),
        "BSTAR": np.full(n, bstar, dtype=float),
        "alt_km": np.full(n, alt_km, dtype=float),
        "MEAN_MOTION": np.full(n, 15.0, dtype=float),
    })


class WindowSlopeTests(unittest.TestCase):
    def test_ols_matches_analytic_and_rejects_future_epochs(self):
        # a(t) = 6920 - 0.01 * days_since_t0  => slope -0.01 km/day
        origin = pd.Timestamp("2024-01-01")
        epochs = pd.date_range(origin, periods=20, freq="12h")
        days = (epochs - origin).total_seconds().to_numpy() / 86400.0
        a = 6920.0 - 0.01 * days
        t = pd.Timestamp("2024-01-06")  # day 5
        t_day = (t - origin).total_seconds() / 86400.0
        sl, n = _window_slopes(days, a, np.array([t_day]), window_days=7, min_points=4)
        self.assertGreaterEqual(int(n[0]), 4)
        self.assertAlmostEqual(float(sl[0]), -0.01, places=10)

        # Inject an epoch 1 hour after the bin end; the window must exclude it.
        days_leak = np.append(days, t_day + 1.0 / 24.0)
        a_leak = np.append(a, 8000.0)
        sl2, n2 = _window_slopes(days_leak, a_leak, np.array([t_day]), window_days=7, min_points=4)
        self.assertEqual(int(n2[0]), int(n[0]))
        self.assertAlmostEqual(float(sl2[0]), float(sl[0]), places=12)

    def test_window_is_open_on_the_left_closed_on_the_right(self):
        origin = pd.Timestamp("2024-01-01")
        # points at t-7d (should be excluded) and t (included)
        epochs = [origin, origin + pd.Timedelta(days=7)]
        days = _days_since(pd.DatetimeIndex(epochs), origin)
        a = np.array([6900.0, 6890.0])
        t_day = 7.0
        sl, n = _window_slopes(days, a, np.array([t_day]), window_days=7, min_points=1, min_span_days=0.0)
        # only the endpoint remains, so n==1 and slope is NaN (min_points default not used; we set 1 but span is 0)
        self.assertEqual(int(n[0]), 1)
        self.assertTrue(np.isnan(sl[0]))


class ManeuverMaskTests(unittest.TestCase):
    def test_pre_burn_epoch_is_not_masked(self):
        # Coast, then a +1 km burn at the last epoch. The pre-burn TLE must stay usable.
        epochs = pd.date_range("2024-01-01", periods=6, freq="12h")
        a = np.array([6920.0, 6919.99, 6919.98, 6919.97, 6919.96, 6921.00])
        g = mask_maneuvers(_gp(epochs, a), adjacent=True)
        self.assertTrue(bool(g["mask_burn"].iloc[-1]))
        self.assertTrue(bool(g["masked"].iloc[-1]))
        self.assertFalse(bool(g["mask_burn"].iloc[-2]))
        self.assertFalse(bool(g["masked"].iloc[-2]))

    def test_epoch_after_a_burn_is_masked_when_adjacent(self):
        epochs = pd.date_range("2024-01-01", periods=6, freq="12h")
        a = np.array([6920.0, 6919.99, 6919.98, 6921.00, 6920.99, 6920.98])
        g = mask_maneuvers(_gp(epochs, a), adjacent=True)
        burn_i = int(np.flatnonzero(g["mask_burn"].to_numpy())[0])
        self.assertEqual(burn_i, 3)
        self.assertTrue(bool(g["masked"].iloc[burn_i + 1]))
        # the epoch before the burn stays clean
        self.assertFalse(bool(g["masked"].iloc[burn_i - 1]))


class BaselineTests(unittest.TestCase):
    def test_quiet_baseline_is_closed_left(self):
        # 12 h grid, 40 bins. Plant a large quiet drag only at the last bin;
        # the baseline at that bin must not see it.
        t = pd.date_range("2024-01-01", periods=40, freq="12h")
        sat = pd.DataFrame({
            "NORAD_CAT_ID": np.int32(1),
            "t": t,
            "drag_clean": np.full(40, 1.0),
            "bstar_clean": np.full(40, 1e-5),
            "usable": True,
        })
        sat.loc[sat.index[-1], "drag_clean"] = 50.0
        daily = pd.DataFrame({
            "day": pd.date_range("2024-01-01", periods=20, freq="D"),
            "kp_max": 2.0,
            "dst_min": -10.0,
        })
        out = _add_quiet_baseline(sat, daily, baseline_days=27, quiet_kp=4.0)
        last = out.iloc[-1]
        self.assertTrue(np.isfinite(last["drag_base"]))
        self.assertAlmostEqual(float(last["drag_base"]), 1.0, places=6)
        self.assertAlmostEqual(float(last["drag_anom"]), 49.0, places=6)


class EventStatTests(unittest.TestCase):
    def test_peak_includes_week_end_bin(self):
        sdi = pd.DataFrame({
            "t": pd.to_datetime(["2024-05-10 12:00", "2024-05-16 12:00", "2024-05-17 00:00"]),
            "sdi": [1.0, 5.0, 7.0],
        })
        start, end = pd.Timestamp("2024-05-10"), pd.Timestamp("2024-05-17")
        self.assertAlmostEqual(_window_peak(sdi, "sdi", start, end), 7.0)
        # half-open median used for the week-median statistic excludes the end bin
        from src.starlink.sdi import _window_median
        self.assertAlmostEqual(_window_median(sdi, "sdi", start, end), 3.0)


if __name__ == "__main__":
    unittest.main()
