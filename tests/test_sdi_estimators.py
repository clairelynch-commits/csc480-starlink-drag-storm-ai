"""Correctness and causality checks for the alternative SDI estimators."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.starlink import sdi_estimators as E


def _line(n=60, step=0.4, slope=-0.012, a0=6920.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ep = np.arange(n) * step + 1000.0
    a = a0 + slope * (ep - ep[0]) + noise * rng.standard_normal(n)
    return ep, a


def _broken(n=60, step=0.4, s_old=-0.010, s_new=-0.050, t_break_from_end=2.0):
    ep = np.arange(n) * step + 1000.0
    tb = ep[-1] - t_break_from_end
    a = 6920.0 + s_old * (ep - ep[0]) + (s_new - s_old) * np.maximum(ep - tb, 0.0)
    return ep, a


class EstimatorAccuracy(unittest.TestCase):
    def test_all_recover_constant_slope(self):
        ep, a = _line()
        t = np.array([ep[-1]])
        self.assertAlmostEqual(E.ols_rate(ep, a, t)[0], -0.012, places=9)
        self.assertAlmostEqual(E.ewls_rate(ep, a, t, half_life=1.0)[0], -0.012, places=9)
        self.assertAlmostEqual(E.quad_rate(ep, a, t)[0], -0.012, places=7)
        self.assertAlmostEqual(E.hinge_rate(ep, a, t)[0], -0.012, places=7)
        self.assertAlmostEqual(E.pair_rate(ep, a, t)[0], -0.012, places=9)
        r = E.kalman_rate_at(ep, a, t, q=1e-4, r=1e-4)
        self.assertAlmostEqual(r[0], -0.012, places=3)

    def test_quadratic_derivative_at_window_end(self):
        ep = np.arange(40) * 0.25 + 500.0
        t = ep[-1]
        x = ep - t
        a = 6900.0 - 0.02 * x - 0.003 * x ** 2
        self.assertAlmostEqual(E.quad_rate(ep, a, np.array([t]))[0], -0.02, places=7)

    def test_hinge_returns_recent_segment_slope(self):
        ep, a = _broken()
        r = E.hinge_rate(ep, a, np.array([ep[-1]]), step_days=0.4 * 0 + 0.5)[0]
        self.assertAlmostEqual(r, -0.050, places=3)

    def test_fast_estimators_respond_more_than_ols(self):
        ep, a = _broken(t_break_from_end=1.5)
        t = np.array([ep[-1]])
        ols = E.ols_rate(ep, a, t)[0]
        for r in (E.ewls_rate(ep, a, t, half_life=1.0)[0], E.hinge_rate(ep, a, t)[0],
                  E.pair_rate(ep, a, t)[0], E.kalman_rate_at(ep, a, t, q=1e-3, r=1e-4)[0]):
            self.assertLess(abs(r - (-0.050)), abs(ols - (-0.050)))

    def test_kalman_inflate_absorbs_flagged_jump(self):
        ep, a = _line(n=80, noise=0.005, seed=3)
        a = a.copy()
        a[50:] += 0.8          # a burn raising the orbit by 800 m
        flags = np.zeros(len(ep), bool)
        flags[50] = True
        t = np.array([ep[60]])
        infl = E.kalman_rate_at(ep, a, t, q=1e-5, r=0.005 ** 2, flags=flags, mode="inflate")[0]
        raw = E.kalman_rate_at(ep, a, t, q=1e-5, r=0.005 ** 2, flags=np.zeros_like(flags), mode="inflate",
                               )[0]
        self.assertLess(abs(infl - (-0.012)), 0.005)
        # without the flag the 5-sigma gate still catches the jump
        self.assertLess(abs(raw - (-0.012)), 0.005)


class Causality(unittest.TestCase):
    """Rates at time t must not change when epochs after t are altered or removed."""

    def _check(self, fn):
        ep, a = _line(n=90, noise=0.01, seed=1)
        t = np.array([ep[45] + 0.1, ep[70] + 0.05])
        full = fn(ep, a, t)
        a2 = a.copy()
        a2[ep > t[0]] += np.random.default_rng(9).normal(0, 0.5, (ep > t[0]).sum())
        changed = fn(ep, a2, t[:1])
        cut = ep <= t[0]
        trunc = fn(ep[cut], a[cut], t[:1])
        np.testing.assert_allclose(changed, full[:1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(trunc, full[:1], rtol=0, atol=1e-12)

    def test_window_estimators(self):
        self._check(lambda e, a, t: E.ols_rate(e, a, t))
        self._check(lambda e, a, t: E.ewls_rate(e, a, t, half_life=1.0))
        self._check(lambda e, a, t: E.hinge_rate(e, a, t))
        self._check(lambda e, a, t: E.quad_rate(e, a, t))
        self._check(lambda e, a, t: E.pair_rate(e, a, t))

    def test_kalman_filters(self):
        self._check(lambda e, a, t: E.kalman_rate_at(e, a, t, q=1e-4, r=1e-4))
        self._check(lambda e, a, t: E.kalman_rate_at(e, a, t, q=1e-6, r=1e-4, order=3))
        self._check(lambda e, a, t: E.kalman_rate_at(e, a, t, q=1e-4, r=1e-4,
                                                     flags=np.zeros(len(e), bool), mode="inflate"))

    def test_constellation_filter_is_causal(self):
        rng = np.random.default_rng(2)
        y = rng.normal(0, 3, 200)
        R = np.full(200, 4.0)
        x1, *_ = E.constellation_filter(y, R, q=1.0, order=1)
        y2 = y.copy()
        y2[120:] = 50.0
        x2, *_ = E.constellation_filter(y2, R, q=1.0, order=1)
        np.testing.assert_allclose(x1[:120], x2[:120])
        x3, *_ = E.constellation_filter(y, R, q=1.0, order=2)
        x4, *_ = E.constellation_filter(y2, R, q=1.0, order=2)
        np.testing.assert_allclose(x3[:120], x4[:120])

    def test_bin_kp_has_no_lookahead(self):
        ts = pd.date_range("2024-01-01", periods=72, freq="1h")
        tl = pd.DataFrame({"Timestamp": ts, "Kp": 1.0, "Dst_index_nT": -5.0, "ap_index_nT": 4.0})
        tl.loc[tl["Timestamp"] == pd.Timestamp("2024-01-01 13:00"), "Kp"] = 8.0
        bins = pd.DatetimeIndex(["2024-01-01 12:00", "2024-01-02 00:00"])
        k = E.bin_kp(tl, bins)
        self.assertEqual(float(k["kp_max"].iloc[0]), 1.0)   # spike at 13:00 is after the 12:00 bin end
        self.assertEqual(float(k["kp_max"].iloc[1]), 8.0)

    def test_quiet_baseline_excludes_current_bin(self):
        t = pd.date_range("2024-01-01", periods=80, freq="12h")
        drag = np.full(80, 10.0)
        drag[-1] = 100.0
        sb = pd.DataFrame({"NORAD_CAT_ID": 1, "t": t, "drag": drag})
        kp = pd.DataFrame({"t": t, "kp_max": 1.0})
        out = E.quiet_normalize(sb, kp)
        self.assertAlmostEqual(float(out["drag_base"].iloc[-1]), 10.0)
        self.assertAlmostEqual(float(out["drag_anom"].iloc[-1]), 90.0)


class ConstellationFilter(unittest.TestCase):
    def test_static_level_with_zero_q_is_running_mean(self):
        y = np.array([1.0, 3.0, 2.0, 6.0])
        xf, *_ = E.constellation_filter(y, np.ones(4), q=0.0, order=1, p0=1e9)
        np.testing.assert_allclose(xf, np.cumsum(y) / np.arange(1, 5), rtol=1e-6)

    def test_missing_measurements_predict_only(self):
        y = np.array([1.0, np.nan, np.nan, 3.0])
        xf, pf, _, n = E.constellation_filter(y, np.ones(4), q=0.5, order=1, p0=1e9)
        self.assertEqual(n, 2)
        self.assertEqual(xf[1], xf[0])
        self.assertGreater(pf[2], pf[1])


class RawSequence(unittest.TestCase):
    def test_rawseq_uses_only_bins_at_or_before_t0_minus_lag(self):
        import src.models.lgbm_track_b_estimators as M
        t = pd.date_range("2024-01-01", periods=40, freq="12h")
        series = pd.DataFrame({"t": t, "sdi_meas": np.arange(40, dtype=float)})
        orig = M.load_series
        M.load_series = lambda name: series.copy()
        try:
            f = M.rawseq_features(pd.Series([pd.Timestamp("2024-01-15 06:00")]))
        finally:
            M.load_series = orig
        # last bin <= 2024-01-15 06:00 is 2024-01-15 00:00 = index 28
        self.assertEqual(f["sdi_seq_000h"].iloc[0], 28.0)
        self.assertEqual(f["sdi_seq_012h"].iloc[0], 27.0)
        self.assertEqual(f["sdi_seq_156h"].iloc[0], 15.0)


if __name__ == "__main__":
    unittest.main()
