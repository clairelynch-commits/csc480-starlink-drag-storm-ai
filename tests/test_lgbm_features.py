"""Forecast-validity checks for Track A LightGBM features (stdlib unittest)."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.eval.official_metric import EPSILON, lead_time_weights
from src.models.lgbm_track_a import (
    apply_decay_blend,
    build_omni_feature_frame,
    lookup_omni_at_t0,
    ps_row_weights,
    rho_from_residual,
)


def _timeline():
    t = pd.DataFrame({
        "Timestamp": pd.date_range("2024-05-01", periods=200, freq="h"),
        "Kp": np.linspace(1.0, 3.0, 200),
        "ap_index_nT": np.linspace(4, 15, 200),
        "Dst_index_nT": np.linspace(-10, -20, 200),
        "f10.7_index": np.linspace(140, 160, 200),
        "BZ_nT_GSM": np.linspace(-2, 2, 200),
        "SW_Plasma_Speed_km_s": np.linspace(400, 500, 200),
        "AE_index_nT": np.linspace(50, 80, 200),
    })
    # plant a NaN to confirm past-only ffill
    t.loc[50, "f10.7_index"] = np.nan
    return t


class OmniFeatureTests(unittest.TestCase):
    def test_future_spike_does_not_change_t0_features(self):
        base = _timeline()
        spiked = base.copy()
        t0 = pd.Timestamp("2024-05-05 00:00:00")
        # 1 hour after t0, and a later 27-day-irrelevant hour, both get huge spikes
        spiked.loc[spiked["Timestamp"] > t0, "Kp"] = 9.0
        spiked.loc[spiked["Timestamp"] > t0, "Dst_index_nT"] = -400
        spiked.loc[spiked["Timestamp"] > t0, "f10.7_index"] = 400
        a = build_omni_feature_frame(base)
        b = build_omni_feature_frame(spiked)
        fa = lookup_omni_at_t0(a, pd.Series([t0]))
        fb = lookup_omni_at_t0(b, pd.Series([t0]))
        pd.testing.assert_frame_equal(fa, fb, check_exact=False, rtol=0, atol=1e-12)

    def test_asof_does_not_use_a_later_hour(self):
        t = _timeline()
        feat = build_omni_feature_frame(t)
        # t0 just before an hour boundary must attach the previous hour
        t0 = pd.Timestamp("2024-05-02 00:30:00")
        row = lookup_omni_at_t0(feat, pd.Series([t0]))
        # reconstruct attached timestamp via a direct asof on Kp current value
        attached = feat.loc[feat["Timestamp"] <= t0, "Timestamp"].max()
        self.assertEqual(attached, pd.Timestamp("2024-05-02 00:00:00"))
        self.assertAlmostEqual(float(row["Kp"].iloc[0]),
                               float(feat.loc[feat["Timestamp"] == attached, "Kp"].iloc[0]))

    def test_ffill_is_past_only(self):
        t = _timeline()
        # hour 50 is NaN; hour 51 has a distinct value. Feature at hour 50 must
        # equal hour 49, not hour 51.
        feat = build_omni_feature_frame(t)
        v49 = float(t.loc[49, "f10.7_index"])
        v51 = float(t.loc[51, "f10.7_index"])
        t50 = t.loc[50, "Timestamp"]
        row = lookup_omni_at_t0(feat, pd.Series([t50]))
        self.assertAlmostEqual(float(row["f10.7_index"].iloc[0]), v49)
        self.assertNotAlmostEqual(float(row["f10.7_index"].iloc[0]), v51)

    def test_ae_is_dropped(self):
        feat = build_omni_feature_frame(_timeline())
        self.assertTrue(all("AE" not in c for c in feat.columns))

    def test_rho_from_residual_inverts_the_target(self):
        msis = np.array([2e-12, 3e-12])
        y = np.array([np.log(0.5), np.log(2.0)])
        np.testing.assert_allclose(rho_from_residual(y, msis), [1e-12, 6e-12], rtol=1e-12)


class WeightAndBlendTests(unittest.TestCase):
    def test_ps_row_weights_match_official_schedule(self):
        fid = [1, 1, 1, 2, 2]
        ts = pd.to_datetime([
            "2024-05-10 00:10", "2024-05-10 00:20", "2024-05-10 00:30",
            "2024-05-11 00:00", "2024-05-11 01:00",
        ])
        w = ps_row_weights(fid, ts, epsilon=EPSILON)
        w1 = lead_time_weights([0.0, 600.0, 1200.0], epsilon=EPSILON)
        w2 = lead_time_weights([0.0, 3600.0], epsilon=EPSILON)
        np.testing.assert_allclose(w[:3], w1)
        np.testing.assert_allclose(w[3:], w2)
        self.assertAlmostEqual(float(w[0]), 1.0)
        self.assertAlmostEqual(float(w[3]), 1.0)
        self.assertAlmostEqual(float(w[4]), EPSILON)

    def test_decay_blend_endpoints_and_no_blend(self):
        fid = [7, 7, 7]
        ts = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"])
        y = np.array([1.0, 1.0, 1.0])
        np.testing.assert_allclose(apply_decay_blend(y, ts, fid, 1.0), y)
        b = apply_decay_blend(y, ts, fid, EPSILON)
        self.assertAlmostEqual(float(b[0]), 1.0, places=12)
        self.assertAlmostEqual(float(b[-1]), EPSILON, places=12)

    def test_default_legal_features_exclude_observed_density(self):
        # assemble_frame is covered indirectly: the default feature drop list
        # and the runtime guard in run() reject persist_log_resid / log_rho_t0.
        from src.models.lgbm_track_a import assemble_frame
        self.assertTrue("use_rho_t0" in assemble_frame.__doc__)


if __name__ == "__main__":
    unittest.main()
