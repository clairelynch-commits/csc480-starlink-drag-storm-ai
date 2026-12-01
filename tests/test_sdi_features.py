"""Forecast-validity checks for Track B SDI features and PS bootstrap."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.eval.official_metric import propagation_score
from src.models.lgbm_track_b import (
    build_sdi_feature_frame,
    lookup_sdi_at_t0,
    paired_ps_bootstrap,
    sdi_feature_names,
)


def _sdi_grid():
    t = pd.date_range("2024-05-01", periods=20, freq="12h")
    sdi = np.linspace(0.0, 1.9, 20)
    return pd.DataFrame({
        "t": t,
        "sdi": sdi,
        "sdi_raw": sdi + 0.5,
        "kp_max": np.where(np.arange(20) >= 16, 7.0, 2.0),
        "dst_min": -10.0,
    })


class SdiLookupTests(unittest.TestCase):
    def test_feature_names_match_builder(self):
        feat = build_sdi_feature_frame(_sdi_grid(), windows_hours=[24, 72])
        names = sdi_feature_names([24, 72])
        self.assertTrue(set(names).issubset(feat.columns))
        self.assertIn("t", feat.columns)

    def test_future_spike_does_not_change_t0_features(self):
        base = _sdi_grid()
        spiked = base.copy()
        t0 = pd.Timestamp("2024-05-05 00:00:00")
        spiked.loc[spiked["t"] > t0, "sdi"] = 50.0
        spiked.loc[spiked["t"] > t0, "sdi_raw"] = 50.0
        a = lookup_sdi_at_t0(build_sdi_feature_frame(base), pd.Series([t0]))
        b = lookup_sdi_at_t0(build_sdi_feature_frame(spiked), pd.Series([t0]))
        cols = sdi_feature_names([24, 72])
        pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=False, rtol=0, atol=1e-12)
        self.assertEqual(pd.Timestamp(a["t"].iloc[0]), t0)

    def test_mid_bin_t0_uses_previous_bin_end(self):
        feat = build_sdi_feature_frame(_sdi_grid())
        t0 = pd.Timestamp("2024-05-05 06:00:00")  # between 00:00 and 12:00
        row = lookup_sdi_at_t0(feat, pd.Series([t0]))
        self.assertEqual(pd.Timestamp(row["t"].iloc[0]), pd.Timestamp("2024-05-05 00:00:00"))
        self.assertLessEqual(pd.Timestamp(row["t"].iloc[0]), t0)

    def test_trailing_max_ignores_next_bin(self):
        base = _sdi_grid()
        # last bin at or before t0 is 2024-05-05 00:00; spike the next bin only
        t0 = pd.Timestamp("2024-05-05 00:00:00")
        spiked = base.copy()
        spiked.loc[spiked["t"] == pd.Timestamp("2024-05-05 12:00:00"), "sdi"] = 99.0
        row = lookup_sdi_at_t0(build_sdi_feature_frame(spiked), pd.Series([t0]))
        self.assertLess(float(row["sdi_max24h"].iloc[0]), 50.0)

    def test_quiet_baseline_is_closed_left(self):
        # A large quiet SDI only at t0 must not enter the baseline at that bin.
        t = pd.date_range("2024-04-01", periods=60, freq="12h")
        sdi = np.ones(60)
        sdi[-1] = 20.0
        df = pd.DataFrame({"t": t, "sdi": sdi, "sdi_raw": sdi, "kp_max": 2.0, "dst_min": -5.0})
        feat = build_sdi_feature_frame(df, quiet_days=27, quiet_kp=4.0)
        last = feat.iloc[-1]
        self.assertAlmostEqual(float(last["sdi"] - last["sdi_minus_quiet"]), 1.0, places=6)


class BootstrapTests(unittest.TestCase):
    def test_observed_delta_matches_official_ps_difference(self):
        rng = np.random.default_rng(0)
        rows = []
        for fid in range(12):
            ts = pd.date_range("2024-05-10", periods=8, freq="10min")
            truth = 2e-12 * np.ones(8)
            msis = 3e-12 * np.ones(8)
            # model b is closer to truth than model a
            pred_a = msis + rng.normal(0, 4e-13, size=8)
            pred_b = truth + rng.normal(0, 1e-13, size=8)
            for i in range(8):
                rows.append({
                    "file_id": fid, "Timestamp": ts[i],
                    "rho_obs": truth[i], "rho_msis": msis[i],
                    "pred_a": pred_a[i], "pred_b": pred_b[i],
                })
        df = pd.DataFrame(rows)
        ps_a = propagation_score(df["rho_obs"], df["pred_a"], df["rho_msis"], df["Timestamp"], df["file_id"])
        ps_b = propagation_score(df["rho_obs"], df["pred_b"], df["rho_msis"], df["Timestamp"], df["file_id"])
        stats = paired_ps_bootstrap(df, df["pred_a"].to_numpy(), df["pred_b"].to_numpy(),
                                    n_boot=200, seed=1)
        self.assertAlmostEqual(stats["delta_ps_observed"], ps_b - ps_a, places=10)
        self.assertEqual(stats["n_samples"], 12)
        self.assertTrue(stats["delta_ps_ci_lo"] <= stats["delta_ps_ci_hi"])


if __name__ == "__main__":
    unittest.main()
