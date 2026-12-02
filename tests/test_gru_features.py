"""Forecast-validity and shape checks for the Track A GRU."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from src.eval.official_metric import EPSILON
from src.models.gru_track_a import (
    ResidualGRU,
    decoder_inputs,
    fit_scaler,
    pack_horizons,
    prepare_omni_grid,
    ps_weighted_mse,
    FeatureScaler,
    Z_CLIP,
    windows_at_t0,
)


def _timeline(n=200, start="2024-05-01"):
    t = pd.DataFrame({
        "Timestamp": pd.date_range(start, periods=n, freq="h"),
        "Kp": np.linspace(1.0, 3.0, n),
        "ap_index_nT": np.linspace(4, 15, n),
        "Dst_index_nT": np.linspace(-10, -20, n),
        "f10.7_index": np.linspace(140, 160, n),
        "BZ_nT_GSM": np.linspace(-2, 2, n),
        "SW_Plasma_Speed_km_s": np.linspace(400, 500, n),
        "AE_index_nT": np.linspace(50, 80, n),
    })
    if n > 50:
        t.loc[50, "f10.7_index"] = np.nan
    return t


class WindowTests(unittest.TestCase):
    def test_future_spike_does_not_change_t0_window(self):
        cols = ["Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM", "SW_Plasma_Speed_km_s"]
        base = _timeline()
        spiked = base.copy()
        t0 = pd.Timestamp("2024-05-05 00:00:00")
        spiked.loc[spiked["Timestamp"] > t0, "Kp"] = 9.0
        spiked.loc[spiked["Timestamp"] > t0, "Dst_index_nT"] = -400
        a_t, a_v = prepare_omni_grid(base, cols)
        b_t, b_v = prepare_omni_grid(spiked, cols)
        wa, ma, la = windows_at_t0(a_t, a_v, np.array([t0]), 48)
        wb, mb, lb = windows_at_t0(b_t, b_v, np.array([t0]), 48)
        np.testing.assert_allclose(wa, wb, atol=1e-12)
        np.testing.assert_array_equal(ma, mb)
        self.assertEqual(pd.Timestamp(la[0]), t0)

    def test_mid_hour_t0_uses_previous_hour(self):
        cols = ["Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM", "SW_Plasma_Speed_km_s"]
        times, values = prepare_omni_grid(_timeline(), cols)
        t0 = np.array([np.datetime64("2024-05-02T00:30:00")])
        w, m, last = windows_at_t0(times, values, t0, 12)
        self.assertEqual(pd.Timestamp(last[0]), pd.Timestamp("2024-05-02 00:00:00"))
        self.assertLessEqual(pd.Timestamp(last[0]), pd.Timestamp(t0[0]))
        self.assertEqual(float(m[0, -1]), 1.0)

    def test_short_history_is_left_padded(self):
        cols = ["Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM", "SW_Plasma_Speed_km_s"]
        times, values = prepare_omni_grid(_timeline(n=8), cols)
        t0 = np.array([times[-1]])
        w, m, last = windows_at_t0(times, values, t0, 24)
        self.assertEqual(int(m.sum()), 8)
        self.assertTrue((m[0, :16] == 0).all())
        self.assertTrue((m[0, 16:] == 1).all())
        self.assertTrue((w[0, :16] == 0).all())
        self.assertEqual(pd.Timestamp(last[0]), pd.Timestamp(times[-1]))

    def test_ffill_is_past_only(self):
        cols = ["Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM", "SW_Plasma_Speed_km_s"]
        t = _timeline()
        t.loc[51, "f10.7_index"] = 999.0
        times, values = prepare_omni_grid(t, cols)
        # hour 50 was NaN and should take hour 49, not the later 999
        i50 = 50
        f107 = values[:, cols.index("f10.7_index")]
        self.assertAlmostEqual(float(f107[i50]), float(f107[i49 := 49]), places=6)
        self.assertNotAlmostEqual(float(f107[i50]), 999.0)


class HorizonPackTests(unittest.TestCase):
    def test_rejects_rows_at_or_before_t0(self):
        t0 = pd.Timestamp("2024-05-01 00:00:00")
        meta = pd.DataFrame({"file_id": [1], "t0": [t0]})
        cache = pd.DataFrame({
            "file_id": [1, 1],
            "Timestamp": [t0, t0 + pd.Timedelta(minutes=10)],
            "rho_obs": [1e-12, 1.1e-12],
            "rho_msis": [1e-12, 1e-12],
            "y_log_resid": [0.0, 0.1],
        })
        with self.assertRaises(RuntimeError):
            pack_horizons(cache, meta)

    def test_ps_weight_is_one_at_first_lead(self):
        t0 = pd.Timestamp("2024-05-01 00:00:00")
        meta = pd.DataFrame({"file_id": [7], "t0": [t0]})
        ts = pd.date_range(t0 + pd.Timedelta(minutes=10), periods=5, freq="10min")
        cache = pd.DataFrame({
            "file_id": [7] * 5,
            "Timestamp": ts,
            "rho_obs": np.linspace(1e-12, 1.2e-12, 5),
            "rho_msis": np.full(5, 1e-12),
            "y_log_resid": np.linspace(0, 0.2, 5),
        })
        pack = pack_horizons(cache, meta, max_len=8)
        self.assertAlmostEqual(float(pack["ps_weight"][0, 0]), 1.0, places=6)
        self.assertLess(float(pack["ps_weight"][0, 4]), 1.0)
        self.assertAlmostEqual(float(pack["ps_weight"][0, 4]), EPSILON, places=5)
        self.assertEqual(int(pack["mask"][0].sum()), 5)
        self.assertTrue((pack["mask"][0, 5:] == 0).all())
        self.assertGreater(float(pack["horizon_hours"][0, 0]), 0.0)


class ScalerTests(unittest.TestCase):
    def test_scaler_fits_only_the_provided_rows(self):
        # two clearly different populations; scaler must match the first
        a = np.ones((4, 3, 2), dtype=np.float32) * 10.0
        b = np.ones((4, 3, 2), dtype=np.float32) * 100.0
        mask = np.ones((4, 3), dtype=np.float32)
        static_a = np.ones((4, 3), dtype=np.float32) * 2.0
        static_b = np.ones((4, 3), dtype=np.float32) * 8.0
        msis_a = np.ones((4, 5), dtype=np.float32) * -30.0
        msis_b = np.ones((4, 5), dtype=np.float32) * -10.0
        tmask = np.ones((4, 5), dtype=np.float32)
        sc = fit_scaler(a, mask, static_a, msis_a, tmask)
        np.testing.assert_allclose(sc.omni_mean, [10.0, 10.0], atol=1e-5)
        np.testing.assert_allclose(sc.static_mean, [2.0, 2.0, 2.0], atol=1e-5)
        self.assertAlmostEqual(sc.msis_mean, -30.0, places=5)
        # a scaler accidentally fit on a+b would be near 55 / 5 / -20
        self.assertNotAlmostEqual(float(sc.omni_mean[0]), float(np.concatenate([a, b]).mean()))
        z = sc.transform_omni(b, mask)
        # 100 mapped with mean 10, std floored to 1 -> z=90, clipped to Z_CLIP
        self.assertAlmostEqual(float(np.abs(z).mean()), Z_CLIP, places=5)


class ModelTests(unittest.TestCase):
    def test_forward_shape_and_masked_loss(self):
        torch.manual_seed(480)
        model = ResidualGRU(n_omni=6, n_static=12, n_dec=4, encoder_hidden=8,
                            decoder_hidden=8, static_hidden=8, dropout=0.0)
        B, T, L = 3, 16, 10
        omni = torch.randn(B, T, 6)
        omni_mask = torch.ones(B, T)
        static = torch.randn(B, 12)
        dec_in = torch.randn(B, L, 4)
        y_hat = model(omni, omni_mask, static, dec_in)
        self.assertEqual(tuple(y_hat.shape), (B, L))
        y = torch.zeros(B, L)
        y[:, 0] = 1.0
        mask = torch.zeros(B, L)
        mask[:, 0] = 1.0
        weights = torch.ones(B, L)
        # predictions on masked steps should not change the loss
        y_hat_b = y_hat.clone()
        y_hat_b[:, 1:] = 123.0
        a = ps_weighted_mse(y_hat, y, mask, weights)
        b = ps_weighted_mse(y_hat_b, y, mask, weights)
        self.assertAlmostEqual(float(a.detach()), float(b.detach()), places=6)

    def test_loss_ignores_nan_targets(self):
        y_hat = torch.zeros(2, 3)
        y = torch.tensor([[1.0, float("nan"), 0.0], [0.0, 0.0, float("nan")]])
        mask = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        loss = ps_weighted_mse(y_hat, y, mask, torch.ones(2, 3))
        self.assertAlmostEqual(float(loss.detach()), 1.0, places=6)

    def test_nan_target_gives_finite_gradients(self):
        w = torch.zeros(1, 3, requires_grad=True)
        y_hat = w * 1.0
        y = torch.tensor([[1.0, float("nan"), 0.0]])
        loss = ps_weighted_mse(y_hat, y, torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 3))
        loss.backward()
        self.assertTrue(torch.isfinite(w.grad).all())

    def test_scaler_clips_outliers(self):
        sc = FeatureScaler(np.zeros(2, np.float32), np.ones(2, np.float32),
                           np.zeros(1, np.float32), np.ones(1, np.float32), 0.0, 1.0)
        z = sc.transform_omni(np.full((1, 2, 2), 1e6, np.float32), np.ones((1, 2), np.float32))
        self.assertLessEqual(float(np.abs(z).max()), Z_CLIP)

    def test_decoder_inputs_shape(self):
        h = np.array([[10.0, 24.0, 72.0]], dtype=np.float32)
        z = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        x = decoder_inputs(h, z)
        self.assertEqual(x.shape, (1, 3, 4))
        self.assertAlmostEqual(float(x[0, 2, 0]), 1.0, places=6)  # 72/72
        self.assertAlmostEqual(float(x[0, 1, 1]), 0.0, places=5)  # sin(2π)


if __name__ == "__main__":
    unittest.main()
