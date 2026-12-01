"""Forecast-validity checks for observed-density persistence."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.eval.score_baselines import persist_predictions, persist_rho_from_series


class PersistRhoTests(unittest.TestCase):
    def test_uses_last_value_at_or_before_t0(self):
        ts = pd.to_datetime(["2024-05-10 00:00", "2024-05-10 01:00", "2024-05-10 02:00"])
        rho = np.array([1e-12, 2e-12, 9e-12])
        t0 = pd.Timestamp("2024-05-10 01:00")
        self.assertAlmostEqual(persist_rho_from_series(ts, rho, t0, leaky=False), 2e-12)

    def test_does_not_use_a_post_t0_row_even_one_second_later(self):
        ts = pd.to_datetime(["2024-05-10 00:59:59", "2024-05-10 01:00:01"])
        rho = np.array([1e-12, 9e-12])
        t0 = pd.Timestamp("2024-05-10 01:00:00")
        self.assertAlmostEqual(persist_rho_from_series(ts, rho, t0, leaky=False), 1e-12)
        # leaky fallback would take the first post-t0 target
        self.assertAlmostEqual(persist_rho_from_series(ts, rho, t0, leaky=True), 9e-12)

    def test_missing_pre_t0_is_nan_not_first_target(self):
        ts = pd.to_datetime(["2024-05-10 01:00:07", "2024-05-10 01:10:07"])
        rho = np.array([3e-12, 4e-12])
        t0 = pd.Timestamp("2024-05-10 01:00:00")
        self.assertTrue(np.isnan(persist_rho_from_series(ts, rho, t0, leaky=False)))
        self.assertAlmostEqual(persist_rho_from_series(ts, rho, t0, leaky=True), 3e-12)

    def test_msis_fallback_when_rho_t0_is_missing(self):
        rho_t0 = np.array([2e-12, np.nan, 3e-12])
        msis = np.array([1e-12, 5e-12, 6e-12])
        np.testing.assert_allclose(persist_predictions(rho_t0, msis), [2e-12, 5e-12, 3e-12])


if __name__ == "__main__":
    unittest.main()
