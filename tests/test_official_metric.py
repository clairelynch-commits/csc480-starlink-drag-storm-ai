"""Sanity checks for the official Propagation Score (stdlib unittest)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.official_metric import (
    DensityModelEvaluator,
    EPSILON,
    _pad_or_truncate,
    lead_time_weights,
    propagation_score,
    rmse,
)


def _series(n=12, dt="10min", start="2024-05-10"):
    t = pd.date_range(start, periods=n, freq=dt)
    msis = 2e-12 * np.ones(n)
    truth = 1e-12 * np.ones(n)  # so MSIS is not a perfect forecast
    return t, truth, msis


class OfficialMetricTests(unittest.TestCase):
    def test_pad_or_truncate(self):
        self.assertEqual(len(_pad_or_truncate([1.0, 2.0], 5)), 5)
        self.assertTrue(np.isnan(_pad_or_truncate([1.0, 2.0], 5)[-1]))
        np.testing.assert_array_equal(_pad_or_truncate([1.0, 2.0, 3.0], 2), [1.0, 2.0])
        np.testing.assert_array_equal(_pad_or_truncate([1.0, 2.0], 2), [1.0, 2.0])

    def test_pred_equals_msis_is_zero(self):
        t, truth, msis = _series()
        ps = propagation_score(truth, msis, msis, t, file_ids=["1"] * len(t))
        self.assertTrue(np.isfinite(ps))
        self.assertAlmostEqual(ps, 0.0, places=12)

    def test_perfect_prediction_is_one(self):
        t, truth, msis = _series()
        ps = propagation_score(truth, truth, msis, t, file_ids=["1"] * len(t))
        self.assertAlmostEqual(ps, 1.0, places=12)

    def test_placeholder_rows_are_dropped(self):
        t, truth, msis = _series(n=8)
        pred = truth.copy()
        truth = truth.copy()
        truth[3] = 9.99e32
        ps = propagation_score(truth, pred, msis, t, file_ids=["1"] * len(t))
        self.assertTrue(np.isfinite(ps))
        # remaining finite rows are a perfect forecast
        self.assertAlmostEqual(ps, 1.0, places=12)

    def test_json_evaluator_matches_array_api(self):
        t, truth, msis = _series(n=6)
        pred = truth * 1.1
        gt = {"7": {
            "Timestamp": [x.isoformat() for x in t],
            "Orbit Mean Density (kg/m^3)": truth.tolist(),
            "MSIS Orbit Mean Density (kg/m^3)": msis.tolist(),
        }}
        part = {"7": {
            "Timestamp": [x.isoformat() for x in t],
            "Orbit Mean Density (kg/m^3)": pred.tolist(),
        }}
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "gt.json"
            p = Path(d) / "pr.json"
            g.write_text(json.dumps(gt))
            p.write_text(json.dumps(part))
            ev = DensityModelEvaluator(str(g), str(p))
            ps_json = ev.score()
        ps_arr = propagation_score(truth, pred, msis, t, file_ids=["7"] * len(t))
        self.assertAlmostEqual(ps_json, ps_arr, places=12)

    def test_rmse_helper(self):
        self.assertAlmostEqual(rmse([0.0, 0.0], [3.0, 4.0]), 5.0 / np.sqrt(2))
        self.assertTrue(np.isnan(rmse([np.nan], [np.nan])))

    def test_lead_time_weights_match_official_endpoints(self):
        w = lead_time_weights([0.0, 3600.0, 7200.0], epsilon=EPSILON)
        self.assertEqual(len(w), 3)
        self.assertAlmostEqual(float(w[0]), 1.0, places=12)
        self.assertAlmostEqual(float(w[-1]), EPSILON, places=12)
        self.assertTrue(np.all(np.diff(w) < 0))
        np.testing.assert_array_equal(lead_time_weights([0.0]), [1.0])


if __name__ == "__main__":
    unittest.main()
