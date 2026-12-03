import unittest

import numpy as np
import pandas as pd

from src.starlink.sdi_coverage import median_index


class TestMedianIndex(unittest.TestCase):
    def setUp(self):
        self.w = pd.DataFrame({1: [1.0, 2.0, np.nan], 2: [3.0, np.nan, np.nan], 3: [5.0, 4.0, 9.0]},
                              index=pd.date_range("2024-01-01", periods=3, freq="12h"))

    def test_median_and_count(self):
        s = median_index(self.w)
        self.assertEqual(s["sdi_n"].tolist(), [3, 2, 1])
        self.assertEqual(s["sdi"].tolist(), [3.0, 3.0, 9.0])

    def test_min_sats_gate(self):
        s = median_index(self.w, min_sats=2)
        self.assertTrue(np.isnan(s["sdi"].iloc[2]))
        self.assertEqual(s["sdi"].iloc[0], 3.0)

    def test_subset_uses_only_chosen_satellites(self):
        s = median_index(self.w, ids=[1, 3])
        self.assertEqual(s["sdi"].tolist(), [3.0, 3.0, 9.0])
        s2 = median_index(self.w, ids=[2])
        self.assertEqual(s2["sdi_n"].tolist(), [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
