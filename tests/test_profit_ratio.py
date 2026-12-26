import unittest

import numpy as np
import pandas as pd

from quantstats import stats


class TestProfitRatio(unittest.TestCase):
    def test_frequency_not_payoff(self):
        days = pd.bdate_range("2025-01-02", periods=10)
        a = pd.Series([0.01] * 9 + [-0.01], index=days)
        ratios = stats.profit_ratio(pd.DataFrame({"A": a, "B": -a}))
        self.assertAlmostEqual(ratios["A"], 9)
        self.assertAlmostEqual(ratios["B"], 1 / 9)

    def test_flat_days_and_gaps_do_not_change_counts(self):
        s = pd.Series([0.02, 0.03, 0.01, -0.01, 0.0, np.nan])
        self.assertAlmostEqual(stats.profit_ratio(s), 3)

    def test_balanced(self):
        self.assertAlmostEqual(stats.profit_ratio(pd.Series([0.01, -0.01])), 1)

    def test_one_sided(self):
        self.assertEqual(stats.profit_ratio(pd.Series([-0.01, -0.01])), 0)
        self.assertTrue(np.isnan(stats.profit_ratio(pd.Series([0.01, 0.01]))))
