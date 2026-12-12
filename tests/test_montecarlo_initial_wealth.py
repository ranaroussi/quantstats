import itertools

import numpy as np
import pandas as pd
import pytest

from quantstats import stats


@pytest.mark.parametrize("values", list(itertools.permutations([-0.1, -0.2, -0.3])))
def test_montecarlo_includes_initial_wealth(values):
    mc = stats.montecarlo(pd.Series(values), sims=8, bust=-0.45, seed=42)
    # Every order is decreasing from 1 to .9 * .8 * .7 = .504.
    assert mc.maxdd["min"] == pytest.approx(-0.496)
    assert mc.maxdd["max"] == pytest.approx(-0.496)
    assert mc.bust_probability == 1.0


@pytest.mark.parametrize("values, expected", [([-0.1], -0.1), ([0.1, 0.2], 0.0)])
def test_montecarlo_initial_wealth_controls(values, expected):
    mc = stats.montecarlo(pd.Series(values), sims=2, seed=42)
    assert mc.maxdd["min"] == pytest.approx(expected)
    assert mc.maxdd["max"] == pytest.approx(expected)


@pytest.mark.parametrize("length", [4, 25, 252])
def test_montecarlo_drawdown_matches_independent_peak_loop(length):
    values = np.random.default_rng(28).uniform(-0.08, 0.09, length)
    mc = stats.montecarlo(pd.Series(values), sims=8, bust=-0.2, seed=4)
    expected = []
    for column in mc.data:
        peak, worst = 1.0, 0.0
        for wealth in mc.data[column] + 1:
            peak = max(peak, wealth)
            worst = min(worst, wealth / peak - 1)
        expected.append(worst)
    assert mc.maxdd["min"] == pytest.approx(min(expected))
    assert mc.maxdd["max"] == pytest.approx(max(expected))
    assert mc.bust_probability == sum(x <= -0.2 for x in expected) / len(expected)
