import itertools
import math
import statistics

import numpy as np
import pandas as pd
import pytest

from quantstats import stats


@pytest.mark.parametrize("values", list(itertools.permutations([-0.5, 0.01, 0.02])))
def test_montecarlo_sharpe_keeps_first_return(values):
    expected = statistics.mean(values) / statistics.stdev(values) * math.sqrt(252)
    actual = stats.montecarlo_sharpe(pd.Series(values), sims=1, seed=42)
    assert actual["mean"] == pytest.approx(expected)


@pytest.mark.parametrize("length", [4, 25, 252])
def test_montecarlo_sharpe_is_invariant_under_shuffling(length):
    values = np.random.default_rng(28).uniform(-0.08, 0.09, length)
    expected = statistics.mean(values) / statistics.stdev(values) * math.sqrt(252)
    actual = stats.montecarlo_sharpe(pd.Series(values), sims=8, seed=4)
    for field in ["min", "max", "mean", "median", "percentile_5", "percentile_95"]:
        assert actual[field] == pytest.approx(expected, abs=1e-12)
    assert actual["std"] == pytest.approx(0.0, abs=1e-12)
