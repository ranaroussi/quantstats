"""Regression for idle periods in risk of ruin."""

import numpy as np
import pandas as pd
import pytest

from quantstats import stats


def test_risk_of_ruin_uses_nonzero_observed_trials():
    active = pd.Series([0.02, -0.01, 0.03])
    with_flat_periods = pd.Series([0.02, 0.0, -0.01, np.nan, 0.03, 0.0])
    # Two wins, one loss: ((1 - 2/3) / (1 + 2/3)) ** 3 == 1 / 125.
    assert stats.risk_of_ruin(active, prepare_returns=False) == pytest.approx(0.008)
    assert stats.risk_of_ruin(with_flat_periods, prepare_returns=False) == pytest.approx(0.008)
    frame = pd.DataFrame({"strategy": with_flat_periods, "other": [0, -0.02, 0, 0.01, 0, 0]})
    result = stats.risk_of_ruin(frame, prepare_returns=False)
    assert result["strategy"] == pytest.approx(0.008)
    assert result["other"] == pytest.approx(1 / 9)
