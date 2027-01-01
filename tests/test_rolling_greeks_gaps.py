"""Rolling regressions must not replace missing observations with zeros."""

import numpy as np
import pandas as pd
import pytest

from quantstats import stats


@pytest.mark.parametrize("missing", ["strategy", "benchmark", "both"])
@pytest.mark.parametrize("position", [0, 5])
def test_rolling_greeks_wait_for_a_complete_window(missing, position):
    idx = pd.bdate_range("2024-01-01", periods=11)
    bench = pd.Series(
        [0.01, -0.02, 0.03, -0.01, 0.05, 0.02, -0.03, 0.04, -0.01, 0.02, 0.01],
        index=idx,
    )
    strat = 2.0 * bench + 0.001
    if missing in ("strategy", "both"):
        strat.iloc[position] = np.nan
    if missing in ("benchmark", "both"):
        bench.iloc[position] = np.nan

    window = 5
    result = stats.rolling_greeks(strat, bench, periods=window)

    pd.testing.assert_index_equal(result.index, idx)
    for end in range(1, len(idx) + 1):
        start = max(0, end - window)
        if end < window or start <= position < end:
            assert result.iloc[end - 1].isna().all()
        else:
            assert result["beta"].iloc[end - 1] == pytest.approx(2.0)
            assert result["alpha"].iloc[end - 1] == pytest.approx(0.001)


def test_rolling_greeks_empty_input():
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date"))
    result = stats.rolling_greeks(empty, empty, periods=5)
    expected = pd.DataFrame(index=empty.index, columns=["beta", "alpha"], dtype=float)
    pd.testing.assert_frame_equal(result, expected)
