import numpy as np
import pandas as pd
import pytest

from quantstats import reports


def test_metrics_starts_at_first_nonzero_return_of_price_benchmark():
    dates = pd.date_range("2024-01-01", periods=10)
    strategy = pd.Series(
        [0.25, 0.20, -0.01, 0.02, 0.01, -0.02, 0.03, 0.01, -0.01, 0.02], index=dates
    )
    prices = pd.Series([100, 100, 101, 99, 100, 101, 100, 101, 102, 100], index=dates)

    metrics = reports.metrics(strategy, benchmark=prices, display=False)

    # The first two benchmark returns are missing and zero, respectively.
    assert (metrics.loc["Start Period"] == "2024-01-03").all()
    assert metrics.loc["Cumulative Return", "Strategy"] == pytest.approx(0.05)


@pytest.mark.parametrize("as_frame", [False, True])
def test_match_dates_skips_leading_missing_returns_but_keeps_later_gaps(as_frame):
    dates = pd.date_range("2024-01-01", periods=5)
    strategy = pd.Series([np.nan, 0.0, -0.01, np.nan, 0.02], index=dates)
    benchmark = pd.Series([0.01, 0.02, 0.03, -0.01, 0.01], index=dates)
    if as_frame:
        strategy = pd.DataFrame({"first": strategy, "second": benchmark})

    aligned, reference = reports._match_dates(strategy, benchmark)

    if as_frame:
        pd.testing.assert_frame_equal(aligned, strategy.iloc[2:])
    else:
        pd.testing.assert_series_equal(aligned, strategy.iloc[2:])
    pd.testing.assert_series_equal(reference, benchmark.iloc[2:])
