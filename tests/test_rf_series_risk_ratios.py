"""Date alignment of excess returns with irregular risk-free observations."""

import numpy as np
import pandas as pd
import pytest

from quantstats import utils


def test_rate_before_first_return_survives_deannualization():
    dates = pd.bdate_range("2022-01-03", periods=5)
    returns = pd.Series(0.01, index=dates)
    rf = pd.Series([0.01, 0.05], index=pd.to_datetime(["2021-12-31", "2022-01-07"]))

    excess = utils.to_excess_returns(returns, rf, nperiods=252)
    rates = np.array([0.01, 0.01, 0.01, 0.01, 0.05])
    np.testing.assert_allclose(excess, returns - ((1 + rates) ** (1 / 252) - 1))


def test_off_calendar_rate_is_used_in_each_return_column():
    dates = pd.to_datetime(["2022-01-11", "2022-01-06", "2022-01-10"])
    frame = pd.DataFrame({"a": 0.02, "b": 0.01}, index=dates)
    rf = pd.Series(
        [0.005, 0.002, np.nan],
        index=pd.to_datetime(["2022-01-11", "2022-01-08", "2022-01-10"]),
    )
    result = utils.to_excess_returns(frame, rf)

    expected = frame.sub(pd.Series([0.005, np.nan, 0.002], index=dates), axis=0)
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("zone", [None, "US/Eastern"])
def test_returns_do_not_borrow_a_later_rate(zone):
    dates = pd.date_range("2024-01-01", periods=3, tz=zone)
    returns = pd.Series(0.02, index=dates)
    rf = pd.Series([0.01], index=pd.to_datetime(["2024-01-02"], utc=True))

    result = utils.to_excess_returns(returns, rf)
    np.testing.assert_allclose(result, [np.nan, 0.01, 0.01])


def test_missing_return_date_and_repeated_rate_publications():
    dates = pd.to_datetime(["2024-01-01", None, "2024-01-02"])
    returns = pd.Series(0.02, index=dates)
    rf = pd.Series(
        [0.001, 0.005, np.nan],
        index=pd.to_datetime(["2024-01-01"] * 3),
    )

    result = utils.to_excess_returns(returns, rf)
    np.testing.assert_allclose(result, [0.015, np.nan, 0.015])
