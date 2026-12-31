"""
Regression tests for #630: monthly_returns and distribution crashed on a
single-column DataFrame whose column label is not a string.
"""

import warnings

import pandas as pd
import pytest

from quantstats import stats


@pytest.fixture
def index():
    return pd.to_datetime(["2025-01-02", "2025-01-15", "2025-02-03", "2025-03-04"])


VALUES = [0.01, 0.02, -0.02, 0.03]


def _frames(index):
    return {
        "int label": pd.DataFrame(VALUES, index=index),
        "multiindex label": pd.DataFrame(
            VALUES, index=index, columns=pd.MultiIndex.from_tuples([("Close", "SPY")])
        ),
        "string label": pd.DataFrame({"Strategy": VALUES}, index=index),
    }


@pytest.mark.parametrize("func", [stats.monthly_returns, stats.distribution])
@pytest.mark.parametrize("case", ["int label", "multiindex label", "string label"])
def test_dataframe_with_non_string_column_label(func, case, index):
    frames = _frames(index)
    series = pd.Series(VALUES, index=index)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_frame = func(frames[case], prepare_returns=False)
        from_series = func(series, prepare_returns=False)

    if isinstance(from_series, pd.DataFrame):
        pd.testing.assert_frame_equal(from_frame, from_series)
    else:
        assert from_frame == from_series


@pytest.mark.parametrize("func", [stats.monthly_returns, stats.distribution])
def test_close_column_is_still_picked_case_insensitively(func, index):
    frame = pd.DataFrame({"Open": [0.5] * 4, "Close": VALUES}, index=index)
    series = pd.Series(VALUES, index=index)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_frame = func(frame, prepare_returns=False)
        from_series = func(series, prepare_returns=False)

    if isinstance(from_series, pd.DataFrame):
        pd.testing.assert_frame_equal(from_frame, from_series)
    else:
        assert from_frame == from_series
