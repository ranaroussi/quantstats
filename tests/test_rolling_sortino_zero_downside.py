"""Regression tests for zero downside deviation in rolling_sortino()."""

import warnings

import numpy as np
import pandas as pd
import pytest

from quantstats import stats


class TestRollingSortinoZeroDownside:
    """Windows with no negative excess returns should yield NaN like sortino()."""

    @staticmethod
    def _dates(n: int = 6) -> pd.DatetimeIndex:
        return pd.bdate_range("2024-01-02", periods=n)

    def test_all_positive_window_returns_nan_matching_sortino(self):
        idx = self._dates(6)
        returns = pd.Series([-0.02, -0.01, 0.01, 0.02, 0.03, 0.04], index=idx)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rolling = stats.rolling_sortino(returns, rolling_period=3)

        # Windows [0:3] and [1:4] contain losses and stay finite.
        assert np.isfinite(rolling.iloc[2])
        assert np.isfinite(rolling.iloc[3])
        assert rolling.iloc[2] == pytest.approx(stats.sortino(returns.iloc[0:3]))
        assert rolling.iloc[3] == pytest.approx(stats.sortino(returns.iloc[1:4]))

        # Windows [2:5] and [3:6] have zero downside deviation -> NaN, not +inf.
        assert np.isnan(rolling.iloc[4])
        assert np.isnan(rolling.iloc[5])
        assert np.isnan(stats.sortino(returns.iloc[3:6]))

    def test_all_zero_window_returns_nan_without_warning(self):
        idx = self._dates(5)
        returns = pd.Series([0.0] * 5, index=idx)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rolling = stats.rolling_sortino(returns, rolling_period=3)

        assert rolling.iloc[2:].isna().all()

    def test_rf_pushing_window_non_negative_returns_nan(self):
        idx = self._dates(6)
        # Daily returns of +0.01 against a 5% annual rf (~0.000194/day) leave
        # strictly positive excess returns across the entire series.
        returns = pd.Series([0.01, 0.02, 0.015, 0.03, 0.025, 0.04], index=idx)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rolling = stats.rolling_sortino(
                returns, rf=0.05, rolling_period=3, periods_per_year=252
            )

        assert rolling.iloc[2:].isna().all()
        assert np.isnan(stats.sortino(returns.iloc[3:6], rf=0.05, periods=252))

    def test_dataframe_handles_zero_downside_per_column(self):
        idx = self._dates(6)
        frame = pd.DataFrame(
            {
                "mixed": [-0.02, -0.01, 0.01, 0.02, 0.03, 0.04],
                "all_pos": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            },
            index=idx,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rolling = stats.rolling_sortino(frame, rolling_period=3)

        assert list(rolling.columns) == ["mixed", "all_pos"]
        assert rolling["mixed"].iloc[2] == pytest.approx(
            stats.sortino(frame["mixed"].iloc[0:3])
        )
        assert np.isnan(rolling["mixed"].iloc[4])
        assert np.isnan(rolling["mixed"].iloc[5])
        assert rolling["all_pos"].iloc[2:].isna().all()
        assert not np.isinf(rolling.to_numpy(dtype=float)).any()

    def test_single_period_window_matches_sortino(self):
        idx = self._dates(3)
        returns = pd.Series([0.02, 0.0, -0.02], index=idx)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rolling = stats.rolling_sortino(returns, rolling_period=1, annualize=False)

        assert np.isnan(rolling.iloc[0])
        assert np.isnan(rolling.iloc[1])
        assert rolling.iloc[2] == pytest.approx(-1.0)

    def test_series_mean_stays_finite_with_zero_downside_window(self):
        idx = self._dates(6)
        returns = pd.Series([-0.02, -0.01, 0.01, 0.02, 0.03, 0.04], index=idx)

        rolling = stats.rolling_sortino(returns, rolling_period=3)

        assert np.isfinite(rolling.mean())
