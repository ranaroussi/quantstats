"""Regression tests for NaN handling in stats.drawdown_details()."""

import numpy as np
import pandas as pd
import pytest

from quantstats import stats


class TestDrawdownDetailsNaN:
    """Missing (NaN) observations must not crash or corrupt drawdown periods."""

    @staticmethod
    def _sample_drawdown() -> pd.Series:
        idx = pd.to_datetime(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
        )
        return pd.Series([0.0, -0.10, -0.05, 0.0, -0.03], index=idx)

    def test_calendar_reindexed_series_matches_clean_series(self):
        """Leading, interior, and trailing NaNs from calendar alignment must match."""
        dd_raw = self._sample_drawdown()
        calendar = pd.date_range("2024-01-01", periods=10, freq="D")
        dd_reindexed = dd_raw.reindex(calendar)

        expected = stats.drawdown_details(dd_raw)
        result = stats.drawdown_details(dd_reindexed)

        pd.testing.assert_frame_equal(result, expected)

    def test_leading_nans_before_flat_start_do_not_crash(self):
        """A NaN before the first 0.0 used to insert a NaN-only slice and crash."""
        idx = pd.date_range("2024-01-01", periods=6, freq="D")
        dd = pd.Series([np.nan, np.nan, 0.0, -0.10, -0.05, 0.0], index=idx)

        result = stats.drawdown_details(dd)

        assert len(result) == 1
        row = result.iloc[0]
        assert row["start"] == "2024-01-04"
        assert row["valley"] == "2024-01-04"
        assert row["end"] == "2024-01-05"
        assert row["days"] == 2
        assert row["max drawdown"] == pytest.approx(-10.0)
        assert row["99% max drawdown"] == pytest.approx(-5.0)

    def test_trailing_nans_do_not_extend_drawdown_end_or_days(self):
        """Trailing NaNs after an unrecovered drawdown must not land on a NaN date."""
        idx = pd.date_range("2024-01-01", periods=5, freq="D")
        dd = pd.Series([0.0, -0.10, -0.05, np.nan, np.nan], index=idx)

        result = stats.drawdown_details(dd)

        assert len(result) == 1
        row = result.iloc[0]
        assert row["start"] == "2024-01-02"
        assert row["valley"] == "2024-01-02"
        assert row["end"] == "2024-01-03"
        assert row["days"] == 2
        assert row["max drawdown"] == pytest.approx(-10.0)

    def test_interior_nans_do_not_shift_recovery_dates(self):
        """Non-trading NaN gaps between drawdowns must not inflate end dates or days."""
        idx = pd.date_range("2024-01-01", periods=8, freq="D")
        dd = pd.Series(
            [0.0, -0.10, np.nan, np.nan, 0.0, -0.20, np.nan, np.nan], index=idx
        )

        result = stats.drawdown_details(dd)

        assert len(result) == 2
        assert result.iloc[0]["start"] == "2024-01-02"
        assert result.iloc[0]["end"] == "2024-01-02"
        assert result.iloc[0]["days"] == 1
        assert result.iloc[1]["start"] == "2024-01-06"
        assert result.iloc[1]["end"] == "2024-01-06"
        assert result.iloc[1]["days"] == 1
        assert result.iloc[1]["max drawdown"] == pytest.approx(-20.0)

    def test_all_nan_series_returns_empty_schema(self):
        idx = pd.date_range("2024-01-01", periods=4, freq="D")
        dd = pd.Series([np.nan] * 4, index=idx)

        result = stats.drawdown_details(dd)

        assert result.empty
        assert list(result.columns) == [
            "start",
            "valley",
            "end",
            "days",
            "max drawdown",
            "99% max drawdown",
        ]

    def test_dataframe_with_all_nan_column_preserves_active_column(self):
        idx = pd.date_range("2024-01-01", periods=5, freq="D")
        frame = pd.DataFrame(
            {
                "active": [np.nan, 0.0, -0.10, np.nan, 0.0],
                "missing": [np.nan] * 5,
            },
            index=idx,
        )

        result = stats.drawdown_details(frame)

        assert len(result) == 1
        assert result[("active", "start")].iloc[0] == "2024-01-03"
        assert result[("active", "end")].iloc[0] == "2024-01-03"
        assert result[("active", "max drawdown")].iloc[0] == pytest.approx(-10.0)
        assert result["missing"].isna().all().all()
