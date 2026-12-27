"""
Tests for quantstats.plots module
"""

import os
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantstats import plots, stats
from quantstats._compat import safe_resample
from quantstats._plotting import core


@pytest.fixture
def sample_returns():
    """Generate sample daily returns for testing."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=500, freq="D")
    returns = pd.Series(np.random.randn(500) * 0.02, index=dates, name="Strategy")
    return returns


@pytest.fixture
def sample_benchmark():
    """Generate sample benchmark returns for testing."""
    np.random.seed(123)
    dates = pd.date_range("2020-01-01", periods=500, freq="D")
    returns = pd.Series(np.random.randn(500) * 0.015, index=dates, name="Benchmark")
    return returns


class TestPlotFunctions:
    """Test that plot functions run without errors."""

    def test_snapshot(self, sample_returns):
        """Test snapshot plot generates without error."""
        # snapshot should work with show=False
        fig = plots.snapshot(sample_returns, show=False)
        assert fig is not None

    def test_returns_plot(self, sample_returns, sample_benchmark):
        """Test returns plot."""
        fig = plots.returns(sample_returns, sample_benchmark, show=False)
        assert fig is not None

    def test_log_returns_plot(self, sample_returns):
        """Test log returns plot."""
        fig = plots.log_returns(sample_returns, show=False)
        assert fig is not None

    def test_yearly_returns(self, sample_returns):
        """Test yearly returns bar chart."""
        fig = plots.yearly_returns(sample_returns, show=False)
        assert fig is not None

    def test_histogram(self, sample_returns, sample_benchmark):
        """Test histogram plot."""
        fig = plots.histogram(sample_returns, sample_benchmark, show=False)
        assert fig is not None

    def test_daily_returns(self, sample_returns, sample_benchmark):
        """Test daily returns scatter plot."""
        fig = plots.daily_returns(sample_returns, sample_benchmark, show=False)
        assert fig is not None

    def test_drawdown(self, sample_returns):
        """Test drawdown plot."""
        fig = plots.drawdown(sample_returns, show=False)
        assert fig is not None

    def test_drawdowns_periods(self, sample_returns):
        """Test drawdown periods plot."""
        fig = plots.drawdowns_periods(sample_returns, show=False)
        assert fig is not None

    def test_rolling_volatility(self, sample_returns):
        """Test rolling volatility plot."""
        fig = plots.rolling_volatility(sample_returns, show=False)
        assert fig is not None

    def test_rolling_sharpe(self, sample_returns):
        """Test rolling Sharpe plot."""
        fig = plots.rolling_sharpe(sample_returns, show=False)
        assert fig is not None

    def test_rolling_sortino(self, sample_returns):
        """Test rolling Sortino plot."""
        fig = plots.rolling_sortino(sample_returns, show=False)
        assert fig is not None

    def test_rolling_beta(self, sample_returns, sample_benchmark):
        """Test rolling beta plot."""
        fig = plots.rolling_beta(sample_returns, sample_benchmark, show=False)
        assert fig is not None

    def test_monthly_heatmap(self, sample_returns):
        """Test monthly heatmap."""
        fig = plots.monthly_heatmap(sample_returns, show=False)
        assert fig is not None

    def test_distribution(self, sample_returns):
        """Test distribution box plot."""
        fig = plots.distribution(sample_returns, show=False)
        assert fig is not None


class TestPlotSaving:
    """Test plot saving functionality."""

    def test_save_to_file(self, sample_returns):
        """Test saving plot to file."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            output_path = f.name

        try:
            plots.returns(sample_returns, savefig=output_path, show=False)
            assert os.path.exists(output_path)
            assert os.path.getsize(output_path) > 0
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def test_save_with_dict_params(self, sample_returns):
        """Test saving plot with dict parameters."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            output_path = f.name

        try:
            plots.returns(
                sample_returns,
                savefig={"fname": output_path, "dpi": 100},
                show=False,
            )
            assert os.path.exists(output_path)
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)


class TestPlotOptions:
    """Test plot configuration options."""

    def test_grayscale_mode(self, sample_returns):
        """Test grayscale plotting mode."""
        fig = plots.returns(sample_returns, grayscale=True, show=False)
        assert fig is not None

    def test_custom_figsize(self, sample_returns):
        """Test custom figure size."""
        fig = plots.returns(sample_returns, figsize=(12, 8), show=False)
        assert fig is not None

    def test_no_subtitle(self, sample_returns):
        """Test plot without subtitle."""
        fig = plots.returns(sample_returns, subtitle=False, show=False)
        assert fig is not None


class TestPlotTimeseriesResample:
    """Regression tests for resampling cumulative/level series in plot_timeseries."""

    @staticmethod
    def _line_ydata_by_label(fig):
        return {line.get_label(): line.get_ydata() for line in fig.axes[0].lines}

    def test_non_compound_resample_uses_last_for_series_and_benchmark(self):
        idx = pd.bdate_range("2024-01-01", "2024-02-29")
        returns = pd.Series(0.01, index=idx, name="Strategy")
        benchmark = pd.Series(0.005, index=idx, name="Benchmark")

        fig = core.plot_timeseries(
            returns,
            benchmark,
            compound=False,
            resample="ME",
            show=False,
        )
        try:
            lines = self._line_ydata_by_label(fig)
            expected_ret = safe_resample(returns.cumsum(), "ME", "last").to_numpy()
            expected_bench = safe_resample(benchmark.cumsum(), "ME", "last").to_numpy()

            np.testing.assert_allclose(lines["Strategy"], expected_ret)
            np.testing.assert_allclose(lines["Benchmark"], expected_bench)
        finally:
            plt.close(fig)

    def test_non_compound_resample_uses_last_for_dataframe(self):
        idx = pd.bdate_range("2024-01-01", "2024-02-29")
        df = pd.DataFrame(
            {"A": 0.01, "B": -0.005},
            index=idx,
        )

        fig = core.plot_timeseries(df, compound=False, resample="ME", show=False)
        try:
            lines = self._line_ydata_by_label(fig)
            expected = safe_resample(df.cumsum(), "ME", "last")

            np.testing.assert_allclose(lines["A"], expected["A"].to_numpy())
            np.testing.assert_allclose(lines["B"], expected["B"].to_numpy())
        finally:
            plt.close(fig)

    def test_compound_resample_uses_last(self):
        idx = pd.bdate_range("2024-01-01", "2024-02-29")
        returns = pd.Series(0.01, index=idx, name="Strategy")
        benchmark = pd.Series(0.005, index=idx, name="Benchmark")

        fig = core.plot_timeseries(
            returns,
            benchmark,
            compound=True,
            resample="ME",
            show=False,
        )
        try:
            lines = self._line_ydata_by_label(fig)
            expected_ret = safe_resample(
                stats.compsum(returns), "ME", "last"
            ).to_numpy()
            expected_bench = safe_resample(
                stats.compsum(benchmark), "ME", "last"
            ).to_numpy()

            np.testing.assert_allclose(lines["Strategy"], expected_ret)
            np.testing.assert_allclose(lines["Benchmark"], expected_bench)
        finally:
            plt.close(fig)

    def test_raw_data_drawdown_resample_uses_last(self):
        idx = pd.bdate_range("2024-01-01", "2024-02-29")
        returns = pd.Series([-0.10] + [0.0] * (len(idx) - 1), index=idx, name="DD")

        fig = plots.drawdown(returns, resample="ME", show=False)
        try:
            lines = self._line_ydata_by_label(fig)
            np.testing.assert_allclose(lines["DD"], [-0.10, -0.10])
        finally:
            plt.close(fig)

    def test_returns_and_log_returns_wrappers_non_compound_resample(self):
        idx = pd.bdate_range("2024-01-01", "2024-02-29")
        returns = pd.Series(0.01, index=idx, name="Strategy")
        expected = safe_resample(returns.cumsum(), "ME", "last").to_numpy()

        for plot_fn in (plots.returns, plots.log_returns):
            fig = plot_fn(
                returns,
                compound=False,
                resample="ME",
                prepare_returns=False,
                show=False,
            )
            try:
                lines = self._line_ydata_by_label(fig)
                np.testing.assert_allclose(lines["Strategy"], expected)
            finally:
                plt.close(fig)

    def test_daily_returns_wrapper_resample_uses_last(self):
        # Multiple observations per day should take end-of-day cumsum, not sum them.
        idx = pd.to_datetime(
            [
                "2024-01-02 10:00",
                "2024-01-02 15:00",
                "2024-01-03 10:00",
                "2024-01-03 15:00",
            ]
        )
        returns = pd.Series([0.01, 0.02, 0.03, 0.04], index=idx, name="Strategy")

        fig = plots.daily_returns(returns, None, prepare_returns=False, show=False)
        try:
            lines = self._line_ydata_by_label(fig)
            np.testing.assert_allclose(lines["Strategy"], [0.03, 0.10])
        finally:
            plt.close(fig)
