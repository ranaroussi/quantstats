"""
Tests for quantstats.plots module
"""

import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantstats import plots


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


class TestDailyActiveReturns:
    """Regression tests for active returns in plots.daily_returns."""

    def test_active_returns_with_prepare_returns_false(self):
        dates = pd.date_range("2020-01-01", periods=10, freq="D")
        returns = pd.Series([0.02] * 10, index=dates, name="Strategy")
        benchmark = pd.Series([0.01] * 10, index=dates, name="Benchmark")
        expected = (returns - benchmark).cumsum().to_numpy()

        fig_unprepared = plots.daily_returns(
            returns,
            benchmark=benchmark,
            active=True,
            prepare_returns=False,
            show=False,
        )
        fig_prepared = plots.daily_returns(
            returns,
            benchmark=benchmark,
            active=True,
            prepare_returns=True,
            show=False,
        )
        try:
            assert fig_unprepared is not None
            assert fig_prepared is not None
            assert (
                fig_unprepared._suptitle.get_text()
                == "Daily Active Returns (Cumulative Sum)"
            )
            np.testing.assert_allclose(
                fig_unprepared.axes[0].lines[0].get_ydata(), expected
            )
            np.testing.assert_allclose(
                fig_prepared.axes[0].lines[0].get_ydata(), expected
            )
        finally:
            plt.close(fig_unprepared)
            plt.close(fig_prepared)

    @pytest.mark.parametrize("prepare_returns", [True, False])
    def test_active_returns_dataframe_with_series_benchmark(self, prepare_returns):
        dates = pd.date_range("2020-01-01", periods=10, freq="D")
        returns = pd.DataFrame(
            {"Alpha": [0.02] * 10, "Beta": [0.03] * 10},
            index=dates,
        )
        benchmark = pd.Series([0.01] * 10, index=dates, name="Benchmark")

        fig = plots.daily_returns(
            returns,
            benchmark=benchmark,
            active=True,
            prepare_returns=prepare_returns,
            show=False,
        )
        try:
            assert fig is not None
            lines_by_label = {
                line.get_label(): line.get_ydata() for line in fig.axes[0].lines
            }
            assert "Alpha" in lines_by_label
            assert "Beta" in lines_by_label
            np.testing.assert_allclose(
                lines_by_label["Alpha"],
                (returns["Alpha"] - benchmark).cumsum().to_numpy(),
            )
            np.testing.assert_allclose(
                lines_by_label["Beta"],
                (returns["Beta"] - benchmark).cumsum().to_numpy(),
            )
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("prepare_returns", [True, False])
    def test_active_returns_dataframe_benchmark(self, prepare_returns):
        dates = pd.date_range("2020-01-01", periods=10, freq="D")
        returns = pd.DataFrame(
            {"Alpha": [0.02] * 10, "Beta": [0.03] * 10},
            index=dates,
        )
        benchmark = pd.DataFrame({"Bench": [0.01] * 10}, index=dates)

        fig = plots.daily_returns(
            returns,
            benchmark=benchmark,
            active=True,
            prepare_returns=prepare_returns,
            show=False,
        )
        try:
            assert fig is not None
            lines_by_label = {
                line.get_label(): line.get_ydata() for line in fig.axes[0].lines
            }
            np.testing.assert_allclose(
                lines_by_label["Alpha"],
                (returns["Alpha"] - benchmark["Bench"]).cumsum().to_numpy(),
            )
            np.testing.assert_allclose(
                lines_by_label["Beta"],
                (returns["Beta"] - benchmark["Bench"]).cumsum().to_numpy(),
            )
        finally:
            plt.close(fig)

    def test_active_without_benchmark_falls_back_to_daily_returns(self):
        dates = pd.date_range("2020-01-01", periods=10, freq="D")
        returns = pd.Series([0.02] * 10, index=dates, name="Strategy")

        fig = plots.daily_returns(
            returns,
            benchmark=None,
            active=True,
            prepare_returns=False,
            show=False,
        )
        try:
            assert fig is not None
            assert fig._suptitle.get_text() == "Daily Returns (Cumulative Sum)"
            np.testing.assert_allclose(
                fig.axes[0].lines[0].get_ydata(),
                returns.cumsum().to_numpy(),
            )
        finally:
            plt.close(fig)
