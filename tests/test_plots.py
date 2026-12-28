"""
Tests for quantstats.plots module
"""

import os
import tempfile
import warnings
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantstats import plots, stats, utils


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


class TestMonthlyHeatmapActiveBenchmark:
    """Regression tests for monthly_heatmap with active=True and various benchmarks."""

    @pytest.fixture(autouse=True)
    def _use_agg_backend(self):
        matplotlib.use("Agg", force=True)
        yield
        plt.close("all")

    def test_monthly_heatmap_active_ticker_benchmark(self, sample_returns):
        """Ticker string benchmark with active=True should prepare and align benchmark."""
        bench_dates = pd.date_range("2019-01-01", "2022-12-31", freq="D")
        rng = np.random.default_rng(7)
        downloaded_bench = pd.Series(
            rng.normal(0.0003, 0.01, len(bench_dates)),
            index=bench_dates,
            name="SPY",
        )

        with patch(
            "quantstats.utils.download_returns", return_value=downloaded_bench
        ) as mock_download:
            fig = plots.monthly_heatmap(
                sample_returns,
                benchmark="SPY",
                active=True,
                show=False,
            )

        mock_download.assert_called_once_with("SPY")
        assert fig is not None

        ax = fig.axes[0]
        assert "Monthly Active Returns (%)" in ax.get_title()

        expected_bench = utils._prepare_benchmark(
            downloaded_bench, sample_returns.index
        )
        expected_active = (
            stats.monthly_returns(sample_returns, eoy=False, compounded=True)
            - stats.monthly_returns(
                expected_bench, eoy=False, compounded=True, prepare_returns=False
            )
        ) * 100

        yticklabels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert yticklabels == list(expected_active.index)

        plotted = np.asarray(ax.collections[0].get_array()).reshape(
            expected_active.shape
        )
        np.testing.assert_allclose(plotted, expected_active.to_numpy(), rtol=1e-12)

    def test_monthly_heatmap_active_dataframe_benchmark(self, sample_returns):
        """Single-column DataFrame benchmark with active=True should align without warnings."""
        bench_dates = pd.date_range("2019-01-01", "2022-12-31", freq="D")
        rng = np.random.default_rng(11)
        benchmark_df = pd.DataFrame(
            {"SPY": rng.normal(0.0002, 0.01, len(bench_dates))},
            index=bench_dates,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = plots.monthly_heatmap(
                sample_returns,
                benchmark=benchmark_df,
                active=True,
                eoy=True,
                compounded=False,
                show=False,
            )

        df_warnings = [
            w for w in caught if "Pandas DataFrame was passed" in str(w.message)
        ]
        assert df_warnings == []
        assert fig is not None

        ax = fig.axes[0]
        expected_bench = utils._prepare_benchmark(benchmark_df, sample_returns.index)
        expected_active = (
            stats.monthly_returns(sample_returns, eoy=True, compounded=False)
            - stats.monthly_returns(
                expected_bench, eoy=True, compounded=False, prepare_returns=False
            )
        ) * 100

        yticklabels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert yticklabels == list(expected_active.index)
        xticklabels = [tick.get_text() for tick in ax.get_xticklabels()]
        assert xticklabels == list(expected_active.columns)

        plotted = np.asarray(ax.collections[0].get_array()).reshape(
            expected_active.shape
        )
        np.testing.assert_allclose(plotted, expected_active.to_numpy(), rtol=1e-12)

    def test_monthly_heatmap_inactive_ticker_does_not_download(self, sample_returns):
        """When active=False, a ticker string benchmark should not trigger a download."""
        with patch("quantstats.utils.download_returns") as mock_download:
            fig = plots.monthly_heatmap(
                sample_returns,
                benchmark="SPY",
                active=False,
                show=False,
            )

        mock_download.assert_not_called()
        assert fig is not None
        assert "Monthly Returns (%)" in fig.axes[0].get_title()
