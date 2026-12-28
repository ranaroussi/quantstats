"""
Tests for quantstats.plots module
"""

import os
import tempfile
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantstats import plots
from quantstats._plotting import core as plotting_core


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


class TestHistogramBenchmarkPreparation:
    """Regression tests for benchmark preparation in plots.histogram."""

    @pytest.fixture(autouse=True)
    def _use_agg_backend(self):
        matplotlib.use("Agg", force=True)
        yield
        plt.close("all")

    @pytest.mark.parametrize("prepare_returns", [True, False])
    def test_histogram_single_column_dataframe_benchmark(
        self, sample_returns, sample_benchmark, prepare_returns
    ):
        """1-column DataFrame benchmark should be normalized to a Series."""
        benchmark_df = sample_benchmark.to_frame("Benchmark")
        fig = plots.histogram(
            sample_returns,
            benchmark_df,
            show=False,
            prepare_returns=prepare_returns,
        )
        assert fig is not None
        assert len(fig.axes) > 0
        legend = fig.axes[0].get_legend()
        assert legend is not None
        labels = {text.get_text() for text in legend.get_texts()}
        assert labels == {"Benchmark", "Strategy"}

    @pytest.mark.parametrize("prepare_returns", [True, False])
    def test_histogram_ticker_string_benchmark(self, sample_returns, prepare_returns):
        """Ticker string benchmark should download and align via _prepare_benchmark."""
        wider_dates = pd.date_range("2019-06-01", periods=800, freq="D")
        rng = np.random.default_rng(7)
        downloaded = pd.Series(
            rng.normal(0.0004, 0.012, len(wider_dates)),
            index=wider_dates,
            name="SPY",
        )
        captured = {}
        orig_plot_histogram = plotting_core.plot_histogram

        def spy_plot_histogram(returns, benchmark, *args, **kwargs):
            captured["benchmark"] = benchmark
            return orig_plot_histogram(returns, benchmark, *args, **kwargs)

        with (
            patch(
                "quantstats.utils.download_returns", return_value=downloaded
            ) as mock_download,
            patch.object(
                plotting_core, "plot_histogram", side_effect=spy_plot_histogram
            ),
        ):
            fig = plots.histogram(
                sample_returns,
                "SPY",
                show=False,
                prepare_returns=prepare_returns,
            )

        mock_download.assert_called_once_with("SPY")
        assert fig is not None
        assert isinstance(captured["benchmark"], pd.Series)
        assert captured["benchmark"].index.equals(sample_returns.index)

    def test_histogram_prepare_returns_false_does_not_reprepare_benchmark(
        self, sample_returns
    ):
        """prepare_returns=False should still normalize benchmark without re-running _prepare_returns."""
        raw_benchmark = pd.Series(
            [0.01] * (len(sample_returns) - 1) + [1.5],
            index=sample_returns.index,
            name="Benchmark",
        ).to_frame("Benchmark")
        captured = {}
        orig_plot_histogram = plotting_core.plot_histogram

        def spy_plot_histogram(returns, benchmark, *args, **kwargs):
            captured["benchmark"] = benchmark
            return orig_plot_histogram(returns, benchmark, *args, **kwargs)

        with patch.object(
            plotting_core, "plot_histogram", side_effect=spy_plot_histogram
        ):
            fig = plots.histogram(
                sample_returns,
                raw_benchmark,
                show=False,
                prepare_returns=False,
            )

        assert fig is not None
        assert isinstance(captured["benchmark"], pd.Series)
        assert captured["benchmark"].iloc[-1] == pytest.approx(1.5)
