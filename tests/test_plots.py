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

from quantstats import plots
from quantstats._plotting import core as plot_core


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


class TestMultiColumnPaletteCycling:
    """Regression tests for DataFrames exceeding the 10-color palette size."""

    @pytest.fixture
    def wide_returns(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=300, freq="D")
        return pd.DataFrame(
            rng.normal(0.0005, 0.01, size=(300, 12)),
            index=dates,
            columns=[f"Strategy_{i}" for i in range(12)],
        )

    @pytest.fixture
    def wide_benchmark(self):
        rng = np.random.default_rng(99)
        dates = pd.date_range("2020-01-01", periods=300, freq="D")
        return pd.Series(
            rng.normal(0.0003, 0.01, size=300),
            index=dates,
            name="Benchmark",
        )

    @pytest.mark.parametrize("grayscale", [False, True])
    @pytest.mark.parametrize("fill", [False, True])
    def test_plot_timeseries_cycles_palette_for_12_columns(
        self, wide_returns, wide_benchmark, grayscale, fill
    ):
        """plot_timeseries wraps colors via modulo instead of raising IndexError."""
        fig = plot_core.plot_timeseries(
            wide_returns,
            benchmark=wide_benchmark,
            fill=fill,
            grayscale=grayscale,
            show=False,
        )
        assert fig is not None
        expected_palette = (
            plot_core._GRAYSCALE_COLORS if grayscale else plot_core._FLATUI_COLORS
        )
        ax = fig.axes[0]
        # Line 0 is benchmark, lines 1..12 are the 12 strategy columns
        strategy_lines = ax.get_lines()[1:13]
        assert len(strategy_lines) == 12
        for i, line in enumerate(strategy_lines):
            assert line.get_color() == expected_palette[(i + 1) % len(expected_palette)]
        plt.close(fig)

    @pytest.mark.parametrize("with_benchmark", [False, True])
    @pytest.mark.parametrize("grayscale", [False, True])
    def test_plot_rolling_stats_cycles_palette_for_12_columns(
        self, wide_returns, wide_benchmark, with_benchmark, grayscale
    ):
        """plot_rolling_stats wraps colors via modulo for >=10 DataFrame columns."""
        fig = plot_core.plot_rolling_stats(
            wide_returns,
            benchmark=wide_benchmark if with_benchmark else None,
            grayscale=grayscale,
            show=False,
        )
        assert fig is not None
        expected_palette = (
            plot_core._GRAYSCALE_COLORS if grayscale else plot_core._FLATUI_COLORS
        )
        ax = fig.axes[0]
        strategy_lines = ax.get_lines()[:12]
        assert len(strategy_lines) == 12
        for i, line in enumerate(strategy_lines):
            assert line.get_color() == expected_palette[(i + 1) % len(expected_palette)]
        plt.close(fig)

    @pytest.mark.parametrize("grayscale", [False, True])
    def test_plot_rolling_beta_cycles_palette_for_12_columns(
        self, wide_returns, wide_benchmark, grayscale
    ):
        """plot_rolling_beta wraps colors via modulo for both window1 and window2."""
        fig = plot_core.plot_rolling_beta(
            wide_returns,
            wide_benchmark,
            window1=60,
            window1_label="60d",
            window2=120,
            window2_label="120d",
            grayscale=grayscale,
            show=False,
        )
        assert fig is not None
        expected_palette = (
            plot_core._GRAYSCALE_COLORS if grayscale else plot_core._FLATUI_COLORS
        )
        ax = fig.axes[0]
        lines = ax.get_lines()
        # First 12 lines are window1, next 12 lines are window2
        for i in range(12):
            expected_color = expected_palette[(i + 1) % len(expected_palette)]
            assert lines[i].get_color() == expected_color
            assert lines[12 + i].get_color() == expected_color
        plt.close(fig)

    def test_wrapper_plots_handle_12_columns(self, wide_returns, wide_benchmark):
        """High-level plot wrappers succeed on a 12-column DataFrame."""
        fig_ret = plots.returns(wide_returns, wide_benchmark, show=False)
        fig_sharpe = plots.rolling_sharpe(wide_returns, wide_benchmark, show=False)
        fig_beta = plots.rolling_beta(wide_returns, wide_benchmark, show=False)
        assert fig_ret is not None
        assert fig_sharpe is not None
        assert fig_beta is not None
        plt.close(fig_ret)
        plt.close(fig_sharpe)
        plt.close(fig_beta)
