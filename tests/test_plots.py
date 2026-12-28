"""
Tests for quantstats.plots module
"""

import os
import tempfile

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


class TestRollingStatsEmptyAfterDropna:
    """Regression tests for rolling plots when dropna() leaves an empty DataFrame."""

    @pytest.fixture(autouse=True)
    def _use_agg_backend(self):
        matplotlib.use("Agg")
        yield
        plt.close("all")

    @pytest.fixture
    def short_returns(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        return pd.Series(rng.normal(0.001, 0.02, 30), index=dates, name="Strategy")

    @pytest.fixture
    def short_benchmark(self):
        rng = np.random.default_rng(123)
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        return pd.Series(rng.normal(0.0005, 0.015, 30), index=dates, name="Benchmark")

    def test_rolling_volatility_period_exceeds_length(
        self, short_returns, short_benchmark
    ):
        """rolling_volatility should not raise IndexError when period > len(returns)."""
        fig = plots.rolling_volatility(short_returns, show=False)
        assert fig is not None
        expected_start = short_returns.index.date[0].strftime("%e %b '%y")
        expected_end = short_returns.index.date[-1].strftime("%e %b '%y")
        title = fig.axes[0].get_title()
        assert expected_start in title
        assert expected_end in title

        fig_bench = plots.rolling_volatility(short_returns, short_benchmark, show=False)
        assert fig_bench is not None

        df = pd.DataFrame({"A": short_returns, "B": short_benchmark})
        fig_df = plots.rolling_volatility(df, show=False)
        assert fig_df is not None

        fig_df_bench = plots.rolling_volatility(df, short_benchmark, show=False)
        assert fig_df_bench is not None

    def test_rolling_sharpe_period_exceeds_length(self, short_returns, short_benchmark):
        """rolling_sharpe should not raise IndexError when period > len(returns)."""
        fig = plots.rolling_sharpe(short_returns, show=False)
        assert fig is not None
        assert short_returns.index.date[0].strftime("%e %b '%y") in (
            fig.axes[0].get_title()
        )

        fig_bench = plots.rolling_sharpe(short_returns, short_benchmark, show=False)
        assert fig_bench is not None

        df = pd.DataFrame({"A": short_returns, "B": short_benchmark})
        fig_df = plots.rolling_sharpe(df, show=False)
        assert fig_df is not None

    def test_rolling_sortino_period_exceeds_length(
        self, short_returns, short_benchmark
    ):
        """rolling_sortino should not raise IndexError when period > len(returns)."""
        fig = plots.rolling_sortino(short_returns, show=False)
        assert fig is not None
        assert short_returns.index.date[0].strftime("%e %b '%y") in (
            fig.axes[0].get_title()
        )

        fig_bench = plots.rolling_sortino(short_returns, short_benchmark, show=False)
        assert fig_bench is not None

        df = pd.DataFrame({"A": short_returns, "B": short_benchmark})
        fig_df = plots.rolling_sortino(df, show=False)
        assert fig_df is not None

    def test_rolling_beta_window_exceeds_length(self, short_returns, short_benchmark):
        """rolling_beta should not raise IndexError when window > len(returns)."""
        fig = plots.rolling_beta(short_returns, short_benchmark, show=False)
        assert fig is not None

        df = pd.DataFrame({"A": short_returns, "B": short_benchmark})
        fig_df = plots.rolling_beta(df, short_benchmark, show=False)
        assert fig_df is not None

    def test_plot_rolling_stats_empty_series(self):
        """plot_rolling_stats should handle an empty DatetimeIndex without IndexError."""
        empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]), name="Strategy")
        fig = plotting_core.plot_rolling_stats(empty, show=False)
        assert fig is not None
        assert fig.axes[0].get_title() == ""

    def test_plot_rolling_stats_non_overlapping_benchmark(self):
        """plot_rolling_stats should handle non-overlapping benchmark producing empty dropna."""
        dates_a = pd.date_range("2024-01-01", periods=30, freq="D")
        dates_b = pd.date_range("2020-01-01", periods=30, freq="D")
        ret = pd.Series(np.linspace(0.1, 0.2, 30), index=dates_a, name="Strategy")
        bench = pd.Series(np.linspace(0.05, 0.1, 30), index=dates_b, name="Benchmark")

        fig = plotting_core.plot_rolling_stats(ret, benchmark=bench, show=False)
        assert fig is not None
        title = fig.axes[0].get_title()
        assert dates_a.date[0].strftime("%e %b '%y") in title
        assert dates_a.date[-1].strftime("%e %b '%y") in title

    def test_rolling_volatility_short_savefig(self, short_returns, tmp_path):
        """Saving a rolling plot with period > len(returns) should render cleanly."""
        out = tmp_path / "short_vol.png"
        plots.rolling_volatility(short_returns, savefig=str(out), show=False)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_rolling_volatility_short_no_subtitle(self, short_returns):
        """subtitle=False should work cleanly when period > len(returns)."""
        fig = plots.rolling_volatility(short_returns, subtitle=False, show=False)
        assert fig is not None
        assert fig.axes[0].get_title() == ""
