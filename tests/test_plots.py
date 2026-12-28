"""
Tests for quantstats.plots module
"""

import os
import tempfile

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

    def test_histogram_unnamed_series(self, sample_returns, sample_benchmark):
        """Test histogram with two unnamed Series assigns distinct fallback labels."""
        unnamed_returns = sample_returns.rename(None)
        unnamed_benchmark = sample_benchmark.rename(None)
        fig = plots.histogram(unnamed_returns, unnamed_benchmark, show=False)
        assert fig is not None
        legend = fig.axes[0].get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == ["Benchmark", "Strategy"]

    def test_histogram_same_named_series(self, sample_returns, sample_benchmark):
        """Test histogram with two Series sharing the same name disambiguates labels."""
        returns_close = sample_returns.rename("Close")
        benchmark_close = sample_benchmark.rename("Close")
        fig = plots.histogram(returns_close, benchmark_close, show=False)
        assert fig is not None
        legend = fig.axes[0].get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == [
            "Close (Benchmark)",
            "Close (Strategy)",
        ]

    def test_histogram_preserves_distinct_names(self, sample_returns, sample_benchmark):
        """Test histogram preserves distinct custom Series names."""
        custom_returns = sample_returns.rename("Alpha")
        custom_benchmark = sample_benchmark.rename("SPY")
        fig = plots.histogram(custom_returns, custom_benchmark, show=False)
        assert fig is not None
        legend = fig.axes[0].get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == ["SPY", "Alpha"]

    def test_histogram_fallback_name_collision(self, sample_returns, sample_benchmark):
        """Test histogram disambiguates when explicit name matches fallback label."""
        fig_ret_bench = plots.histogram(
            sample_returns.rename("Benchmark"),
            sample_benchmark.rename(None),
            show=False,
        )
        assert fig_ret_bench is not None
        legend = fig_ret_bench.axes[0].get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == [
            "Benchmark",
            "Benchmark (Strategy)",
        ]

        fig_bench_strat = plots.histogram(
            sample_returns.rename(None),
            sample_benchmark.rename("Strategy"),
            show=False,
        )
        assert fig_bench_strat is not None
        legend = fig_bench_strat.axes[0].get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == [
            "Strategy (Benchmark)",
            "Strategy",
        ]

    def test_histogram_dataframe_benchmark_name_collision(
        self, sample_returns, sample_benchmark
    ):
        """Test histogram with DataFrame returns colliding with benchmark name."""
        df_returns = pd.DataFrame(
            {
                "Close": sample_returns,
                "Alt": sample_returns * 0.8,
            }
        )
        benchmark_close = sample_benchmark.rename("Close")
        fig = plots.histogram(df_returns, benchmark_close, show=False)
        assert fig is not None
        legend = fig.axes[0].get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == [
            "Close (Benchmark)",
            "Close",
            "Alt",
        ]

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
