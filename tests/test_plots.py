"""
Tests for quantstats.plots module
"""

import os
import tempfile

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


class TestPlotReturnsBarsNameCollision:
    """Regression tests for column name collisions in plot_returns_bars."""

    @staticmethod
    def _make_distinct_series(returns_name=None, benchmark_name=None):
        dates = pd.date_range("2020-01-01", "2021-12-31", freq="D")
        returns = pd.Series(0.001, index=dates, name=returns_name)
        benchmark = pd.Series(-0.001, index=dates, name=benchmark_name)
        return returns, benchmark

    @staticmethod
    def _extract_bar_series(fig):
        ax = fig.axes[0]
        legend = ax.get_legend()
        labels = [text.get_text() for text in legend.get_texts()] if legend else []
        heights = [
            [float(patch.get_height()) for patch in container]
            for container in ax.containers
        ]
        return labels, heights

    def test_unnamed_series_do_not_overwrite_strategy(self):
        """Two unnamed Series (name=None) keep distinct bars and fallback labels."""
        returns, benchmark = self._make_distinct_series(None, None)
        fig = plot_core.plot_returns_bars(returns, benchmark, show=False)
        labels, heights = self._extract_bar_series(fig)

        assert labels == ["Benchmark", "Strategy"]
        assert len(heights) == 2
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])

    def test_same_name_series_do_not_overwrite_strategy(self):
        """Two Series sharing a name (e.g. 'Close') keep distinct bars and labels."""
        returns, benchmark = self._make_distinct_series("Close", "Close")
        fig = plot_core.plot_returns_bars(returns, benchmark, show=False)
        labels, heights = self._extract_bar_series(fig)

        assert labels == ["Benchmark", "Strategy"]
        assert len(heights) == 2
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])

    def test_same_name_series_respects_custom_returns_label(self):
        """Colliding names use returns_label when distinct from Benchmark."""
        returns, benchmark = self._make_distinct_series("Close", "Close")
        fig = plot_core.plot_returns_bars(
            returns, benchmark, returns_label="Portfolio", show=False
        )
        labels, heights = self._extract_bar_series(fig)

        assert labels == ["Benchmark", "Portfolio"]
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])

    def test_collision_with_returns_label_equal_to_benchmark(self):
        """Even if returns_label='Benchmark', colliding Series remain distinct."""
        returns, benchmark = self._make_distinct_series("Close", "Close")
        fig = plot_core.plot_returns_bars(
            returns, benchmark, returns_label="Benchmark", show=False
        )
        labels, heights = self._extract_bar_series(fig)

        assert labels == ["Benchmark", "Strategy"]
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])

    def test_distinct_custom_names_are_preserved(self):
        """Custom distinct Series names are preserved unchanged."""
        returns, benchmark = self._make_distinct_series("MyStrategy", "SPY")
        fig = plot_core.plot_returns_bars(returns, benchmark, show=False)
        labels, heights = self._extract_bar_series(fig)

        assert labels == ["SPY", "MyStrategy"]
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])

    @pytest.mark.parametrize(
        ("returns_name", "benchmark_name", "expected_labels"),
        [
            ("MyStrategy", None, ["Benchmark", "MyStrategy"]),
            (None, "SPY", ["SPY", "Strategy"]),
            ("Benchmark", None, ["Benchmark", "Strategy"]),
            (None, "Strategy", ["Benchmark", "Strategy"]),
        ],
    )
    def test_partial_none_and_fallback_collisions(
        self, returns_name, benchmark_name, expected_labels
    ):
        """Partial None names preserve custom names and avoid fallback collisions."""
        returns, benchmark = self._make_distinct_series(returns_name, benchmark_name)
        fig = plot_core.plot_returns_bars(returns, benchmark, show=False)
        labels, heights = self._extract_bar_series(fig)

        assert labels == expected_labels
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])

    def test_yearly_returns_wrapper_with_colliding_names(self):
        """plots.yearly_returns preserves strategy bars when Series share a name."""
        returns, benchmark = self._make_distinct_series("Close", "Close")
        fig = plots.yearly_returns(
            returns, benchmark, prepare_returns=False, show=False
        )
        labels, heights = self._extract_bar_series(fig)

        assert labels == ["Benchmark", "Strategy"]
        assert len(heights) == 2
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])

    def test_dataframe_returns_benchmark_name_collision(self):
        """DataFrame returns are not overwritten when benchmark.name collides."""
        dates = pd.date_range("2020-01-01", "2021-12-31", freq="D")
        returns_df = pd.DataFrame(
            {"Close": 0.001, "Alt": 0.002},
            index=dates,
        )
        benchmark = pd.Series(-0.001, index=dates, name="Close")
        fig = plot_core.plot_returns_bars(returns_df, benchmark, show=False)
        labels, heights = self._extract_bar_series(fig)

        assert labels == ["Benchmark", "Close", "Alt"]
        assert len(heights) == 3
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])
        assert all(h2 > h1 for h1, h2 in zip(heights[1], heights[2], strict=True))

    def test_dataframe_returns_benchmark_column_and_name_collision(self):
        """DataFrame already containing 'Benchmark' gets a unique benchmark label."""
        dates = pd.date_range("2020-01-01", "2021-12-31", freq="D")
        returns_df = pd.DataFrame(
            {"Benchmark": 0.001, "Alt": 0.002},
            index=dates,
        )
        benchmark = pd.Series(-0.001, index=dates, name="Benchmark")
        fig = plot_core.plot_returns_bars(returns_df, benchmark, show=False)
        labels, heights = self._extract_bar_series(fig)

        assert labels == ["Benchmark (1)", "Benchmark", "Alt"]
        assert len(heights) == 3
        assert all(val < 0 for val in heights[0])
        assert all(val > 0 for val in heights[1])
