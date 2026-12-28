"""
Tests for quantstats.plots module
"""

import os
import tempfile
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantstats import plots, stats
from quantstats._plotting import core as plot_core

matplotlib.use("Agg")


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


class TestDrawdownsPeriods:
    """Regression tests for drawdowns_periods / plot_longest_drawdowns."""

    def test_default_title_omits_none_prefix(self, sample_returns):
        """Default title=None should render without a 'None - ' prefix."""
        fig = plots.drawdowns_periods(sample_returns, show=False)
        try:
            assert fig is not None
            assert fig._suptitle is not None
            assert fig._suptitle.get_text() == "Worst 5 Drawdown Periods"
        finally:
            plt.close(fig)

        fig3 = plots.drawdowns_periods(sample_returns, periods=3, show=False)
        try:
            assert fig3 is not None
            assert fig3._suptitle is not None
            assert fig3._suptitle.get_text() == "Worst 3 Drawdown Periods"
        finally:
            plt.close(fig3)

    @pytest.mark.parametrize("empty_title", ["", "   "])
    def test_empty_title_omits_prefix(self, sample_returns, empty_title):
        """Empty or whitespace-only title should render without a leading separator."""
        fig = plots.drawdowns_periods(sample_returns, title=empty_title, show=False)
        try:
            assert fig is not None
            assert fig._suptitle is not None
            assert fig._suptitle.get_text() == "Worst 5 Drawdown Periods"
        finally:
            plt.close(fig)

    def test_custom_title_includes_prefix(self, sample_returns):
        """Non-empty custom title should prefix the drawdown title."""
        fig = plots.drawdowns_periods(sample_returns, title="My Strategy", show=False)
        try:
            assert fig is not None
            assert fig._suptitle is not None
            assert fig._suptitle.get_text() == "My Strategy - Worst 5 Drawdown Periods"
        finally:
            plt.close(fig)

    def test_single_column_dataframe_succeeds_without_warning(self, sample_returns):
        """Single-column DataFrame should plot cleanly without KeyError or warning."""
        df = sample_returns.to_frame(name="Strategy")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            fig = plots.drawdowns_periods(df, show=False)
        try:
            assert fig is not None
            assert fig._suptitle is not None
            assert fig._suptitle.get_text() == "Worst 5 Drawdown Periods"
            multi_col_warnings = [
                w for w in caught if "Only first column will be used" in str(w.message)
            ]
            assert not multi_col_warnings
        finally:
            plt.close(fig)

    def test_multi_column_dataframe_warns_and_uses_first_column(
        self, sample_returns, sample_benchmark
    ):
        """Multi-column DataFrame should warn and plot the first column."""
        df = pd.DataFrame(
            {"First": sample_returns, "Second": sample_benchmark},
        )
        with pytest.warns(UserWarning, match="Only first column will be used"):
            fig = plots.drawdowns_periods(df, show=False)
        try:
            assert fig is not None
            ax = fig.axes[0]
            plotted_y = ax.lines[0].get_ydata()
            expected_y = stats.compsum(sample_returns).to_numpy()
            np.testing.assert_allclose(plotted_y, expected_y)
        finally:
            plt.close(fig)

    def test_core_plot_longest_drawdowns_dataframe_and_empty_raises(
        self, sample_returns
    ):
        """Core plot_longest_drawdowns should also handle DataFrames and reject 0-col DataFrames."""
        fig = plot_core.plot_longest_drawdowns(
            sample_returns.to_frame(), title=None, show=False
        )
        try:
            assert fig is not None
            assert fig._suptitle is not None
            assert fig._suptitle.get_text() == "Worst 5 Drawdown Periods"
        finally:
            plt.close(fig)

        empty_df = pd.DataFrame(index=sample_returns.index)
        with pytest.raises(ValueError, match="at least one column"):
            plot_core.plot_longest_drawdowns(empty_df, show=False)
