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

from quantstats import plots, utils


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


class TestEarningsDataFrame:
    """Regression tests for plots.earnings with DataFrame inputs (headless Agg)."""

    @pytest.fixture(autouse=True)
    def _use_agg_backend(self):
        matplotlib.use("Agg")
        plt.switch_backend("Agg")
        yield
        plt.close("all")

    def test_earnings_single_column_dataframe_matches_series(self, sample_returns):
        """Single-column DataFrame should match Series subtitle and peak marker."""
        df_single = sample_returns.to_frame()

        fig_series = plots.earnings(sample_returns, subtitle=True, show=False)
        fig_df = plots.earnings(df_single, subtitle=True, show=False)
        fig_df_no_sub = plots.earnings(df_single, subtitle=False, show=False)

        assert fig_series is not None
        assert fig_df is not None
        assert fig_df_no_sub is not None

        ax_series = fig_series.axes[0]
        ax_df = fig_df.axes[0]
        assert ax_df.get_title() == ax_series.get_title()
        assert "P&L:" in ax_df.get_title()

        # Peak marker must land on the actual maximum date, not index[0]
        portfolio = utils.make_portfolio(sample_returns)
        expected_peak_date = portfolio.idxmax()
        expected_peak_val = float(portfolio.max())

        for fig in (fig_series, fig_df, fig_df_no_sub):
            marker_line = fig.axes[0].lines[0]
            xdata = marker_line.get_xdata()
            ydata = np.asarray(marker_line.get_ydata(), dtype=float)
            valid = ~np.isnan(ydata)
            assert valid.sum() == 1
            assert pd.Timestamp(xdata[valid][0]) == expected_peak_date
            assert ydata[valid][0] == pytest.approx(expected_peak_val)

    def test_earnings_single_column_default_int_name(self, sample_returns):
        """Single-column DataFrame with default column name 0 renders cleanly."""
        df_zero = pd.DataFrame(sample_returns.values, index=sample_returns.index)
        fig = plots.earnings(df_zero, subtitle=True, show=False)
        assert fig is not None
        assert "P&L:" in fig.axes[0].get_title()

    @pytest.mark.parametrize("subtitle", [True, False])
    def test_earnings_multi_column_dataframe(
        self, sample_returns, sample_benchmark, subtitle
    ):
        """Multi-column DataFrame should plot every column and peak without crashing."""
        df_multi = pd.DataFrame(
            {"Strategy": sample_returns, "Benchmark": sample_benchmark}
        )
        original = df_multi.copy()

        fig = plots.earnings(df_multi, subtitle=subtitle, show=False)
        assert fig is not None
        pd.testing.assert_frame_equal(df_multi, original)

        ax = fig.axes[0]
        # 2 columns x (1 peak marker + 1 earnings curve) = 4 lines
        assert len(ax.lines) == 4

        legend = ax.get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == ["Strategy", "Benchmark"]

        if subtitle:
            assert "-" in ax.get_title()
        else:
            assert ax.get_title() == ""

        portfolio = utils.make_portfolio(df_multi)
        for idx, col in enumerate(df_multi.columns):
            marker_line = ax.lines[idx * 2]
            xdata = marker_line.get_xdata()
            ydata = np.asarray(marker_line.get_ydata(), dtype=float)
            valid = ~np.isnan(ydata)
            assert valid.sum() == 1
            assert pd.Timestamp(xdata[valid][0]) == portfolio[col].idxmax()
            assert ydata[valid][0] == pytest.approx(float(portfolio[col].max()))

    def test_earnings_many_columns_and_grayscale(self, sample_returns):
        """Multi-column DataFrame with >5 columns cycles colors safely and supports grayscale."""
        df_wide = pd.DataFrame(
            {f"S{i}": sample_returns * (1 + 0.1 * i) for i in range(7)},
            index=sample_returns.index,
        )

        fig_color = plots.earnings(df_wide, subtitle=True, show=False)
        fig_gray = plots.earnings(df_wide, grayscale=True, subtitle=True, show=False)

        assert fig_color is not None
        assert fig_gray is not None
        assert len(fig_color.axes[0].lines) == 14
        assert len(fig_gray.axes[0].lines) == 14
