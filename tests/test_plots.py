"""
Tests for quantstats.plots module
"""

import os
import tempfile

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantstats import plots
from quantstats._plotting.core import plot_table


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


class TestPlotTable:
    """Regression tests for plot_table styling and immutability."""

    def test_header_text_contrasts_with_facecolor(self):
        """Header row text must be white on black background, not black-on-black."""
        plt.switch_backend("Agg")
        df = pd.DataFrame({"Metric": ["CAGR", "Sharpe"], "Value": ["12%", "1.5"]})

        fig = plot_table(df, header=True, show=False)
        try:
            assert fig is not None
            fig.canvas.draw()
            table = fig.axes[0].tables[0]
            cells = table.get_celld()

            header_cells = [cell for (row, _), cell in cells.items() if row == 0]
            data_cells = [cell for (row, _), cell in cells.items() if row > 0]
            assert len(header_cells) == len(df.columns)
            assert len(data_cells) == df.size

            for cell in header_cells:
                facecolor = mcolors.to_hex(cell.get_facecolor())
                textcolor = mcolors.to_hex(cell.get_text().get_color())
                assert facecolor == "#000000"
                assert textcolor == "#ffffff"
                assert textcolor != facecolor
                assert cell.get_text().get_weight() == "bold"

            for cell in data_cells:
                facecolor = mcolors.to_hex(cell.get_facecolor())
                textcolor = mcolors.to_hex(cell.get_text().get_color())
                assert textcolor == "#000000"
                assert textcolor != facecolor
        finally:
            if fig is not None:
                plt.close(fig)

    def test_columns_param_does_not_mutate_input_dataframe(self):
        """Passing columns= must not mutate the caller's DataFrame in-place."""
        plt.switch_backend("Agg")
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        original_columns = list(df.columns)

        fig = plot_table(df, columns=["Col A", "Col B"], header=True, show=False)
        try:
            assert fig is not None
            assert list(df.columns) == original_columns

            table = fig.axes[0].tables[0]
            cells = table.get_celld()
            rendered_headers = [
                cells[(0, col)].get_text().get_text() for col in range(len(df.columns))
            ]
            assert rendered_headers == ["Col A", "Col B"]
            for col in range(len(df.columns)):
                cell = cells[(0, col)]
                assert mcolors.to_hex(cell.get_facecolor()) == "#000000"
                assert mcolors.to_hex(cell.get_text().get_color()) == "#ffffff"
        finally:
            if fig is not None:
                plt.close(fig)

    def test_header_false_and_vertical_orient_styling(self):
        """Non-header rows and vertical first-column labels retain readable contrast."""
        plt.switch_backend("Agg")
        df = pd.DataFrame({"k": ["Alpha", "Beta"], "v": ["0.1", "1.2"]})

        fig_no_header = plot_table(df, header=False, show=False)
        try:
            assert fig_no_header is not None
            table = fig_no_header.axes[0].tables[0]
            for cell in table.get_celld().values():
                facecolor = mcolors.to_hex(cell.get_facecolor())
                textcolor = mcolors.to_hex(cell.get_text().get_color())
                assert textcolor == "#000000"
                assert textcolor != facecolor
        finally:
            if fig_no_header is not None:
                plt.close(fig_no_header)

        fig_vertical = plot_table(df, header=True, orient="vertical", show=False)
        try:
            assert fig_vertical is not None
            table = fig_vertical.axes[0].tables[0]
            cells = table.get_celld()
            assert mcolors.to_hex(cells[(0, 0)].get_facecolor()) == "#000000"
            assert mcolors.to_hex(cells[(0, 0)].get_text().get_color()) == "#ffffff"
            assert mcolors.to_hex(cells[(1, 0)].get_text().get_color()) == "#000000"
            assert cells[(1, 0)].get_text().get_weight() == "bold"
        finally:
            if fig_vertical is not None:
                plt.close(fig_vertical)
