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

from quantstats import plots, stats
from quantstats._compat import safe_resample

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


class TestPlotDistribution:
    """Regression tests for plots.distribution period resampling and quantiles."""

    @staticmethod
    def _business_day_returns(tz=None):
        """Business-day returns spanning 2021-2024 (2022-12-31 Sat, 2023-12-31 Sun)."""
        dates = pd.bdate_range("2021-01-01", "2024-12-31", tz=tz)
        values = np.where(
            dates.year == 2021,
            0.001,
            np.where(
                dates.year == 2022,
                -0.002,
                np.where(dates.year == 2023, 0.003, -0.0005),
            ),
        )
        return pd.Series(values, index=dates, name="Strategy")

    @staticmethod
    def _assert_box_quantiles(fig, expected_series):
        ax = fig.axes[0]
        labels = [tick.get_text() for tick in ax.get_xticklabels()]
        assert labels == list(expected_series.keys())
        assert ax.get_xlabel() == ""
        assert len(ax.patches) == len(expected_series)

        for idx, values in enumerate(expected_series.values()):
            q1_exp, med_exp, q3_exp = np.percentile(values.dropna(), [25, 50, 75])
            box_ys = ax.patches[idx].get_path().vertices[:, 1]
            median_y = ax.lines[6 * idx + 4].get_ydata()[0]
            assert box_ys.min() == pytest.approx(q1_exp, abs=1e-9)
            assert median_y == pytest.approx(med_exp, abs=1e-9)
            assert box_ys.max() == pytest.approx(q3_exp, abs=1e-9)

    def test_distribution_preserves_weekend_period_ends_without_ffill(self):
        """Resampled periods ending on weekends must not drop or be weighted by ffill."""
        returns = self._business_day_returns()
        expected = {
            "Daily": returns,
            "Weekly": safe_resample(returns, "W-MON", stats.comp),
            "Monthly": safe_resample(returns, "ME", stats.comp),
            "Quarterly": safe_resample(returns, "QE", stats.comp),
            "Yearly": safe_resample(returns, "YE", stats.comp),
        }

        fig = plots.distribution(returns, compounded=True, show=False)
        try:
            self._assert_box_quantiles(fig, expected)
            # Yearly spans four distinct years (including weekend ends 2022-12-31 & 2023-12-31)
            yearly_ys = fig.axes[0].patches[4].get_path().vertices[:, 1]
            assert yearly_ys.min() < yearly_ys.max()
        finally:
            plt.close(fig)

    def test_distribution_uncompounded_matches_resampled_quantiles(self):
        """Uncompounded mode must plot unweighted period-sum quantiles."""
        returns = self._business_day_returns()
        expected = {
            "Daily": returns,
            "Weekly": safe_resample(returns, "W-MON", "sum"),
            "Monthly": safe_resample(returns, "ME", "sum"),
            "Quarterly": safe_resample(returns, "QE", "sum"),
            "Yearly": safe_resample(returns, "YE", "sum"),
        }

        fig = plots.distribution(returns, compounded=False, show=False)
        try:
            self._assert_box_quantiles(fig, expected)
        finally:
            plt.close(fig)

    def test_distribution_timezone_aware_index(self):
        """Timezone-aware returns should plot without tz-naive/tz-aware alignment errors."""
        returns = self._business_day_returns(tz="US/Eastern")
        expected = {
            "Daily": returns,
            "Weekly": safe_resample(returns, "W-MON", stats.comp),
            "Monthly": safe_resample(returns, "ME", stats.comp),
            "Quarterly": safe_resample(returns, "QE", stats.comp),
            "Yearly": safe_resample(returns, "YE", stats.comp),
        }

        fig = plots.distribution(returns, compounded=True, show=False)
        try:
            self._assert_box_quantiles(fig, expected)
        finally:
            plt.close(fig)
