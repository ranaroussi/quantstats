"""
Tests for quantstats.reports module
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from quantstats import plots, reports, stats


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


class TestHTMLReport:
    """Test HTML report generation."""

    def test_html_generates_file(self, sample_returns, sample_benchmark):
        """Test that HTML report generates a file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            reports.html(sample_returns, sample_benchmark, output=output_path)
            assert os.path.exists(output_path)
            # Check file has content
            with open(output_path) as f:
                content = f.read()
                assert len(content) > 1000  # Should have substantial content
                assert "<!DOCTYPE html>" in content
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def test_html_contains_title(self, sample_returns):
        """Test that HTML report contains proper title."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            reports.html(sample_returns, output=output_path, title="My Strategy")
            with open(output_path) as f:
                content = f.read()
                assert "My Strategy" in content
                assert "(Compounded)" in content
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def test_html_simple_returns_title(self, sample_returns):
        """Test title does NOT show (Compounded) when compounded=False."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            reports.html(sample_returns, output=output_path, compounded=False)
            with open(output_path) as f:
                content = f.read()
                assert "(Compounded)" not in content
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def test_html_contains_benchmark_param(self, sample_returns, sample_benchmark):
        """Test that HTML report shows benchmark in parameters."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            reports.html(sample_returns, sample_benchmark, output=output_path)
            with open(output_path) as f:
                content = f.read()
                assert "Benchmark:" in content
                assert "Periods/Year: 252" in content
                assert "RF:" in content
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def test_html_matched_dates_indicator(self, sample_returns, sample_benchmark):
        """Test matched dates indicator appears when appropriate."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            reports.html(
                sample_returns, sample_benchmark, output=output_path, match_dates=True
            )
            with open(output_path) as f:
                content = f.read()
                assert "(matched dates)" in content
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def test_html_no_dark_mode(self, sample_returns):
        """Test that dark mode CSS is not present."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            reports.html(sample_returns, output=output_path)
            with open(output_path) as f:
                content = f.read()
                assert "prefers-color-scheme:dark" not in content
                assert "color-scheme" not in content
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def test_html_custom_rf(self, sample_returns):
        """Test custom risk-free rate in parameters."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            reports.html(sample_returns, output=output_path, rf=0.05)
            with open(output_path) as f:
                content = f.read()
                assert "RF: 5.0%" in content
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)


class TestMetrics:
    """Test metrics function."""

    def test_metrics_basic_mode(self, sample_returns):
        """Test metrics in basic mode."""
        result = reports.metrics(sample_returns, display=False, mode="basic")
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_metrics_full_mode(self, sample_returns):
        """Test metrics in full mode."""
        result = reports.metrics(sample_returns, display=False, mode="full")
        assert isinstance(result, pd.DataFrame)
        # Full mode should have more metrics than basic
        basic_result = reports.metrics(sample_returns, display=False, mode="basic")
        assert len(result) >= len(basic_result)

    def test_metrics_with_benchmark(self, sample_returns, sample_benchmark):
        """Test metrics with benchmark comparison."""
        result = reports.metrics(
            sample_returns, benchmark=sample_benchmark, display=False
        )
        assert isinstance(result, pd.DataFrame)
        # Should have at least two columns (strategy + benchmark)
        assert result.shape[1] >= 2

    def test_metrics_with_rf(self, sample_returns):
        """Test metrics with non-zero risk-free rate."""
        result_no_rf = reports.metrics(sample_returns, rf=0, display=False)
        result_with_rf = reports.metrics(sample_returns, rf=0.02, display=False)
        # Results should be different
        assert not result_no_rf.equals(result_with_rf)


class TestMatchDates:
    """Test date matching functionality."""

    def test_match_dates_aligns_series(self):
        """Test that _match_dates aligns returns and benchmark."""
        # Create returns starting later than benchmark
        dates1 = pd.date_range("2020-01-10", periods=100, freq="D")
        dates2 = pd.date_range("2020-01-01", periods=110, freq="D")

        returns = pd.Series(np.random.randn(100) * 0.01, index=dates1)
        benchmark = pd.Series(np.random.randn(110) * 0.01, index=dates2)

        # Set first values to non-zero
        returns.iloc[0] = 0.01
        benchmark.iloc[0] = 0.01

        aligned_ret, aligned_bench = reports._match_dates(returns, benchmark)

        # Both should now start from the same date
        assert aligned_ret.index[0] == aligned_bench.index[0]


class TestParametersTable:
    """Test parameters table printing."""

    def test_print_parameters_table_with_benchmark(self, capsys):
        """Test parameters table output with benchmark."""
        reports._print_parameters_table(
            benchmark_title="SPY",
            periods_per_year=252,
            rf=0.02,
            compounded=True,
            match_dates=True,
        )
        captured = capsys.readouterr()
        assert "SPY" in captured.out
        assert "252" in captured.out
        assert "2.0%" in captured.out
        assert "Yes" in captured.out

    def test_print_parameters_table_no_benchmark(self, capsys):
        """Test parameters table output without benchmark."""
        reports._print_parameters_table(
            benchmark_title=None,
            periods_per_year=252,
            rf=0.0,
            compounded=False,
            match_dates=True,
        )
        captured = capsys.readouterr()
        assert "Benchmark" not in captured.out
        assert "252" in captured.out
        assert "No" in captured.out  # Compounded = No


class TestEdgeCases:
    """Test edge cases in reports."""

    def test_html_with_dataframe(self, sample_returns, sample_benchmark):
        """Test HTML generation with DataFrame input."""
        df = pd.DataFrame({"Strategy": sample_returns})
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            reports.html(df, sample_benchmark, output=output_path)
            assert os.path.exists(output_path)
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def test_metrics_empty_benchmark_title(self, sample_returns, sample_benchmark):
        """Test metrics when benchmark has no name."""
        benchmark_no_name = sample_benchmark.copy()
        benchmark_no_name.name = None
        result = reports.metrics(
            sample_returns, benchmark=benchmark_no_name, display=False
        )
        assert isinstance(result, pd.DataFrame)


class TestPlotsPeriodsPerYear:
    """Test that reports.plots forwards periods_per_year to rolling plots."""

    @pytest.mark.parametrize(
        ("periods_per_year", "expected_half_year", "freq", "n_periods"),
        [
            (12, 6, "MS", 24),
            (52, 26, "W", 104),
        ],
    )
    def test_plots_forwards_periods_per_year_to_rolling_charts(
        self, periods_per_year, expected_half_year, freq, n_periods
    ):
        """reports.plots should pass periods_per_year=win_year to all rolling charts."""
        dates = pd.date_range("2020-01-01", periods=n_periods, freq=freq)
        returns = pd.Series(
            np.linspace(-0.02, 0.03, n_periods), index=dates, name="Strategy"
        )
        benchmark = pd.Series(
            np.linspace(-0.01, 0.02, n_periods), index=dates, name="Benchmark"
        )

        mock_plots = MagicMock()
        with patch.object(reports, "_get_plots", return_value=mock_plots):
            reports.plots(
                returns,
                benchmark=benchmark,
                mode="full",
                periods_per_year=periods_per_year,
            )

        for method_name in (
            "rolling_volatility",
            "rolling_sharpe",
            "rolling_sortino",
        ):
            mock_fn = getattr(mock_plots, method_name)
            mock_fn.assert_called_once()
            assert mock_fn.call_args.kwargs["period"] == expected_half_year
            assert mock_fn.call_args.kwargs["periods_per_year"] == periods_per_year

    def test_plots_monthly_rolling_charts_annualize_with_12_periods(self):
        """Rolling volatility/Sharpe/Sortino in reports.plots must annualize with sqrt(12), not sqrt(252)."""
        rng = np.random.default_rng(7)
        dates = pd.date_range("2020-01-01", periods=36, freq="MS")
        returns = pd.Series(
            rng.normal(0.01, 0.03, size=len(dates)), index=dates, name="Strategy"
        )

        captured = {}

        def record_rolling_stats(series, *args, **kwargs):
            captured[kwargs["title"]] = series.copy()

        proxy_plots = MagicMock()
        proxy_plots.rolling_volatility.side_effect = plots.rolling_volatility
        proxy_plots.rolling_sharpe.side_effect = plots.rolling_sharpe
        proxy_plots.rolling_sortino.side_effect = plots.rolling_sortino

        with (
            patch.object(reports, "_get_plots", return_value=proxy_plots),
            patch(
                "quantstats._plotting.wrappers._core.plot_rolling_stats",
                side_effect=record_rolling_stats,
            ),
        ):
            reports.plots(
                returns,
                mode="full",
                periods_per_year=12,
                prepare_returns=False,
            )

        expected_vol = stats.rolling_volatility(
            returns, rolling_period=6, periods_per_year=12
        )
        expected_sharpe = stats.rolling_sharpe(
            returns, rf=0.0, rolling_period=6, periods_per_year=12
        )
        expected_sortino = stats.rolling_sortino(
            returns, rf=0.0, rolling_period=6, periods_per_year=12
        )

        pd.testing.assert_series_equal(
            captured["Rolling Volatility (6-Months)"], expected_vol
        )
        pd.testing.assert_series_equal(
            captured["Rolling Sharpe (6-Months)"], expected_sharpe
        )
        pd.testing.assert_series_equal(
            captured["Rolling Sortino (6-Months)"], expected_sortino
        )

        # Ensure values are NOT annualized by the default 252 trading days.
        wrong_vol = stats.rolling_volatility(
            returns, rolling_period=6, periods_per_year=252
        )
        assert not np.allclose(
            captured["Rolling Volatility (6-Months)"].dropna(),
            wrong_vol.dropna(),
        )
