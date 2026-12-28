"""
Tests for quantstats.reports module
"""

import os
import tempfile
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from quantstats import plots, reports, stats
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

    def test_html_forwards_rf_to_rolling_sharpe_and_sortino(
        self, sample_returns, tmp_path
    ):
        """Test that reports.html forwards rf to rolling_sharpe and rolling_sortino plots."""
        output_path = tmp_path / "report_rf.html"
        rf = 0.05

        with (
            patch.object(
                plots, "rolling_sharpe", wraps=plots.rolling_sharpe
            ) as mock_sharpe,
            patch.object(
                plots, "rolling_sortino", wraps=plots.rolling_sortino
            ) as mock_sortino,
        ):
            reports.html(sample_returns, output=str(output_path), rf=rf)

        mock_sharpe.assert_called_once()
        mock_sortino.assert_called_once()
        assert mock_sharpe.call_args.kwargs["rf"] == rf
        assert mock_sortino.call_args.kwargs["rf"] == rf

    def test_html_rolling_sharpe_and_sortino_plots_reflect_rf(
        self, sample_returns, tmp_path
    ):
        """Test that plotted rolling Sharpe and Sortino series use the passed rf."""
        output_path = tmp_path / "report_rf_values.html"
        rf = 0.05
        captured = {}
        orig_plot_rolling_stats = plot_core.plot_rolling_stats

        def capture_rolling_stats(returns, *args, **kwargs):
            title = kwargs.get("title", "")
            if title.startswith("Rolling Sharpe"):
                captured["sharpe"] = returns.copy()
            elif title.startswith("Rolling Sortino"):
                captured["sortino"] = returns.copy()
            return orig_plot_rolling_stats(returns, *args, **kwargs)

        with patch.object(
            plot_core, "plot_rolling_stats", side_effect=capture_rolling_stats
        ):
            reports.html(sample_returns, output=str(output_path), rf=rf)

        expected_sharpe = stats.rolling_sharpe(
            sample_returns, rf=rf, rolling_period=126, periods_per_year=252
        )
        expected_sortino = stats.rolling_sortino(
            sample_returns, rf=rf, rolling_period=126, periods_per_year=252
        )
        zero_rf_sharpe = stats.rolling_sharpe(
            sample_returns, rf=0.0, rolling_period=126, periods_per_year=252
        )
        zero_rf_sortino = stats.rolling_sortino(
            sample_returns, rf=0.0, rolling_period=126, periods_per_year=252
        )

        pd.testing.assert_series_equal(
            captured["sharpe"], expected_sharpe, check_names=False
        )
        pd.testing.assert_series_equal(
            captured["sortino"], expected_sortino, check_names=False
        )
        assert not np.allclose(
            captured["sharpe"].dropna().to_numpy(),
            zero_rf_sharpe.dropna().to_numpy(),
        )
        assert not np.allclose(
            captured["sortino"].dropna().to_numpy(),
            zero_rf_sortino.dropna().to_numpy(),
        )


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
