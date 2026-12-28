"""
Tests for quantstats.reports module
"""

import os
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantstats import reports, stats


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

    def test_metrics_dd_days_preserved_with_monotonic_benchmark(self):
        """Monotonic benchmark (no drawdowns) must not wipe strategy DD days."""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        strategy = pd.Series(
            [0.01] * 5 + [-0.05, -0.04, 0.01, 0.01, 0.01] + [0.01] * 20,
            index=dates,
            name="Strategy",
        )
        benchmark = pd.Series([0.01] * 30, index=dates, name="Benchmark")

        result = reports.metrics(strategy, benchmark=benchmark, display=False)
        assert result.loc["Longest DD Days", "Benchmark"] == "-"
        assert result.loc["Avg. Drawdown Days", "Benchmark"] == "-"
        assert result.loc["Longest DD Days", "Strategy"] == 11
        assert result.loc["Avg. Drawdown Days", "Strategy"] == 11
        assert isinstance(result.loc["Longest DD Days", "Strategy"], int)
        assert isinstance(result.loc["Avg. Drawdown Days", "Strategy"], int)

        internal = reports.metrics(
            strategy, benchmark=benchmark, display=False, internal=True
        )
        assert internal.loc["Longest DD Days", "Benchmark"] == "-"
        assert internal.loc["Avg. Drawdown Days", "Benchmark"] == "-"
        assert internal.loc["Longest DD Days", "Strategy"] == "11"
        assert internal.loc["Avg. Drawdown Days", "Strategy"] == "11"

    def test_metrics_dd_days_preserved_with_monotonic_strategy(self):
        """Monotonic strategy (no drawdowns) must not wipe benchmark DD days."""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        strategy = pd.Series([0.01] * 30, index=dates, name="Strategy")
        benchmark = pd.Series(
            [0.01] * 5 + [-0.05, -0.04, 0.01, 0.01, 0.01] + [0.01] * 20,
            index=dates,
            name="Benchmark",
        )

        result = reports.metrics(strategy, benchmark=benchmark, display=False)
        assert result.loc["Longest DD Days", "Benchmark"] == 11
        assert result.loc["Avg. Drawdown Days", "Benchmark"] == 11
        assert result.loc["Longest DD Days", "Strategy"] == "-"
        assert result.loc["Avg. Drawdown Days", "Strategy"] == "-"

    def test_metrics_dd_days_multi_strategy_partial_monotonic(self):
        """Multi-strategy metrics preserve DD days per column independently."""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        strat_dd = pd.Series(
            [0.01] * 5 + [-0.05, -0.04, 0.01, 0.01, 0.01] + [0.01] * 20,
            index=dates,
        )
        mono = pd.Series([0.01] * 30, index=dates)
        df = pd.DataFrame({"StratDD": strat_dd, "StratMono": mono})

        result = reports.metrics(df, benchmark=mono, display=False)
        assert result.loc["Longest DD Days", "Benchmark"] == "-"
        assert result.loc["Avg. Drawdown Days", "Benchmark"] == "-"
        assert result.loc["Longest DD Days", "StratDD"] == 11
        assert result.loc["Avg. Drawdown Days", "StratDD"] == 11
        assert result.loc["Longest DD Days", "StratMono"] == "-"
        assert result.loc["Avg. Drawdown Days", "StratMono"] == "-"

    def test_metrics_dd_days_all_monotonic_returns_dash(self):
        """When no column has drawdowns, DD day metrics fall back to '-'."""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        mono = pd.Series([0.01] * 30, index=dates, name="Mono")

        result = reports.metrics(mono, benchmark=mono, display=False)
        assert result.loc["Longest DD Days", "Benchmark"] == "-"
        assert result.loc["Avg. Drawdown Days", "Benchmark"] == "-"
        assert result.loc["Longest DD Days", "Strategy"] == "-"
        assert result.loc["Avg. Drawdown Days", "Strategy"] == "-"

    def test_calc_dd_checks_multiindex_before_benchmark_lookup(self):
        """_calc_dd must use isinstance(..., MultiIndex) before indexing benchmark."""
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        strat = pd.Series(
            [0.01] * 5 + [-0.05, -0.04, 0.01, 0.01, 0.01] + [0.01] * 20,
            index=dates,
        )
        df = pd.DataFrame({"returns": strat, "benchmark": strat})

        # MultiIndex dd_info includes benchmark statistics as expected
        multi_result = reports._calc_dd(df, display=False)
        assert "benchmark" in multi_result.columns
        assert "returns" in multi_result.columns

        # Flat (non-MultiIndex) dd_info must skip benchmark indexing cleanly
        flat_dd_info = stats.drawdown_details(stats.to_drawdown_series(strat))
        assert not isinstance(flat_dd_info.columns, pd.MultiIndex)
        with patch.object(stats, "drawdown_details", return_value=flat_dd_info):
            flat_result = reports._calc_dd(df, display=False)
        assert "returns" in flat_result.columns
        assert "benchmark" not in flat_result.columns
