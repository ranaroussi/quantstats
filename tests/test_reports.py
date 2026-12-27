"""
Tests for quantstats.reports module
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from quantstats import reports, utils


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

    def test_metrics_prepare_returns_converts_price_series(self):
        """Passing prices with prepare_returns=True preserves prepared returns."""
        dates = pd.date_range("2023-01-01", periods=20, freq="B")
        prices = pd.Series(np.linspace(100.0, 120.0, 20), index=dates, name="Price")
        prices_orig = prices.copy()

        result = reports.metrics(
            prices, prepare_returns=True, display=False, mode="full"
        )
        expected = reports.metrics(
            utils._prepare_returns(prices),
            prepare_returns=False,
            match_dates=False,
            display=False,
            mode="full",
        )

        pd.testing.assert_frame_equal(result, expected)
        assert float(result.loc["Cumulative Return", "Strategy"]) == pytest.approx(
            0.20, abs=1e-2
        )
        pd.testing.assert_series_equal(prices, prices_orig)

    def test_metrics_prepare_returns_converts_price_dataframe(self):
        """Multi-column price DataFrames are prepared without mutating caller input."""
        dates = pd.date_range("2023-01-01", periods=20, freq="B")
        prices_df = pd.DataFrame(
            {
                "Up": np.linspace(100.0, 120.0, 20),
                "Down": np.linspace(100.0, 90.0, 20),
            },
            index=dates,
        )
        prices_orig = prices_df.copy()

        result = reports.metrics(prices_df, prepare_returns=True, display=False)
        expected = reports.metrics(
            utils._prepare_returns(prices_df),
            prepare_returns=False,
            match_dates=False,
            display=False,
        )

        pd.testing.assert_frame_equal(result, expected)
        assert float(result.loc["Cumulative Return", "Up"]) == pytest.approx(
            0.20, abs=1e-2
        )
        assert float(result.loc["Cumulative Return", "Down"]) == pytest.approx(
            -0.10, abs=1e-2
        )
        pd.testing.assert_frame_equal(prices_df, prices_orig)

    def test_metrics_prepare_returns_with_benchmark(self):
        """Prepared strategy returns are preserved when benchmark alignment runs."""
        dates = pd.date_range("2023-01-01", periods=20, freq="B")
        prices = pd.Series(np.linspace(100.0, 120.0, 20), index=dates, name="Strategy")
        bench = pd.Series(np.linspace(100.0, 110.0, 20), index=dates, name="Benchmark")

        result = reports.metrics(
            prices, benchmark=bench, prepare_returns=True, display=False
        )

        assert float(result.loc["Cumulative Return", "Strategy"]) == pytest.approx(
            0.20, abs=1e-2
        )
        assert float(result.loc["Cumulative Return", "Benchmark"]) == pytest.approx(
            0.10, abs=1e-2
        )

    def test_metrics_prepare_returns_sanitizes_inf(self):
        """Infinite values in returns are cleaned when prepare_returns=True."""
        dates = pd.date_range("2023-01-01", periods=5, freq="B")
        raw = pd.Series([0.01, np.inf, -0.01, 0.02, 0.01], index=dates, name="Strategy")

        result = reports.metrics(raw, prepare_returns=True, display=False)
        expected = reports.metrics(
            utils._prepare_returns(raw),
            prepare_returns=False,
            match_dates=False,
            display=False,
        )

        pd.testing.assert_frame_equal(result, expected)
        assert np.isfinite(float(result.loc["Cumulative Return", "Strategy"]))

    def test_metrics_prepare_returns_false_uses_raw_returns(self):
        """prepare_returns=False treats values > 1 as raw returns, not prices."""
        dates = pd.date_range("2023-01-01", periods=3, freq="B")
        raw = pd.Series([0.5, 1.5, 0.2], index=dates, name="Strategy")

        result = reports.metrics(raw, prepare_returns=False, display=False)

        # (1 + 0.5) * (1 + 1.5) * (1 + 0.2) - 1 = 3.5
        assert float(result.loc["Cumulative Return", "Strategy"]) == pytest.approx(
            3.5, abs=1e-2
        )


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
