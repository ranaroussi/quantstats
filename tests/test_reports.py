"""
Tests for quantstats.reports module
"""

import os
import tempfile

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

    @staticmethod
    def _correlated_pair():
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2020-01-01", periods=300)
        benchmark = pd.Series(
            rng.normal(0.0004, 0.01, 300), index=dates, name="Benchmark"
        )
        strategy = pd.Series(
            0.85 * benchmark.values + rng.normal(0.0002, 0.005, 300),
            index=dates,
            name="Strategy",
        )
        return strategy, benchmark

    def test_metrics_corr_treynor_display_false_decimal(self):
        """Correlation and Treynor Ratio return unscaled floats when display=False, as_pct=False."""
        strategy, benchmark = self._correlated_pair()
        expected_corr = round(benchmark.corr(strategy), 2)
        expected_treynor = round(stats.treynor_ratio(strategy, benchmark, 252, 0.0), 2)

        result = reports.metrics(
            strategy,
            benchmark=benchmark,
            display=False,
            mode="full",
            prepare_returns=False,
        )

        corr_val = result.loc["Correlation", "Strategy"]
        treynor_val = result.loc["Treynor Ratio", "Strategy"]
        assert isinstance(corr_val, (int, float))
        assert isinstance(treynor_val, (int, float))
        assert corr_val == pytest.approx(expected_corr)
        assert treynor_val == pytest.approx(expected_treynor)
        assert result.loc["Correlation", "Benchmark"] == "-"
        assert result.loc["Treynor Ratio", "Benchmark"] == "-"

    def test_metrics_corr_treynor_display_false_as_pct(self):
        """Correlation and Treynor Ratio return percent-scaled floats when display=False, as_pct=True."""
        strategy, benchmark = self._correlated_pair()
        expected_corr = round(benchmark.corr(strategy) * 100, 2)
        expected_treynor = round(
            stats.treynor_ratio(strategy, benchmark, 252, 0.0) * 100, 2
        )

        result = reports.metrics(
            strategy,
            benchmark=benchmark,
            display=False,
            mode="full",
            as_pct=True,
            prepare_returns=False,
        )

        corr_val = result.loc["Correlation", "Strategy"]
        treynor_val = result.loc["Treynor Ratio", "Strategy"]
        assert isinstance(corr_val, (int, float))
        assert isinstance(treynor_val, (int, float))
        assert corr_val == pytest.approx(expected_corr)
        assert treynor_val == pytest.approx(expected_treynor)
        assert result.loc["Correlation", "Benchmark"] == "-"
        assert result.loc["Treynor Ratio", "Benchmark"] == "-"

    def test_metrics_corr_treynor_display_true(self, capsys):
        """Correlation and Treynor Ratio display percent-formatted strings when display=True."""
        strategy, benchmark = self._correlated_pair()
        expected_corr = f"{round(benchmark.corr(strategy) * 100, 2)}%"
        expected_treynor = (
            f"{round(stats.treynor_ratio(strategy, benchmark, 252, 0.0) * 100, 2)}%"
        )

        ret = reports.metrics(
            strategy,
            benchmark=benchmark,
            display=True,
            mode="full",
            prepare_returns=False,
        )
        assert ret is None

        lines = capsys.readouterr().out.splitlines()
        corr_lines = [line for line in lines if line.startswith("Correlation")]
        treynor_lines = [line for line in lines if line.startswith("Treynor Ratio")]
        assert len(corr_lines) == 1
        assert expected_corr in corr_lines[0]
        assert len(treynor_lines) == 1
        assert expected_treynor in treynor_lines[0]

    def test_metrics_corr_treynor_internal_mode(self):
        """Correlation and Treynor Ratio format percent strings in internal mode."""
        strategy, benchmark = self._correlated_pair()
        expected_corr = f"{round(benchmark.corr(strategy) * 100, 2)}%"
        expected_treynor = (
            f"{round(stats.treynor_ratio(strategy, benchmark, 252, 0.0) * 100, 2)}%"
        )

        result = reports.metrics(
            strategy,
            benchmark=benchmark,
            display=False,
            mode="full",
            internal="True",
            prepare_returns=False,
        )

        assert result.loc["Correlation", "Strategy"] == expected_corr
        assert result.loc["Treynor Ratio", "Strategy"] == expected_treynor
        assert result.loc["Correlation", "Benchmark"] == "-"
        assert result.loc["Treynor Ratio", "Benchmark"] == "-"

    def test_metrics_corr_treynor_dataframe_modes(self):
        """Multi-column DataFrames follow the same numeric/string scaling for Correlation and Treynor Ratio."""
        strategy, benchmark = self._correlated_pair()
        other = pd.Series(
            -0.5 * benchmark.values + 0.0005, index=benchmark.index, name="Other"
        )
        frame = pd.DataFrame({"S1": strategy, "S2": other})

        decimal_res = reports.metrics(
            frame,
            benchmark=benchmark,
            display=False,
            mode="full",
            prepare_returns=False,
        )
        pct_res = reports.metrics(
            frame,
            benchmark=benchmark,
            display=False,
            mode="full",
            as_pct=True,
            prepare_returns=False,
        )
        internal_res = reports.metrics(
            frame,
            benchmark=benchmark,
            display=False,
            mode="full",
            internal="True",
            prepare_returns=False,
        )

        for col in ("S1", "S2"):
            raw_corr = benchmark.corr(frame[col])
            raw_treynor = stats.treynor_ratio(frame[col], benchmark, 252, 0.0)

            assert isinstance(decimal_res.loc["Correlation", col], (int, float))
            assert isinstance(decimal_res.loc["Treynor Ratio", col], (int, float))
            assert decimal_res.loc["Correlation", col] == pytest.approx(
                round(raw_corr, 2)
            )
            assert decimal_res.loc["Treynor Ratio", col] == pytest.approx(
                round(raw_treynor, 2)
            )

            assert isinstance(pct_res.loc["Correlation", col], (int, float))
            assert isinstance(pct_res.loc["Treynor Ratio", col], (int, float))
            assert pct_res.loc["Correlation", col] == pytest.approx(
                round(raw_corr * 100, 2)
            )
            assert pct_res.loc["Treynor Ratio", col] == pytest.approx(
                round(raw_treynor * 100, 2)
            )

            assert (
                internal_res.loc["Correlation", col] == f"{round(raw_corr * 100, 2)}%"
            )
            assert (
                internal_res.loc["Treynor Ratio", col]
                == f"{round(raw_treynor * 100, 2)}%"
            )

        for res in (decimal_res, pct_res, internal_res):
            assert res.loc["Correlation", "Benchmark"] == "-"
            assert res.loc["Treynor Ratio", "Benchmark"] == "-"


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
