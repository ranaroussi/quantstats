"""Regression tests for the Monte Carlo terminal return histogram."""

import numpy as np
import pandas as pd
import pytest

from quantstats import plots
from quantstats._montecarlo import MonteCarloResult


@pytest.mark.parametrize(
    ("returns", "expected"),
    [([0.10, -0.05, 0.20], 25.4), ([-0.30, 0.04, 0.02], -25.744)],
)
def test_shuffled_returns_have_one_visible_terminal_bin(returns, expected):
    series = pd.Series(returns, index=pd.date_range("2024-01-01", periods=3))
    fig = plots.montecarlo_distribution(series, sims=20, seed=42, show=False)

    bars = fig.axes[0].patches
    assert len(bars) == 50
    assert all(bar.get_width() > 0 for bar in bars)
    (occupied,) = [bar for bar in bars if bar.get_height()]
    assert occupied.get_height() == 20
    assert occupied.get_x() <= expected <= occupied.get_x() + occupied.get_width()


def _plot_precomputed(data, **kwargs):
    before = data.copy()
    original = data.iloc[:, 0] if not data.empty else pd.Series(0.1, index=data.index)
    result = MonteCarloResult(data=data, original=original)
    fig = plots.montecarlo_distribution(result, show=False, **kwargs)
    pd.testing.assert_frame_equal(result.data, before, check_exact=True)
    bars = fig.axes[0].patches
    assert all(bar.get_width() > 0 for bar in bars)
    return bars


@pytest.mark.parametrize("dtype", [float, "Float64", object])
def test_distinct_terminal_returns_keep_their_distribution(dtype):
    data = pd.DataFrame([[0.01, 0.02, 0.05]], dtype=dtype)
    bars = _plot_precomputed(data, bins=2)
    assert [bar.get_height() for bar in bars] == [2, 1]
    assert [bar.get_x() for bar in bars] == pytest.approx([1, 3])


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
@pytest.mark.parametrize("values", [[1, 1], [1, pd.NA, 1]])
def test_nullable_terminal_returns(dtype, values):
    data = pd.DataFrame([values], dtype=dtype)
    bars = _plot_precomputed(data)
    assert [bar.get_height() for bar in bars if bar.get_height()] == [2]


def test_no_simulation_paths_gives_empty_histogram():
    bars = _plot_precomputed(pd.DataFrame(index=[0, 1]))
    assert len(bars) == 50
    assert all(bar.get_height() == 0 for bar in bars)


@pytest.mark.parametrize("value", [1.0, -1.0, 1e6, -1e6, 1e12, -1e12])
@pytest.mark.parametrize(("rows", "steps"), [(1, 5), (3, 20)])
def test_terminal_range_too_narrow_for_requested_bins(value, rows, steps):
    neighbor = value + steps * np.spacing(value)
    bars = _plot_precomputed(pd.DataFrame([[value, neighbor]] * rows))
    assert len(bars) == 50
    assert [bar.get_height() for bar in bars if bar.get_height()] == [2]


@pytest.mark.parametrize("dtype", [float, "Float64"])
@pytest.mark.parametrize("missing", [0, 1])
def test_near_constant_terminal_returns_ignore_nan(missing, dtype):
    values = [0.254, np.nextafter(0.254, 0.0)]
    values.insert(missing, np.nan)
    bars = _plot_precomputed(pd.DataFrame([values], dtype=dtype))
    assert len(bars) == 50
    assert [bar.get_height() for bar in bars if bar.get_height()] == [2]


def test_close_float32_returns_remain_distinct_with_wider_precision():
    value = np.float32(0.254)
    data = pd.DataFrame([[value, value + 2 * np.spacing(value)]], dtype="float32")
    bars = _plot_precomputed(data)
    assert len(bars) == 50
    assert [bar.get_height() for bar in bars if bar.get_height()] == [1, 1]


def test_close_returns_keep_their_distribution_when_bins_fit():
    data = pd.DataFrame([[1.0, 1.0 + 20 * np.spacing(1.0)]])
    bars = _plot_precomputed(data, bins=2)
    assert [bar.get_height() for bar in bars] == [1, 1]
