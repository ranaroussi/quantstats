import pandas as pd
import pytest

from quantstats import stats


@pytest.mark.parametrize("target", [1e-16, -1e-16])
def test_omega_preserves_small_required_returns(target):
    # With two periods, the threshold rounds to half this tiny target.
    returns = pd.Series([0.0, target])

    result = stats.omega(returns, required_return=target, periods=2)

    assert result == pytest.approx(1.0, rel=1e-14)


def test_omega_preserves_exact_threshold_ties():
    returns = pd.DataFrame({"tie": [-0.25, 0.0], "loss": [-0.5, 0.0]})
    target = (1 - 0.25) ** 2 - 1

    result = stats.omega(returns, required_return=target, periods=2)

    assert pd.isna(result["tie"])
    assert result["loss"] == pytest.approx(1.0)
