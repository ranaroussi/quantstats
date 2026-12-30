import math

import numpy as np
import pandas as pd
import pytest

from quantstats import utils


@pytest.mark.parametrize(("dtype", "move"), [("float32", 1e-8), ("float64", 1e-17)])
def test_log_returns_preserve_small_gains_and_losses(dtype, move):
    returns = pd.Series([move, -move], dtype=dtype)

    result = utils.to_log_returns(returns)

    np.testing.assert_allclose(result, returns.map(math.log1p), atol=0)
