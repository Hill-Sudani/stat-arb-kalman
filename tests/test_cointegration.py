import numpy as np

from stat_arb_kalman.cointegration import ols_hedge_ratio


def test_ols_recovers_known_intercept_and_hedge_ratio() -> None:
    x = np.linspace(2.0, 5.0, 200)
    y = -0.7 + 1.35 * x
    alpha, beta = ols_hedge_ratio(y, x)
    assert np.isclose(alpha, -0.7, atol=1e-12)
    assert np.isclose(beta, 1.35, atol=1e-12)

