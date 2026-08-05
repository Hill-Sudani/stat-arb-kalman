import numpy as np
import pandas as pd

from stat_arb_kalman.metrics import annualized_sharpe, drawdown_statistics
from stat_arb_kalman.robustness import (
    add_deflated_sharpe,
    deflated_sharpe_probability,
    permutation_test,
)


def test_drawdown_depth_and_duration() -> None:
    returns = pd.Series([0.10, -0.10, -0.10, 0.25, 0.01])
    max_drawdown, duration = drawdown_statistics(returns)
    assert np.isclose(max_drawdown, -0.19)
    assert duration == 2


def test_deflated_sharpe_is_a_probability() -> None:
    rng = np.random.default_rng(7)
    returns = pd.Series(rng.normal(0.0005, 0.01, 1_000))
    probability, benchmark = deflated_sharpe_probability(
        returns,
        n_trials=15,
        trial_daily_sharpe_standard_deviation=0.03,
    )
    assert 0.0 <= probability <= 1.0
    assert benchmark > 0.0


def test_zero_trade_attempt_still_counts_in_dsr_trial_count() -> None:
    active_returns = pd.Series([0.01, -0.004, 0.006, -0.002, 0.005])
    daily = pd.DataFrame(
        {
            "pair": ["A-B"] * 5 + ["C-D"] * 5,
            "model": ["static"] * 5 + ["kalman"] * 5,
            "net_return": list(active_returns) + [0.0] * 5,
        }
    )
    summary = pd.DataFrame(
        [
            {
                "pair": "A-B",
                "model": "static",
                "basis": "net",
                "sharpe": annualized_sharpe(active_returns),
                "annualized_volatility": active_returns.std(ddof=1) * np.sqrt(252),
                "total_return": (1.0 + active_returns).prod() - 1.0,
                "observations": 5,
            },
            {
                "pair": "C-D",
                "model": "kalman",
                "basis": "net",
                "sharpe": np.nan,
                "annualized_volatility": 0.0,
                "total_return": 0.0,
                "observations": 5,
            },
        ]
    )

    result = add_deflated_sharpe(summary, daily)
    assert set(result["number_of_trials"]) == {2}
    assert np.isnan(
        result.loc[result["pair"].eq("C-D"), "deflated_sharpe_probability"].iloc[0]
    )


def test_permutation_breaks_a_perfect_signal_alignment() -> None:
    rng = np.random.default_rng(11)
    n = 300
    y_return = rng.normal(0.0, 0.01, n)
    weights = np.sign(y_return)
    frame = pd.DataFrame(
        {
            "fold": ["fold"] * n,
            "y_return": y_return,
            "x_return": np.zeros(n),
            "weight_y": weights,
            "weight_x": np.zeros(n),
            "trading_cost": np.zeros(n),
        }
    )
    frame["net_return"] = frame["weight_y"] * frame["y_return"]
    result, null = permutation_test(frame, n_permutations=1_000, seed=3)
    assert len(null) == 1_000
    assert result["actual_sharpe"] == annualized_sharpe(frame["net_return"])
    assert result["percentile"] > 99.0
    assert result["one_sided_p_value"] < 0.01
