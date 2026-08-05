import numpy as np
import pandas as pd

from stat_arb_kalman.backtest import _assemble_fold_returns, positions_from_zscore
from stat_arb_kalman.config import ResearchConfig


def test_threshold_positions_are_stateful() -> None:
    z = pd.Series([0.0, -2.1, -1.0, -0.4, 2.2, 1.0, 0.3])
    actual = positions_from_zscore(z, entry_z=2.0, exit_z=0.5)
    expected = pd.Series([0.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0])
    pd.testing.assert_series_equal(actual, expected.rename("desired_position"))


def test_close_signal_is_lagged_before_receiving_returns() -> None:
    index = pd.bdate_range("2024-01-02", periods=4)
    pair_data = pd.DataFrame(
        {"Y": [100.0, 101.0, 102.0, 103.0], "X": [100.0, 100.0, 100.0, 100.0]},
        index=index,
    )
    z = pd.Series([-2.5, -1.0, 0.0, 0.0], index=index)
    beta = pd.Series(1.0, index=index)
    alpha = pd.Series(0.0, index=index)
    config = ResearchConfig(commission_bps=0.0, slippage_bps=0.0)

    result = _assemble_fold_returns(
        pair_data,
        pair_data,
        z,
        beta,
        alpha,
        "Y",
        "X",
        "static",
        "test",
        config,
    )
    assert result.iloc[0]["desired_position"] == 1.0
    assert result.iloc[0]["weight_y"] == 0.0
    assert result.iloc[0]["gross_return"] == 0.0
    assert np.isclose(result.iloc[1]["weight_y"], 0.5)
    assert result.iloc[1]["gross_return"] > 0.0


def test_cost_is_turnover_times_declared_one_way_rate() -> None:
    index = pd.bdate_range("2024-01-02", periods=3)
    data = pd.DataFrame({"Y": [100.0] * 3, "X": [100.0] * 3}, index=index)
    result = _assemble_fold_returns(
        data,
        data,
        pd.Series([-3.0, -3.0, -3.0], index=index),
        pd.Series(1.0, index=index),
        pd.Series(0.0, index=index),
        "Y",
        "X",
        "static",
        "test",
        ResearchConfig(commission_bps=1.0, slippage_bps=2.0),
    )
    assert np.isclose(result["trading_cost"].sum(), result["turnover"].sum() * 0.0003)
    assert result["trading_cost"].sum() > 0

