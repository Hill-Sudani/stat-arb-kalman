"""Causal walk-forward backtests shared by all three relationship models."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .cointegration import ols_hedge_ratio
from .config import ResearchConfig
from .data import make_calendar_folds, pair_prices, slice_fold
from .kalman import choose_state_variance, warm_kalman_filter
from .neural import fit_neural_spread, relationship_features

MODELS = ("static", "kalman", "nn")


def positions_from_zscore(
    z_scores: pd.Series,
    entry_z: float,
    exit_z: float,
) -> pd.Series:
    """Stateful threshold rule evaluated at each close."""

    state = 0.0
    positions: list[float] = []
    for z_score in z_scores:
        if not np.isfinite(z_score):
            state = 0.0
        elif state == 0.0:
            if z_score <= -entry_z:
                state = 1.0  # Buy y and sell beta units of x.
            elif z_score >= entry_z:
                state = -1.0
        elif abs(z_score) <= exit_z:
            state = 0.0
        positions.append(state)
    return pd.Series(positions, index=z_scores.index, name="desired_position")


def _assemble_fold_returns(
    pair_data: pd.DataFrame,
    test: pd.DataFrame,
    z_score: pd.Series,
    hedge_ratio: pd.Series,
    alpha: pd.Series,
    y: str,
    x: str,
    model_name: str,
    fold_id: str,
    config: ResearchConfig,
    model_metadata: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Convert close-time signals to next-day normalized spread returns."""

    z_score = z_score.reindex(test.index).astype(float)
    hedge_ratio = hedge_ratio.reindex(test.index).astype(float)
    desired_position = positions_from_zscore(z_score, config.entry_z, config.exit_z)
    gross_denominator = 1.0 + hedge_ratio.abs()
    desired_weight_y = desired_position / gross_denominator
    desired_weight_x = -desired_position * hedge_ratio / gross_denominator

    # A close observed at t may only control the portfolio held over t -> t+1.
    weight_y = desired_weight_y.shift(1).fillna(0.0)
    weight_x = desired_weight_x.shift(1).fillna(0.0)
    asset_returns = pair_data[[y, x]].pct_change(fill_method=None).reindex(test.index)
    gross_return = (
        weight_y * asset_returns[y].fillna(0.0)
        + weight_x * asset_returns[x].fillna(0.0)
    )
    turnover = (
        weight_y.diff().fillna(weight_y).abs()
        + weight_x.diff().fillna(weight_x).abs()
    )
    # Each fold is an independent test. Charge liquidation at its final close.
    if len(turnover):
        turnover.iloc[-1] += abs(float(weight_y.iloc[-1])) + abs(float(weight_x.iloc[-1]))
    trading_cost = turnover * config.one_way_cost_rate

    result = pd.DataFrame(
        {
            "pair": f"{y}-{x}",
            "y_ticker": y,
            "x_ticker": x,
            "model": model_name,
            "fold": fold_id,
            "y_price": test[y],
            "x_price": test[x],
            "z_score": z_score,
            "alpha": alpha.reindex(test.index),
            "hedge_ratio": hedge_ratio,
            "desired_position": desired_position,
            "weight_y": weight_y,
            "weight_x": weight_x,
            "y_return": asset_returns[y].fillna(0.0),
            "x_return": asset_returns[x].fillna(0.0),
            "gross_return": gross_return,
            "turnover": turnover,
            "trading_cost": trading_cost,
            "net_return": gross_return - trading_cost,
        },
        index=test.index,
    )
    if model_metadata:
        for key, value in model_metadata.items():
            result[key] = value
    result.index.name = "date"
    return result


def _static_fold(
    pair_data: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: str,
    x: str,
    fold_id: str,
    config: ResearchConfig,
) -> pd.DataFrame:
    log_train_y = np.log(train[y].to_numpy(dtype=float))
    log_train_x = np.log(train[x].to_numpy(dtype=float))
    alpha, beta = ols_hedge_ratio(log_train_y, log_train_x)
    train_spread = log_train_y - alpha - beta * log_train_x
    spread_mean = float(np.mean(train_spread))
    spread_std = max(float(np.std(train_spread, ddof=2)), 1e-12)
    test_spread = np.log(test[y]) - alpha - beta * np.log(test[x])
    z_score = (test_spread - spread_mean) / spread_std
    constant_beta = pd.Series(beta, index=test.index)
    constant_alpha = pd.Series(alpha, index=test.index)
    return _assemble_fold_returns(
        pair_data,
        test,
        z_score,
        constant_beta,
        constant_alpha,
        y,
        x,
        "static",
        fold_id,
        config,
        {"train_spread_mean": spread_mean, "train_spread_std": spread_std},
    )


def _kalman_fold(
    pair_data: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: str,
    x: str,
    fold_id: str,
    config: ResearchConfig,
) -> pd.DataFrame:
    log_train_y = np.log(train[y].to_numpy(dtype=float))
    log_train_x = np.log(train[x].to_numpy(dtype=float))
    state_variance, observation_variance = choose_state_variance(
        log_train_y,
        log_train_x,
        config.kalman_q_grid,
    )
    model = warm_kalman_filter(
        log_train_y,
        log_train_x,
        state_variance,
        observation_variance,
    )

    records: list[dict[str, float]] = []
    for date, row in test.iterrows():
        observation = model.observe(float(np.log(row[y])), float(np.log(row[x])))
        records.append(
            {
                "date": date,
                "z_score": observation.z_score,
                "hedge_ratio": observation.prior_beta,
                "alpha": observation.prior_alpha,
            }
        )
    signals = pd.DataFrame.from_records(records).set_index("date")
    return _assemble_fold_returns(
        pair_data,
        test,
        signals["z_score"],
        signals["hedge_ratio"],
        signals["alpha"],
        y,
        x,
        "kalman",
        fold_id,
        config,
        {
            "kalman_state_variance": state_variance,
            "kalman_observation_variance": observation_variance,
        },
    )


def _neural_fold(
    pair_data: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: str,
    x: str,
    fold_id: str,
    config: ResearchConfig,
) -> pd.DataFrame:
    all_features = relationship_features(pair_data, y, x)
    train_features = all_features.reindex(train.index).dropna()
    test_features = all_features.reindex(test.index).dropna()
    train_target = np.log(train.loc[train_features.index, y])
    model = fit_neural_spread(train_features, train_target, config)

    train_prediction = model.predict(train_features)
    train_residual = train_target.to_numpy(dtype=float) - train_prediction
    residual_mean = float(np.mean(train_residual))
    residual_std = max(float(np.std(train_residual, ddof=2)), 1e-12)

    test_prediction = pd.Series(model.predict(test_features), index=test_features.index)
    test_residual = np.log(test.loc[test_features.index, y]) - test_prediction
    z_score = (test_residual - residual_mean) / residual_std
    beta = pd.Series(model.local_hedge_ratio(test_features), index=test_features.index)
    alpha = test_prediction - beta * np.log(test.loc[test_features.index, x])

    # In practice only the first few lag-building rows can be absent. Reindexing
    # makes any such day explicitly flat rather than silently shifting dates.
    return _assemble_fold_returns(
        pair_data,
        test,
        z_score.reindex(test.index),
        beta.reindex(test.index),
        alpha.reindex(test.index),
        y,
        x,
        "nn",
        fold_id,
        config,
        {"train_spread_mean": residual_mean, "train_spread_std": residual_std},
    )


def run_walk_forward(
    prices: pd.DataFrame,
    y: str,
    x: str,
    model_name: str,
    config: ResearchConfig,
) -> pd.DataFrame:
    """Run one model across every valid non-overlapping test year."""

    if model_name not in MODELS:
        raise ValueError(f"Unknown model {model_name!r}; choose from {MODELS}")
    pair_data = pair_prices(prices, y, x)
    folds = make_calendar_folds(pair_data.index, config)
    fold_results: list[pd.DataFrame] = []
    runners = {
        "static": _static_fold,
        "kalman": _kalman_fold,
        "nn": _neural_fold,
    }
    for fold in folds:
        train, test = slice_fold(pair_data, fold)
        fold_results.append(
            runners[model_name](pair_data, train, test, y, x, fold.fold_id, config)
        )
    result = pd.concat(fold_results).sort_index()
    if result.index.has_duplicates:
        raise AssertionError("Overlapping test folds would double-count returns")
    return result


def run_models(
    prices: pd.DataFrame,
    y: str,
    x: str,
    models: Iterable[str],
    config: ResearchConfig,
) -> pd.DataFrame:
    """Run a collection of models and preserve model/date as ordinary columns."""

    outputs = [run_walk_forward(prices, y, x, model, config) for model in models]
    return pd.concat(outputs).sort_values(["model", "date"])

