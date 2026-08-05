"""Engle-Granger cointegration screen and stationarity diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint

from .config import DEFAULT_PAIRS, ResearchConfig
from .data import pair_prices


def ols_hedge_ratio(log_y: np.ndarray, log_x: np.ndarray) -> tuple[float, float]:
    """Fit ``log(y) = alpha + beta * log(x) + residual`` by least squares."""

    design = np.column_stack([np.ones(len(log_x)), log_x])
    alpha, beta = np.linalg.lstsq(design, log_y, rcond=None)[0]
    return float(alpha), float(beta)


def adf_diagnostic(values: np.ndarray) -> tuple[float, float]:
    """Return augmented Dickey-Fuller statistic and p-value."""

    statistic, p_value, *_ = adfuller(values, autolag="AIC")
    return float(statistic), float(p_value)


def screen_cointegration(prices: pd.DataFrame, config: ResearchConfig) -> pd.DataFrame:
    """Screen candidates on a fixed calibration period before every test fold."""

    rows: list[dict[str, object]] = []
    for pair in DEFAULT_PAIRS:
        paired = pair_prices(prices, pair.y, pair.x)
        train = paired.loc[config.selection_start : config.selection_end].copy()
        if len(train) < config.min_train_observations:
            raise ValueError(
                f"Only {len(train)} observations in selection period for {pair.name}"
            )
        log_y = np.log(train[pair.y].to_numpy(dtype=float))
        log_x = np.log(train[pair.x].to_numpy(dtype=float))

        coint_stat, coint_p, critical_values = coint(log_y, log_x, trend="c", autolag="aic")
        alpha, beta = ols_hedge_ratio(log_y, log_x)
        spread = log_y - alpha - beta * log_x
        y_adf_stat, y_adf_p = adf_diagnostic(log_y)
        x_adf_stat, x_adf_p = adf_diagnostic(log_x)
        spread_adf_stat, spread_adf_p = adf_diagnostic(spread)

        rows.append(
            {
                "pair": pair.name,
                "y": pair.y,
                "x": pair.x,
                "selection_train_start": config.selection_start,
                "selection_train_end": config.selection_end,
                "observations": len(train),
                "ols_alpha": alpha,
                "ols_beta": beta,
                "coint_statistic": float(coint_stat),
                "coint_p_value": float(coint_p),
                "coint_critical_1pct": float(critical_values[0]),
                "coint_critical_5pct": float(critical_values[1]),
                "coint_critical_10pct": float(critical_values[2]),
                "log_y_adf_statistic": y_adf_stat,
                "log_y_adf_p_value": y_adf_p,
                "log_x_adf_statistic": x_adf_stat,
                "log_x_adf_p_value": x_adf_p,
                "spread_adf_statistic": spread_adf_stat,
                "spread_adf_p_value": spread_adf_p,
                "significant_at_5pct": bool(coint_p < config.cointegration_alpha),
                "rationale": pair.rationale,
            }
        )

    results = pd.DataFrame(rows).sort_values(
        ["significant_at_5pct", "coint_p_value"],
        ascending=[False, True],
    )
    results["selection_rank"] = np.arange(1, len(results) + 1)
    return results.reset_index(drop=True)


def select_primary_pair(results: pd.DataFrame, config: ResearchConfig) -> tuple[str, str]:
    """Select the lowest-p candidate and require actual significance."""

    significant = results.loc[results["coint_p_value"] < config.cointegration_alpha]
    if significant.empty:
        best = results.iloc[0]
        raise RuntimeError(
            "No candidate passed the predeclared 5% cointegration threshold; "
            f"best was {best['pair']} with p={best['coint_p_value']:.4g}. "
            "Continuing would turn a failed screen into an overfit strategy."
        )
    winner = significant.sort_values("coint_p_value").iloc[0]
    return str(winner["y"]), str(winner["x"])
