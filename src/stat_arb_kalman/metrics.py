"""Performance and drawdown statistics with explicit edge-case handling."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_sharpe(returns: pd.Series, annualization: int = 252) -> float:
    """Annualized arithmetic Sharpe with a zero cash rate."""

    clean = returns.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(clean) < 2:
        return float("nan")
    volatility = float(clean.std(ddof=1))
    if volatility <= 0:
        return float("nan")
    return float(np.sqrt(annualization) * clean.mean() / volatility)


def drawdown_statistics(returns: pd.Series) -> tuple[float, int]:
    """Return maximum peak-to-trough loss and longest underwater run."""

    clean = returns.fillna(0.0).astype(float)
    wealth = (1.0 + clean).cumprod()
    running_peak = wealth.cummax()
    drawdown = wealth / running_peak - 1.0
    max_drawdown = float(drawdown.min()) if len(drawdown) else float("nan")

    longest = 0
    current = 0
    for underwater in (drawdown < -1e-15).to_numpy():
        if underwater:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return max_drawdown, longest


def performance_metrics(returns: pd.Series, annualization: int = 252) -> dict[str, float]:
    """Calculate statistics for one continuous out-of-sample return stream."""

    clean = returns.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if clean.empty:
        raise ValueError("Cannot calculate metrics for an empty return series")
    wealth = (1.0 + clean).cumprod()
    total_return = float(wealth.iloc[-1] - 1.0)
    years = len(clean) / annualization
    annualized_return = (
        float(wealth.iloc[-1] ** (1.0 / years) - 1.0)
        if years > 0 and wealth.iloc[-1] > 0
        else float("nan")
    )
    max_drawdown, duration = drawdown_statistics(clean)
    return {
        "observations": float(len(clean)),
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": float(clean.std(ddof=1) * np.sqrt(annualization)),
        "sharpe": annualized_sharpe(clean, annualization),
        "max_drawdown": max_drawdown,
        "max_drawdown_duration_days": float(duration),
        "hit_rate": float((clean > 0).mean()),
        "worst_day": float(clean.min()),
        "best_day": float(clean.max()),
    }


def summarize_trials(daily: pd.DataFrame, annualization: int = 252) -> pd.DataFrame:
    """Summarize gross and cost-adjusted returns for every pair/model trial."""

    rows: list[dict[str, object]] = []
    for (pair, model), group in daily.groupby(["pair", "model"], sort=True):
        group = group.sort_index()
        for basis, return_column in (("gross", "gross_return"), ("net", "net_return")):
            rows.append(
                {"pair": pair, "model": model, "basis": basis}
                | performance_metrics(group[return_column], annualization)
                | {
                    "total_turnover": float(group["turnover"].sum()),
                    "total_cost": float(group["trading_cost"].sum()),
                }
            )
    return pd.DataFrame(rows)


def summarize_signals(daily: pd.DataFrame) -> pd.DataFrame:
    """How often each trial traded, and how its z-score was scaled out of sample.

    A z-score with a standard deviation far from one is not on the scale its
    entry threshold assumes, so the threshold means something else per model.
    """

    rows: list[dict[str, object]] = []
    for (pair, model), group in daily.groupby(["pair", "model"], sort=True):
        previous = group.groupby("fold")["desired_position"].shift(1).fillna(0)
        rows.append(
            {
                "pair": pair,
                "model": model,
                "trade_entries": int(((group["desired_position"] != 0) & (previous == 0)).sum()),
                "days_in_position": int((group["desired_position"] != 0).sum()),
                "z_score_std": float(group["z_score"].std(ddof=1)),
                "days_beyond_entry": int((group["z_score"].abs() >= 2.0).sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize_folds(daily: pd.DataFrame, annualization: int = 252) -> pd.DataFrame:
    """Expose regime variation rather than hiding it inside an aggregate Sharpe."""

    rows: list[dict[str, object]] = []
    for (pair, model, fold), group in daily.groupby(["pair", "model", "fold"], sort=True):
        for basis, return_column in (("gross", "gross_return"), ("net", "net_return")):
            rows.append(
                {"pair": pair, "model": model, "fold": fold, "basis": basis}
                | performance_metrics(group[return_column], annualization)
                | {
                    "trading_days": len(group),
                    "trade_entries": int(
                        (
                            (group["desired_position"] != 0)
                            & (group["desired_position"].shift(1).fillna(0) == 0)
                        ).sum()
                    ),
                }
            )
    return pd.DataFrame(rows)

