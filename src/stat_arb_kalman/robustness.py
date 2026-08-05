"""Multiple-testing correction and empirical signal-timing permutation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from .metrics import annualized_sharpe

EULER_MASCHERONI = 0.5772156649015329


def expected_maximum_sharpe(
    n_trials: int,
    sharpe_standard_deviation: float,
) -> float:
    """Expected best daily Sharpe under N independent zero-skill trials."""

    if n_trials <= 1 or sharpe_standard_deviation <= 0:
        return 0.0
    first_quantile = norm.ppf(1.0 - 1.0 / n_trials)
    second_quantile = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(
        sharpe_standard_deviation
        * (
            (1.0 - EULER_MASCHERONI) * first_quantile
            + EULER_MASCHERONI * second_quantile
        )
    )


def deflated_sharpe_probability(
    returns: pd.Series,
    n_trials: int,
    trial_daily_sharpe_standard_deviation: float,
) -> tuple[float, float]:
    """Bailey/López de Prado-style DSR probability and benchmark Sharpe.

    This combines a multiple-testing benchmark (the expected best Sharpe among
    all trials) with the probabilistic Sharpe adjustment for sample size,
    skewness, and non-Gaussian kurtosis.
    """

    clean = returns.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(clean) < 3:
        return float("nan"), float("nan")
    return_std = float(np.std(clean, ddof=1))
    if return_std <= 0:
        return float("nan"), float("nan")
    observed_daily_sharpe = float(np.mean(clean) / return_std)
    benchmark = expected_maximum_sharpe(
        n_trials,
        trial_daily_sharpe_standard_deviation,
    )
    sample_skew = float(skew(clean, bias=False))
    sample_kurtosis = float(kurtosis(clean, fisher=False, bias=False))
    denominator_squared = (
        1.0
        - sample_skew * observed_daily_sharpe
        + ((sample_kurtosis - 1.0) / 4.0) * observed_daily_sharpe**2
    )
    denominator = np.sqrt(max(denominator_squared, 1e-12))
    test_statistic = (
        (observed_daily_sharpe - benchmark) * np.sqrt(len(clean) - 1) / denominator
    )
    return float(norm.cdf(test_statistic)), float(benchmark)


def add_deflated_sharpe(
    summary: pd.DataFrame,
    daily: pd.DataFrame,
    annualization: int = 252,
) -> pd.DataFrame:
    """Add DSR while counting every declared pair/model attempt.

    A zero-trade strategy has zero mean and zero volatility, so its conventional
    Sharpe ratio is undefined rather than zero. It must still count as a tried
    strategy in the multiple-testing penalty. Its undefined Sharpe is omitted
    only from the cross-trial dispersion estimate, and its own DSR remains
    undefined because there is no return variance.
    """

    result = summary.copy()
    net_rows = result["basis"].eq("net")
    net_trials = result.loc[net_rows].copy()
    n_trials = len(net_trials[["pair", "model"]].drop_duplicates())
    if n_trials != len(net_trials):
        raise ValueError("Expected exactly one net summary row per pair/model trial")

    trial_sharpes = net_trials["sharpe"].copy()
    zero_trade_trials = (
        net_trials["annualized_volatility"].eq(0.0)
        & net_trials["total_return"].eq(0.0)
        & trial_sharpes.isna()
    )
    unexplained_missing = trial_sharpes.isna() & ~zero_trade_trials
    if unexplained_missing.any():
        missing = net_trials.loc[unexplained_missing, ["pair", "model"]]
        raise ValueError(
            "Undefined Sharpe for a non-zero trial; cannot estimate DSR dispersion: "
            f"{missing.to_dict(orient='records')}"
        )

    trial_annualized_sharpes = trial_sharpes.dropna().to_numpy(dtype=float)
    trial_daily_sharpes = trial_annualized_sharpes / np.sqrt(annualization)
    cross_trial_std = (
        float(np.std(trial_daily_sharpes, ddof=1)) if len(trial_daily_sharpes) > 1 else 0.0
    )
    # A completely homogeneous trial set still has sampling uncertainty.
    if cross_trial_std <= 0:
        typical_n = max(int(result.loc[net_rows, "observations"].median()), 2)
        cross_trial_std = 1.0 / np.sqrt(typical_n - 1)

    result["deflated_sharpe_probability"] = np.nan
    result["dsr_benchmark_sharpe"] = np.nan
    result["number_of_trials"] = n_trials
    for row_index in result.index[net_rows]:
        row = result.loc[row_index]
        subset = daily.loc[
            (daily["pair"] == row["pair"]) & (daily["model"] == row["model"]),
            "net_return",
        ]
        probability, benchmark_daily = deflated_sharpe_probability(
            subset,
            n_trials=n_trials,
            trial_daily_sharpe_standard_deviation=cross_trial_std,
        )
        result.loc[row_index, "deflated_sharpe_probability"] = probability
        result.loc[row_index, "dsr_benchmark_sharpe"] = benchmark_daily * np.sqrt(
            annualization
        )
    return result


def permutation_test(
    daily: pd.DataFrame,
    n_permutations: int,
    seed: int,
    annualization: int = 252,
) -> tuple[dict[str, float], np.ndarray]:
    """Break signal/next-return alignment while preserving pair covariance.

    The two asset-return columns are permuted together *within each test year*.
    This keeps their same-day covariance and each year's empirical distribution,
    but destroys whether a position anticipated the returns that followed.
    """

    ordered = daily.sort_index().copy()
    actual_sharpe = annualized_sharpe(ordered["net_return"], annualization)
    rng = np.random.default_rng(seed)
    null_sharpes = np.empty(n_permutations, dtype=float)

    fold_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for _, fold in ordered.groupby("fold", sort=False):
        fold_arrays.append(
            (
                fold["y_return"].to_numpy(dtype=float),
                fold["x_return"].to_numpy(dtype=float),
                fold[["weight_y", "weight_x"]].to_numpy(dtype=float),
                fold["trading_cost"].to_numpy(dtype=float),
            )
        )

    for permutation in range(n_permutations):
        permuted_net: list[np.ndarray] = []
        for y_return, x_return, weights, costs in fold_arrays:
            order = rng.permutation(len(y_return))
            shuffled_pair_returns = np.column_stack([y_return[order], x_return[order]])
            gross = np.sum(weights * shuffled_pair_returns, axis=1)
            permuted_net.append(gross - costs)
        null_sharpes[permutation] = annualized_sharpe(
            pd.Series(np.concatenate(permuted_net)),
            annualization,
        )

    finite_null = null_sharpes[np.isfinite(null_sharpes)]
    if not len(finite_null):
        raise RuntimeError("Permutation null produced no finite Sharpe ratios")
    count_at_least_actual = int(np.sum(finite_null >= actual_sharpe))
    summary = {
        "actual_sharpe": actual_sharpe,
        "null_mean_sharpe": float(np.mean(finite_null)),
        "null_std_sharpe": float(np.std(finite_null, ddof=1)),
        "null_5pct_sharpe": float(np.quantile(finite_null, 0.05)),
        "null_50pct_sharpe": float(np.quantile(finite_null, 0.50)),
        "null_95pct_sharpe": float(np.quantile(finite_null, 0.95)),
        "percentile": float(100.0 * np.mean(finite_null < actual_sharpe)),
        "one_sided_p_value": float(
            (count_at_least_actual + 1) / (len(finite_null) + 1)
        ),
        "permutations": float(len(finite_null)),
    }
    return summary, finite_null
