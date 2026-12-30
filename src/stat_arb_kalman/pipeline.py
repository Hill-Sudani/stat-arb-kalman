"""Orchestration and artifact persistence for the complete experiment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .backtest import MODELS, run_models, run_walk_forward
from .cointegration import screen_cointegration, select_primary_pair
from .config import DEFAULT_PAIRS, ResearchConfig
from .data import download_prices, load_prices
from .metrics import summarize_folds, summarize_signals, summarize_trials
from .robustness import add_deflated_sharpe, permutation_test

# Strategy output without any price column: enough to recompute every reported
# metric, small enough to commit, and free of the downloaded Yahoo prices.
TRIAL_RETURN_COLUMNS = [
    "pair", "model", "fold", "z_score", "desired_position",
    "gross_return", "turnover", "trading_cost", "net_return",
]


def _ensure_artifact_dirs(config: ResearchConfig) -> None:
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    (config.artifact_dir / "figures").mkdir(parents=True, exist_ok=True)


def run_cointegration_stage(
    config: ResearchConfig,
    force_download: bool = False,
) -> pd.DataFrame:
    prices = download_prices(config, force=force_download)
    results = screen_cointegration(prices, config)
    _ensure_artifact_dirs(config)
    results.to_csv(config.artifact_dir / "cointegration_results.csv", index=False)
    return results


def _load_or_screen(config: ResearchConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        prices = load_prices(config)
    except FileNotFoundError:
        prices = download_prices(config)
    results = screen_cointegration(prices, config)
    _ensure_artifact_dirs(config)
    results.to_csv(config.artifact_dir / "cointegration_results.csv", index=False)
    return prices, results


def run_backtest_stage(
    config: ResearchConfig,
    models: tuple[str, ...] = ("static", "kalman"),
) -> pd.DataFrame:
    prices, cointegration = _load_or_screen(config)
    y, x = select_primary_pair(cointegration, config)
    daily = run_models(prices, y, x, models, config)
    _ensure_artifact_dirs(config)
    filename = "nn_stage_daily.csv" if models == ("nn",) else "baseline_stage_daily.csv"
    daily.to_csv(config.artifact_dir / filename, index=True)
    return daily


def run_full_analysis(
    config: ResearchConfig,
    n_permutations: int | None = None,
    force_download: bool = False,
) -> dict[str, pd.DataFrame | str]:
    """Run every declared trial, then evaluate the preselected primary pair."""

    prices = download_prices(config, force=force_download)
    cointegration = screen_cointegration(prices, config)
    primary_y, primary_x = select_primary_pair(cointegration, config)
    primary_pair = f"{primary_y}-{primary_x}"

    trials: list[pd.DataFrame] = []
    for pair in DEFAULT_PAIRS:
        for model in MODELS:
            trials.append(run_walk_forward(prices, pair.y, pair.x, model, config))
    all_daily = pd.concat(trials).sort_values(["pair", "model", "date"])
    primary_daily = all_daily.loc[all_daily["pair"].eq(primary_pair)].copy()

    summary = add_deflated_sharpe(
        summarize_trials(all_daily, config.annualization),
        all_daily,
        config.annualization,
    )
    fold_summary = summarize_folds(primary_daily, config.annualization)
    permutation_count = n_permutations or config.permutations
    permutation_rows: list[dict[str, object]] = []
    permutation_null_rows: list[dict[str, object]] = []
    for offset, model in enumerate(MODELS):
        model_daily = primary_daily.loc[primary_daily["model"].eq(model)]
        result, null = permutation_test(
            model_daily,
            n_permutations=permutation_count,
            seed=config.random_seed + offset,
            annualization=config.annualization,
        )
        permutation_rows.append({"pair": primary_pair, "model": model} | result)
        permutation_null_rows.extend(
            {"pair": primary_pair, "model": model, "permutation": index, "sharpe": value}
            for index, value in enumerate(null)
        )
    permutation_summary = pd.DataFrame(permutation_rows)
    permutation_null = pd.DataFrame(permutation_null_rows)

    _ensure_artifact_dirs(config)
    cointegration.to_csv(config.artifact_dir / "cointegration_results.csv", index=False)
    all_daily.to_csv(config.artifact_dir / "all_trial_daily.csv", index=True)
    primary_daily.to_csv(config.artifact_dir / "primary_daily.csv", index=True)
    all_daily[TRIAL_RETURN_COLUMNS].to_csv(
        config.artifact_dir / "trial_returns.csv", index=True, float_format="%.12g"
    )
    summarize_signals(all_daily).to_csv(config.artifact_dir / "signal_summary.csv", index=False)
    summary.to_csv(config.artifact_dir / "strategy_summary.csv", index=False)
    fold_summary.to_csv(config.artifact_dir / "fold_summary.csv", index=False)
    permutation_summary.to_csv(
        config.artifact_dir / "permutation_summary.csv",
        index=False,
    )
    permutation_null.to_csv(config.artifact_dir / "permutation_null.csv", index=False)
    metadata = {
        "primary_pair": primary_pair,
        "primary_y": primary_y,
        "primary_x": primary_x,
        "number_of_candidate_pairs": len(DEFAULT_PAIRS),
        "number_of_models": len(MODELS),
        "number_of_trials": len(DEFAULT_PAIRS) * len(MODELS),
        "configuration": config.serializable(),
    }
    (config.artifact_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    create_figures(
        primary_daily,
        permutation_summary,
        permutation_null,
        config.artifact_dir / "figures",
    )
    return {
        "primary_pair": primary_pair,
        "cointegration": cointegration,
        "daily": primary_daily,
        "summary": summary,
        "fold_summary": fold_summary,
        "permutation_summary": permutation_summary,
    }


def load_analysis_artifacts(config: ResearchConfig) -> dict[str, object]:
    """Load the exact persisted inputs used by the documentation renderer."""

    required = {
        "cointegration": "cointegration_results.csv",
        "summary": "strategy_summary.csv",
        "fold_summary": "fold_summary.csv",
        "permutation_summary": "permutation_summary.csv",
        "signals": "signal_summary.csv",
    }
    loaded: dict[str, object] = {}
    for key, filename in required.items():
        path = config.artifact_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run the robustness stage first")
        loaded[key] = pd.read_csv(path)
    metadata_path = config.artifact_dir / "run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"{metadata_path} is missing")
    loaded["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
    return loaded


def create_figures(
    primary_daily: pd.DataFrame,
    permutation_summary: pd.DataFrame,
    permutation_null: pd.DataFrame,
    figure_dir: Path,
) -> None:
    """Save compact evidence plots; CSV artifacts remain the authority."""

    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for model, group in primary_daily.groupby("model"):
        wealth = (1.0 + group.sort_index()["net_return"]).cumprod()
        ax.plot(wealth.index, wealth, label=model)
    ax.set(title="Out-of-sample net equity curves", ylabel="Growth of $1", xlabel="Date")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "equity_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for model in ("static", "kalman", "nn"):
        group = primary_daily.loc[primary_daily["model"].eq(model)].sort_index()
        ax.plot(group.index, group["hedge_ratio"], label=model, alpha=0.85)
    ax.set(title="Out-of-sample hedge-ratio estimates", ylabel="Hedge ratio", xlabel="Date")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "hedge_ratios.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for axis, model in zip(axes, MODELS, strict=True):
        null = permutation_null.loc[
            permutation_null["model"].eq(model),
            "sharpe",
        ].to_numpy()
        actual = float(
            permutation_summary.loc[
                permutation_summary["model"].eq(model),
                "actual_sharpe",
            ].iloc[0]
        )
        axis.hist(null, bins=35, alpha=0.75)
        axis.axvline(actual, color="crimson", linewidth=2, label="actual")
        axis.set_title(model)
        axis.set_xlabel("Net Sharpe")
        axis.legend()
    axes[0].set_ylabel("Permutations")
    fig.suptitle("Within-year signal-timing permutation nulls")
    fig.tight_layout()
    fig.savefig(figure_dir / "permutation_nulls.png", dpi=160)
    plt.close(fig)
