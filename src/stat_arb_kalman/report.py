"""Render measured artifacts into the explanatory architecture document."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ResearchConfig
from .pipeline import load_analysis_artifacts


def _percent(value: float, digits: int = 2) -> str:
    return "—" if pd.isna(value) else f"{100.0 * value:.{digits}f}%"


def _number(value: float, digits: int = 3) -> str:
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without adding another dependency."""

    columns = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    widths = [
        max(len(columns[index]), *(len(row[index]) for row in rows))
        for index in range(len(columns))
    ]
    header = "| " + " | ".join(
        columns[index].ljust(widths[index]) for index in range(len(columns))
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| "
        + " | ".join(row[index].ljust(widths[index]) for index in range(len(columns)))
        + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _cointegration_table(cointegration: pd.DataFrame) -> str:
    table = cointegration[
        [
            "selection_rank",
            "pair",
            "observations",
            "ols_beta",
            "coint_statistic",
            "coint_p_value",
            "spread_adf_p_value",
            "significant_at_5pct",
        ]
    ].copy()
    table.columns = [
        "Rank",
        "Pair",
        "Train N",
        "OLS beta",
        "EG stat",
        "EG p",
        "Spread ADF p",
        "p < 0.05",
    ]
    table["OLS beta"] = table["OLS beta"].map(lambda value: _number(value, 4))
    table["EG stat"] = table["EG stat"].map(lambda value: _number(value, 3))
    table["EG p"] = table["EG p"].map(lambda value: f"{value:.3g}")
    table["Spread ADF p"] = table["Spread ADF p"].map(lambda value: f"{value:.3g}")
    table["p < 0.05"] = table["p < 0.05"].map(lambda value: "yes" if value else "no")
    return _markdown_table(table)


def _overall_table(
    summary: pd.DataFrame,
    permutation: pd.DataFrame,
    primary_pair: str,
) -> str:
    selected = summary.loc[summary["pair"].eq(primary_pair)].copy()
    rows: list[dict[str, str]] = []
    for model in ("static", "kalman", "nn"):
        gross = selected.loc[
            selected["model"].eq(model) & selected["basis"].eq("gross")
        ].iloc[0]
        net = selected.loc[
            selected["model"].eq(model) & selected["basis"].eq("net")
        ].iloc[0]
        perm = permutation.loc[permutation["model"].eq(model)].iloc[0]
        rows.append(
            {
                "Model": model,
                "Gross return": _percent(gross["total_return"]),
                "Net return": _percent(net["total_return"]),
                "Gross Sharpe": _number(gross["sharpe"]),
                "Net Sharpe": _number(net["sharpe"]),
                "DSR probability": _percent(net["deflated_sharpe_probability"], 1),
                "Permutation percentile": f"{perm['percentile']:.1f}%",
                "Permutation p": _number(perm["one_sided_p_value"], 4),
                "Gross max DD": _percent(gross["max_drawdown"]),
                "Net max DD": _percent(net["max_drawdown"]),
                "Net DD days": str(int(net["max_drawdown_duration_days"])),
                "Total costs": _percent(net["total_cost"]),
            }
        )
    return _markdown_table(pd.DataFrame(rows))


def _period_table(fold_summary: pd.DataFrame, primary_pair: str) -> str:
    selected = fold_summary.loc[
        fold_summary["pair"].eq(primary_pair) & fold_summary["basis"].eq("net")
    ].copy()
    selected["Test year"] = selected["fold"].str.split("_to_").str[-1]
    table = selected[
        [
            "Test year",
            "model",
            "total_return",
            "sharpe",
            "max_drawdown",
            "max_drawdown_duration_days",
            "trade_entries",
        ]
    ].copy()
    table.columns = [
        "Test year",
        "Model",
        "Net return",
        "Net Sharpe",
        "Max DD",
        "DD days",
        "Entries",
    ]
    table["Net return"] = table["Net return"].map(_percent)
    table["Net Sharpe"] = table["Net Sharpe"].map(_number)
    table["Max DD"] = table["Max DD"].map(_percent)
    table["DD days"] = table["DD days"].astype(int).astype(str)
    table["Entries"] = table["Entries"].astype(int).astype(str)
    return _markdown_table(table.sort_values(["Test year", "Model"]))


def _signal_table(signals: pd.DataFrame, primary_pair: str) -> str:
    table = signals.loc[signals["pair"].eq(primary_pair)].set_index("model")
    return _markdown_table(
        pd.DataFrame(
            [
                {
                    "Model": model,
                    "Trades entered, 2020–2025": str(int(table.loc[model, "trade_entries"])),
                    "Days in a position": str(int(table.loc[model, "days_in_position"])),
                    "Std of z-score (1 = as assumed)": _number(table.loc[model, "z_score_std"], 2),
                }
                for model in ("static", "kalman", "nn")
            ]
        )
    )


def _honest_analysis(
    summary: pd.DataFrame,
    permutation: pd.DataFrame,
    primary_pair: str,
) -> str:
    net = summary.loc[
        summary["pair"].eq(primary_pair) & summary["basis"].eq("net")
    ].set_index("model")
    ranked = net["sharpe"].sort_values(ascending=False)
    winner = str(ranked.index[0])
    best_sharpe = float(ranked.iloc[0])
    gross = summary.loc[
        summary["pair"].eq(primary_pair) & summary["basis"].eq("gross")
    ].set_index("model")
    cost_damage = {
        model: float(gross.loc[model, "total_return"] - net.loc[model, "total_return"])
        for model in net.index
    }
    worst_cost_model = max(cost_damage, key=cost_damage.get)

    evidence_sentences: list[str] = []
    for model in ("static", "kalman", "nn"):
        dsr = float(net.loc[model, "deflated_sharpe_probability"])
        perm = permutation.loc[permutation["model"].eq(model)].iloc[0]
        if dsr >= 0.95 and float(perm["one_sided_p_value"]) <= 0.05:
            verdict = "passes both the 95% DSR and 5% permutation gates"
        elif dsr >= 0.95:
            verdict = "passes the DSR gate but not the permutation gate"
        elif float(perm["one_sided_p_value"]) <= 0.05:
            verdict = "passes the permutation gate but not the DSR gate"
        else:
            verdict = "passes neither predeclared robustness gate"
        evidence_sentences.append(
            f"- **{model}:** {verdict} "
            f"(DSR={dsr:.1%}, permutation p={float(perm['one_sided_p_value']):.4f})."
        )

    complexity_result = (
        "The adaptive Kalman model beat the static baseline on net Sharpe."
        if float(net.loc["kalman", "sharpe"]) > float(net.loc["static", "sharpe"])
        else "The adaptive Kalman model did not beat the static baseline on net Sharpe."
    )
    nn_result = (
        "The neural network beat both simpler models on net Sharpe."
        if float(net.loc["nn", "sharpe"])
        > max(float(net.loc["static", "sharpe"]), float(net.loc["kalman", "sharpe"]))
        else "The neural network did not beat both simpler models on net Sharpe."
    )
    return (
        f"By aggregate out-of-sample **net Sharpe**, **{winner}** ranked first at "
        f"{best_sharpe:.3f}. {complexity_result} {nn_result} This ranking is descriptive, "
        "not proof of a tradeable edge.\n\n"
        + "\n".join(evidence_sentences)
        + "\n\n"
        f"Costs hurt **{worst_cost_model}** most in cumulative-return points "
        f"({cost_damage[worst_cost_model]:.2%}), which is a warning that turnover can "
        "erase an apparently useful signal. A model is treated as statistically "
        "credible only when DSR and the empirical timing test agree; otherwise the "
        "correct conclusion is that this sample does not establish a robust edge."
    )


def _expected_ranges(
    cointegration: pd.DataFrame,
    summary: pd.DataFrame,
    primary_pair: str,
    config: ResearchConfig,
) -> str:
    winner = cointegration.sort_values("selection_rank").iloc[0]
    selected = summary.loc[
        summary["pair"].eq(primary_pair) & summary["basis"].eq("net")
    ]
    min_sharpe = float(selected["sharpe"].min())
    max_sharpe = float(selected["sharpe"].max())
    low = min_sharpe - 0.20
    high = max_sharpe + 0.20
    return (
        f"- Cached prices should contain 10 ticker columns and roughly 2,700–2,800 "
        f"trading-day rows for the fixed 2015–2025 interval.\n"
        f"- The first screen should select **{primary_pair}**. Its recorded "
        f"Engle–Granger p-value is {float(winner['coint_p_value']):.3g}; values can move "
        "slightly if Yahoo revises adjusted-price history, but it should remain below "
        "the predeclared 0.05 cutoff.\n"
        f"- The run should produce {config.last_test_year - config.first_test_year + 1} "
        f"non-overlapping test folds ({config.first_test_year} through "
        f"{config.last_test_year}), "
        "15 pair/model trials, and 3 primary-pair model comparisons.\n"
        f"- Primary-pair net Sharpes should remain approximately in [{low:.2f}, "
        f"{high:.2f}]. This is a drift-detection band, not a promise of performance.\n"
        "- With `--permutations 2000`, each model's null must contain exactly 2,000 "
        "finite Sharpe values and its reported percentile must be in [0, 100].\n"
        "- `pytest` should finish with all tests passing. A materially different pair, "
        "fold count, or metric band is a prompt to inspect data revisions and package "
        "versions rather than to tune the strategy until the old answer returns."
    )


def render_architecture(
    config: ResearchConfig,
    template_path: Path = Path("docs/ARCHITECTURE.template.md"),
    output_path: Path = Path("ARCHITECTURE.md"),
) -> Path:
    """Substitute measured tables into the complete conceptual write-up."""

    artifacts = load_analysis_artifacts(config)
    cointegration = artifacts["cointegration"]
    summary = artifacts["summary"]
    fold_summary = artifacts["fold_summary"]
    permutation = artifacts["permutation_summary"]
    signals = artifacts["signals"]
    metadata = artifacts["metadata"]
    assert isinstance(cointegration, pd.DataFrame)
    assert isinstance(summary, pd.DataFrame)
    assert isinstance(fold_summary, pd.DataFrame)
    assert isinstance(permutation, pd.DataFrame)
    assert isinstance(signals, pd.DataFrame)
    assert isinstance(metadata, dict)
    primary_pair = str(metadata["primary_pair"])

    if not template_path.exists():
        raise FileNotFoundError(template_path)
    text = template_path.read_text(encoding="utf-8")
    replacements = {
        "{{PRIMARY_PAIR}}": primary_pair,
        "{{COINTEGRATION_TABLE}}": _cointegration_table(cointegration),
        "{{OVERALL_TABLE}}": _overall_table(summary, permutation, primary_pair),
        "{{PERIOD_TABLE}}": _period_table(fold_summary, primary_pair),
        "{{SIGNAL_TABLE}}": _signal_table(signals, primary_pair),
        "{{HONEST_ANALYSIS}}": _honest_analysis(summary, permutation, primary_pair),
        "{{EXPECTED_RANGES}}": _expected_ranges(
            cointegration,
            summary,
            primary_pair,
            config,
        ),
    }
    for token, replacement in replacements.items():
        text = text.replace(token, replacement)
    unresolved = [token for token in replacements if token in text]
    if unresolved:
        raise RuntimeError(f"Unresolved report placeholders: {unresolved}")
    output_path.write_text(text, encoding="utf-8")
    return output_path
