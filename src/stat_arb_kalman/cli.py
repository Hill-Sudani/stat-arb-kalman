"""Command-line entry point with independently reproducible research stages."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .backtest import MODELS
from .config import ResearchConfig
from .data import download_prices
from .pipeline import run_backtest_stage, run_cointegration_stage, run_full_analysis
from .report import render_architecture


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stat-arb",
        description="Leakage-aware statistical-arbitrage research pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Download/cache adjusted closes.")
    download.add_argument("--force", action="store_true", help="Replace the local cache.")

    cointegration = subparsers.add_parser(
        "cointegration",
        help="Run the fixed calibration-window Engle-Granger screen.",
    )
    cointegration.add_argument("--force-download", action="store_true")

    backtest = subparsers.add_parser(
        "backtest",
        help="Run selected-pair walk-forward baselines.",
    )
    backtest.add_argument(
        "--models",
        default="static,kalman",
        help="Comma-separated subset of static,kalman,nn.",
    )

    robustness = subparsers.add_parser(
        "robustness",
        help="Run all declared trials, DSR, and permutation tests.",
    )
    robustness.add_argument("--permutations", type=int, default=2_000)

    subparsers.add_parser("nn", help="Run only the selected-pair neural challenger.")
    subparsers.add_parser("report", help="Render ARCHITECTURE.md from saved artifacts.")

    run_all = subparsers.add_parser("run-all", help="Run the complete study and report.")
    run_all.add_argument("--permutations", type=int, default=2_000)
    run_all.add_argument("--force-download", action="store_true")
    return parser


def _models(raw: str) -> tuple[str, ...]:
    models = tuple(item.strip().lower() for item in raw.split(",") if item.strip())
    invalid = sorted(set(models) - set(MODELS))
    if invalid or not models:
        raise ValueError(f"Invalid model selection {invalid}; choices are {MODELS}")
    return models


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = ResearchConfig()

    if args.command == "download":
        prices = download_prices(config, force=args.force)
        print(
            f"Saved {len(prices):,} rows x {len(prices.columns)} tickers "
            f"to {config.data_dir.resolve()}"
        )
    elif args.command == "cointegration":
        results = run_cointegration_stage(config, force_download=args.force_download)
        print(results[["selection_rank", "pair", "coint_p_value", "significant_at_5pct"]])
    elif args.command == "backtest":
        daily = run_backtest_stage(config, models=_models(args.models))
        print(
            daily.groupby("model")[["gross_return", "net_return"]]
            .agg(["count", "mean", "std"])
            .round(6)
        )
    elif args.command == "nn":
        daily = run_backtest_stage(config, models=("nn",))
        print(daily.groupby("model")[["gross_return", "net_return"]].agg(["mean", "std"]))
    elif args.command == "robustness":
        if args.permutations < 1_000:
            raise ValueError("The research design requires at least 1,000 permutations")
        result = run_full_analysis(config, n_permutations=args.permutations)
        print(f"Primary pair: {result['primary_pair']}")
        print(result["permutation_summary"])
    elif args.command == "report":
        output = render_architecture(config)
        print(f"Rendered {output.resolve()}")
    elif args.command == "run-all":
        if args.permutations < 1_000:
            raise ValueError("The research design requires at least 1,000 permutations")
        result = run_full_analysis(
            config,
            n_permutations=args.permutations,
            force_download=args.force_download,
        )
        output = render_architecture(config)
        print(f"Primary pair: {result['primary_pair']}")
        print(f"Rendered {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
