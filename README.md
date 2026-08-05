# Adaptive Statistical Arbitrage with a Kalman Filter

This project is a deliberately leakage-aware research study of daily ETF pairs
trading. It compares:

1. a static OLS hedge ratio,
2. an adaptive state-space hedge ratio estimated by a Kalman filter, and
3. a small nonlinear `MLPRegressor` challenger.

The goal is not to manufacture an attractive equity curve. The goal is to test
whether an apparently mean-reverting relationship survives realistic costs,
strict chronological validation, multiple-testing correction, permutation
testing, and different market regimes.

The detailed concepts, derivations, empirical tables, limitations, interview
questions, and manual verification exercises are in
[ARCHITECTURE.md](ARCHITECTURE.md). The file is regenerated from measured
artifacts by the pipeline so that its claims remain tied to the actual run.

## Quick start (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m stat_arb_kalman run-all --permutations 2000
pytest
```

The default research interval is 2015-01-01 through 2025-12-31 (the download
end date is the exclusive value 2026-01-01). Pair selection uses the fixed
2015–2019 calibration period. The yearly out-of-sample strategy tests are 2020
through 2025; every test year is preceded by a fresh three-calendar-year
training window.

## Reproducible stage commands

```powershell
python -m stat_arb_kalman download
python -m stat_arb_kalman cointegration
python -m stat_arb_kalman backtest --models static,kalman
python -m stat_arb_kalman robustness --permutations 2000
python -m stat_arb_kalman nn
python -m stat_arb_kalman report
```

Each command persists its prerequisites when needed, so the stage commands may
be run independently. `run-all` is the canonical end-to-end command.

This is a research/education project, not investment advice. It does not model
borrow availability, taxes, market impact, intraday execution, or ETF creation
and redemption mechanics.
