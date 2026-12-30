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

## Results

Five ETF pairs were screened. One, **XLI–VIS**, passed the Engle–Granger test
(p = 0.0369) on 2015–2019 data and was traded in 2020–2025, after costs of 3 basis
points per side:

| Model | Net return, 6 years | Net Sharpe | Deflated Sharpe probability | Permutation p | Trades |
|---|---:|---:|---:|---:|---:|
| Static OLS | 1.09% | 0.184 | 10.4% | 0.0120 | 8 |
| Kalman filter | -0.97% | -0.261 | 0.9% | 0.7671 | 1 |
| Neural network | -28.22% | -0.573 | 0.0% | 0.2414 | 33 |

**No model shows a usable edge.** The bar set in advance was a deflated Sharpe
probability of at least 95% *and* a permutation p-value of at most 0.05. The static
model meets the second and clearly misses the first. In plain terms, its timing was
better than random, but a Sharpe of 0.18 is less than the best of 15 tries would
reach by luck, and 1.09% in six years is worth nothing in practice.

What these numbers do not show:

- **That the Kalman filter is worse than static OLS.** It entered one trade in six
  years. Its noise setting makes it expect larger surprises than it gets, so the entry
  signal almost never fires ([details](ARCHITECTURE.md#73-what-won-and-what-the-evidence-actually-supports)).
- **A clean first attempt.** The first screen used 2015–2017 and no pair passed. The
  window was then widened to 2015–2019. The five p-values are not corrected for
  testing five pairs, and 0.0369 would not survive that correction.
- **Much statistical power.** The static result rests on 8 trades.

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
python scripts\verify.py
```

`verify.py` recomputes the tables from the committed return streams. The Yahoo prices
are not in the repository, so on a fresh clone it skips the full rerun and says so.
Yahoo revises adjusted prices, so a new download can shift the numbers slightly.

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
