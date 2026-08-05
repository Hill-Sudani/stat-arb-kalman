"""Market-data download, validation, caching, and chronological folds."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import ResearchConfig

PRICE_FILE = "adjusted_close.csv"


@dataclass(frozen=True)
class CalendarFold:
    """A fixed-length train window followed by one untouched test year."""

    fold_id: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def _normalize_download(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Extract adjusted close prices across yfinance output variants."""

    if raw.empty:
        raise RuntimeError("yfinance returned no rows")

    if isinstance(raw.columns, pd.MultiIndex):
        level_zero = raw.columns.get_level_values(0)
        if "Close" in level_zero:
            prices = raw["Close"]
        elif "Adj Close" in level_zero:
            prices = raw["Adj Close"]
        else:
            raise RuntimeError(f"No close-price field in yfinance columns: {raw.columns}")
    else:
        field = "Close" if "Close" in raw.columns else "Adj Close"
        if len(tickers) != 1 or field not in raw.columns:
            raise RuntimeError(f"Unexpected yfinance columns: {raw.columns}")
        prices = raw[[field]].rename(columns={field: tickers[0]})

    prices = prices.rename_axis("date").sort_index()
    prices.index = pd.to_datetime(prices.index, utc=True).tz_localize(None)
    prices = prices.reindex(columns=tickers)
    prices = prices.apply(pd.to_numeric, errors="coerce")
    return prices.dropna(how="all")


def validate_prices(prices: pd.DataFrame, config: ResearchConfig) -> None:
    """Fail loudly on data problems that could silently distort a backtest."""

    missing_columns = sorted(set(config.tickers) - set(prices.columns))
    if missing_columns:
        raise ValueError(f"Missing ticker columns: {missing_columns}")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("Price index must be unique and sorted")
    if (prices <= 0).any().any():
        raise ValueError("Adjusted prices must be strictly positive")

    coverage = prices.notna().sum()
    too_short = coverage[coverage < config.min_train_observations + config.min_test_observations]
    if not too_short.empty:
        raise ValueError(f"Insufficient history for: {too_short.to_dict()}")


def download_prices(config: ResearchConfig, force: bool = False) -> pd.DataFrame:
    """Download adjusted daily closes and save a stable local research input."""

    output = config.data_dir / PRICE_FILE
    if output.exists() and not force:
        return load_prices(config)

    import yfinance as yf

    config.data_dir.mkdir(parents=True, exist_ok=True)
    # Avoid contention with yfinance sessions from other projects/processes.
    cache_location = config.data_dir / ".yfinance-cache"
    cache_location.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache_location))
    raw = yf.download(
        config.tickers,
        start=config.start,
        end=config.end,
        auto_adjust=True,
        actions=False,
        progress=False,
        group_by="column",
        threads=False,
    )
    prices = _normalize_download(raw, config.tickers)
    missing = [ticker for ticker in config.tickers if prices[ticker].notna().sum() == 0]
    for ticker in missing:
        retry = yf.download(
            ticker,
            start=config.start,
            end=config.end,
            auto_adjust=True,
            actions=False,
            progress=False,
            group_by="column",
            threads=False,
        )
        recovered = _normalize_download(retry, [ticker])
        prices[ticker] = recovered[ticker].reindex(prices.index)
    validate_prices(prices, config)
    prices.to_csv(output, index_label="date", float_format="%.10f")
    return prices


def load_prices(config: ResearchConfig) -> pd.DataFrame:
    """Load and revalidate the cached adjusted-close panel."""

    path = config.data_dir / PRICE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the download stage first")
    prices = pd.read_csv(path, index_col="date", parse_dates=["date"])
    prices = prices.sort_index()
    validate_prices(prices, config)
    return prices


def pair_prices(prices: pd.DataFrame, y: str, x: str) -> pd.DataFrame:
    """Return synchronized observations; never forward-fill missing market data."""

    paired = prices[[y, x]].dropna().copy()
    if paired.empty:
        raise ValueError(f"No overlapping observations for {y}-{x}")
    return paired


def make_calendar_folds(
    index: pd.DatetimeIndex,
    config: ResearchConfig,
) -> list[CalendarFold]:
    """Construct rolling three-year train / one-year test calendar folds."""

    folds: list[CalendarFold] = []
    for test_year in range(config.first_test_year, config.last_test_year + 1):
        train_start = pd.Timestamp(test_year - config.train_years, 1, 1)
        train_end = pd.Timestamp(test_year - 1, 12, 31)
        test_start = pd.Timestamp(test_year, 1, 1)
        test_end = pd.Timestamp(test_year, 12, 31)

        n_train = int(((index >= train_start) & (index <= train_end)).sum())
        n_test = int(((index >= test_start) & (index <= test_end)).sum())
        if n_train < config.min_train_observations or n_test < config.min_test_observations:
            continue
        folds.append(
            CalendarFold(
                fold_id=f"{train_start.year}-{train_end.year}_to_{test_year}",
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )

    if not folds:
        raise ValueError("No valid walk-forward folds for the available history")
    return folds


def slice_fold(data: pd.DataFrame, fold: CalendarFold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice one fold without any overlap between train and test observations."""

    train = data.loc[fold.train_start : fold.train_end].copy()
    test = data.loc[fold.test_start : fold.test_end].copy()
    if train.index.max() >= test.index.min():
        raise AssertionError("Train/test overlap would leak future information")
    return train, test
