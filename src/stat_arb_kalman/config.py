"""Central configuration for a reproducible research run."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CandidatePair:
    """Ordered Engle-Granger pair: ``y`` is regressed on ``x``."""

    y: str
    x: str
    rationale: str

    @property
    def name(self) -> str:
        return f"{self.y}-{self.x}"


DEFAULT_PAIRS: tuple[CandidatePair, ...] = (
    CandidatePair("SPY", "IVV", "Two highly liquid ETFs tracking the S&P 500."),
    CandidatePair("XLF", "VFH", "Two broad US financial-sector ETFs."),
    CandidatePair("XLE", "VDE", "Two broad US energy-sector ETFs."),
    CandidatePair("XLK", "VGT", "Two broad US information-technology ETFs."),
    CandidatePair("XLI", "VIS", "Two broad US industrial-sector ETFs."),
)


@dataclass(frozen=True)
class ResearchConfig:
    """Parameters fixed before inspecting out-of-sample performance."""

    start: str = "2015-01-01"
    end: str = "2026-01-01"  # yfinance treats this as exclusive.
    selection_start: str = "2015-01-01"
    selection_end: str = "2019-12-31"
    train_years: int = 3
    first_test_year: int = 2020
    last_test_year: int = 2025
    entry_z: float = 2.0
    exit_z: float = 0.5
    commission_bps: float = 1.0
    slippage_bps: float = 2.0
    annualization: int = 252
    min_train_observations: int = 500
    min_test_observations: int = 150
    cointegration_alpha: float = 0.05
    random_seed: int = 2027
    permutations: int = 2_000
    kalman_q_grid: tuple[float, ...] = (1e-10, 1e-9, 1e-8, 1e-7, 1e-6)
    nn_hidden_layer_sizes: tuple[int, ...] = (16, 8)
    nn_alpha: float = 1e-3
    nn_max_iter: int = 2_000
    data_dir: Path = Path("data/raw")
    artifact_dir: Path = Path("artifacts")

    @property
    def one_way_cost_rate(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 10_000.0

    @property
    def tickers(self) -> list[str]:
        return sorted({ticker for pair in DEFAULT_PAIRS for ticker in (pair.y, pair.x)})

    def serializable(self) -> dict[str, object]:
        values = asdict(self)
        values["data_dir"] = str(self.data_dir)
        values["artifact_dir"] = str(self.artifact_dir)
        values["kalman_q_grid"] = list(self.kalman_q_grid)
        values["nn_hidden_layer_sizes"] = list(self.nn_hidden_layer_sizes)
        values["pairs"] = [asdict(pair) | {"name": pair.name} for pair in DEFAULT_PAIRS]
        return values
