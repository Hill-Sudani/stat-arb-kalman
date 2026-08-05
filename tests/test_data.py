import numpy as np
import pandas as pd

from stat_arb_kalman.config import ResearchConfig
from stat_arb_kalman.data import make_calendar_folds, slice_fold


def test_calendar_folds_are_chronological_and_test_years_do_not_overlap() -> None:
    index = pd.bdate_range("2015-01-01", "2025-12-31")
    config = ResearchConfig()
    folds = make_calendar_folds(index, config)

    assert len(folds) == 6
    assert [fold.test_start.year for fold in folds] == list(range(2020, 2026))
    seen_test_dates: set[pd.Timestamp] = set()
    frame = pd.DataFrame({"value": np.arange(len(index))}, index=index)
    for fold in folds:
        train, test = slice_fold(frame, fold)
        assert train.index.max() < test.index.min()
        assert not seen_test_dates.intersection(test.index)
        seen_test_dates.update(test.index)


def test_fold_train_window_rolls_instead_of_expanding() -> None:
    index = pd.bdate_range("2015-01-01", "2025-12-31")
    folds = make_calendar_folds(index, ResearchConfig())
    assert folds[0].train_start.year == 2017
    assert folds[1].train_start.year == 2018
    assert folds[-1].train_start.year == 2022
