import pandas as pd

from stat_arb_kalman.metrics import summarize_folds, summarize_signals


def _daily() -> pd.DataFrame:
    positions = [0, 1, 1, 0, -1, -1, 1, 0]
    return pd.DataFrame(
        {
            "pair": "A-B",
            "model": "static",
            "fold": ["one"] * 6 + ["two"] * 2,
            "z_score": [0.0, -2.0, -1.0, 0.1, 3.0, 2.5, -2.2, 0.0],
            "desired_position": positions,
            "gross_return": [0.01, -0.01] * 4,
            "net_return": [0.01, -0.02] * 4,
        }
    )


def test_a_position_held_into_a_new_fold_counts_as_a_new_entry() -> None:
    row = summarize_signals(_daily()).iloc[0]
    # Two entries in the first fold; the second fold starts flat, so its first
    # day opens a third trade even though the previous row was also in a position.
    assert row["trade_entries"] == 3
    assert row["days_in_position"] == 5
    assert row["days_beyond_entry"] == 4


def test_entries_agree_with_the_per_fold_table() -> None:
    folds = summarize_folds(_daily())
    per_fold = folds.loc[folds["basis"].eq("net"), "trade_entries"].sum()
    assert summarize_signals(_daily()).iloc[0]["trade_entries"] == per_fold
