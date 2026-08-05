import numpy as np
import pandas as pd

from stat_arb_kalman.neural import relationship_features


def test_neural_features_do_not_contain_current_y() -> None:
    index = pd.bdate_range("2024-01-01", periods=20)
    data = pd.DataFrame(
        {
            "Y": np.exp(np.linspace(4.0, 4.2, len(index))),
            "X": np.exp(np.linspace(3.0, 3.3, len(index))),
        },
        index=index,
    )
    features = relationship_features(data, "Y", "X")
    assert "log_y_current" not in features.columns
    # The current x close is known when the residual is calculated at that close.
    assert "log_x_current" in features.columns
    assert all(
        column.startswith("log_return_y_lag_")
        for column in features.columns
        if "_y_" in column
    )

