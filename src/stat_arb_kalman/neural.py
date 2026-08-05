"""A deliberately small neural-network challenger for the spread relationship."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .config import ResearchConfig


@dataclass
class NeuralSpreadModel:
    """Standardized MLP plus the transformations needed for inference."""

    feature_scaler: StandardScaler
    target_scaler: StandardScaler
    model: MLPRegressor

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        standardized_x = self.feature_scaler.transform(features)
        standardized_prediction = self.model.predict(standardized_x).reshape(-1, 1)
        return self.target_scaler.inverse_transform(standardized_prediction).ravel()

    def local_hedge_ratio(self, features: pd.DataFrame, epsilon: float = 1e-4) -> np.ndarray:
        """Numerically estimate d log(y_hat) / d log(x) at every observation."""

        standardized_x = self.feature_scaler.transform(features)
        plus = standardized_x.copy()
        minus = standardized_x.copy()
        plus[:, 0] += epsilon
        minus[:, 0] -= epsilon
        derivative_standardized = (self.model.predict(plus) - self.model.predict(minus)) / (
            2.0 * epsilon
        )
        derivative = (
            derivative_standardized
            * float(self.target_scaler.scale_[0])
            / float(self.feature_scaler.scale_[0])
        )
        # This is only a numerical guard. Gross exposure is normalized later.
        return np.clip(np.nan_to_num(derivative, nan=0.0, posinf=5.0, neginf=-5.0), -5, 5)


def relationship_features(pair_data: pd.DataFrame, y: str, x: str) -> pd.DataFrame:
    """Build features known at signal time without including the current y close."""

    log_y = np.log(pair_data[y])
    log_x = np.log(pair_data[x])
    features = pd.DataFrame(index=pair_data.index)
    features["log_x_current"] = log_x
    for lag in range(1, 6):
        features[f"log_return_x_lag_{lag}"] = log_x.diff().shift(lag - 1)
        features[f"log_return_y_lag_{lag}"] = log_y.diff().shift(lag)
    return features


def fit_neural_spread(
    train_features: pd.DataFrame,
    train_target: pd.Series,
    config: ResearchConfig,
) -> NeuralSpreadModel:
    """Fit the predeclared network only on one fold's training observations."""

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    standardized_x = feature_scaler.fit_transform(train_features)
    standardized_y = target_scaler.fit_transform(
        train_target.to_numpy(dtype=float).reshape(-1, 1)
    ).ravel()
    model = MLPRegressor(
        hidden_layer_sizes=config.nn_hidden_layer_sizes,
        activation="tanh",
        solver="lbfgs",
        alpha=config.nn_alpha,
        max_iter=config.nn_max_iter,
        random_state=config.random_seed,
        shuffle=False,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        model.fit(standardized_x, standardized_y)
    return NeuralSpreadModel(feature_scaler, target_scaler, model)
