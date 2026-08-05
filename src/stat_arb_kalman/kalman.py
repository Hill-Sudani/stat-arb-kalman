"""A small, explicit Kalman filter for a time-varying intercept and hedge ratio."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cointegration import ols_hedge_ratio


@dataclass(frozen=True)
class KalmanObservation:
    """Values available at one predict-then-update step."""

    prior_alpha: float
    prior_beta: float
    innovation: float
    innovation_variance: float
    z_score: float
    posterior_alpha: float
    posterior_beta: float
    negative_log_likelihood: float


class HedgeRatioKalmanFilter:
    """Random-walk state model for ``[intercept, hedge ratio]``.

    State:
        theta_t = theta_(t-1) + w_t,       w_t ~ N(0, Q)

    Observation:
        log(y_t) = [1, log(x_t)] theta_t + v_t,  v_t ~ N(0, R)

    The returned innovation is calculated from the *prior* state, before the
    current observation updates the estimate. That ordering is what makes the
    residual usable as a causal trading signal.
    """

    def __init__(
        self,
        initial_alpha: float,
        initial_beta: float,
        observation_variance: float,
        state_variance: float,
        initial_covariance: float = 1e-3,
    ) -> None:
        self.theta = np.array([initial_alpha, initial_beta], dtype=float)
        self.covariance = np.eye(2, dtype=float) * initial_covariance
        self.observation_variance = max(float(observation_variance), 1e-12)
        self.process_covariance = np.eye(2, dtype=float) * max(
            float(state_variance), 1e-14
        )

    def observe(self, log_y: float, log_x: float) -> KalmanObservation:
        """Predict the state, score the innovation, and assimilate one close."""

        observation = np.array([1.0, float(log_x)])
        prior_theta = self.theta.copy()  # F is the identity.
        prior_covariance = self.covariance + self.process_covariance

        innovation = float(log_y - observation @ prior_theta)
        innovation_variance = float(
            observation @ prior_covariance @ observation + self.observation_variance
        )
        innovation_variance = max(innovation_variance, 1e-12)
        kalman_gain = (prior_covariance @ observation) / innovation_variance

        posterior_theta = prior_theta + kalman_gain * innovation
        identity = np.eye(2)
        kh = np.outer(kalman_gain, observation)
        # Joseph form is algebraically equivalent but more numerically stable.
        posterior_covariance = (
            (identity - kh) @ prior_covariance @ (identity - kh).T
            + np.outer(kalman_gain, kalman_gain) * self.observation_variance
        )

        self.theta = posterior_theta
        self.covariance = (posterior_covariance + posterior_covariance.T) / 2.0
        z_score = innovation / np.sqrt(innovation_variance)
        nll = 0.5 * (
            np.log(2.0 * np.pi)
            + np.log(innovation_variance)
            + innovation**2 / innovation_variance
        )
        return KalmanObservation(
            prior_alpha=float(prior_theta[0]),
            prior_beta=float(prior_theta[1]),
            innovation=innovation,
            innovation_variance=innovation_variance,
            z_score=float(z_score),
            posterior_alpha=float(posterior_theta[0]),
            posterior_beta=float(posterior_theta[1]),
            negative_log_likelihood=float(nll),
        )


def _observation_variance(log_y: np.ndarray, log_x: np.ndarray) -> float:
    alpha, beta = ols_hedge_ratio(log_y, log_x)
    residual = log_y - alpha - beta * log_x
    return max(float(np.var(residual, ddof=2)), 1e-10)


def choose_state_variance(
    log_y: np.ndarray,
    log_x: np.ndarray,
    q_grid: tuple[float, ...],
) -> tuple[float, float]:
    """Choose Q by chronological predictive likelihood, never by trading PnL."""

    split = max(60, int(len(log_y) * 0.75))
    if split >= len(log_y) - 20:
        raise ValueError("Training history is too short for Kalman validation")

    fit_y, validation_y = log_y[:split], log_y[split:]
    fit_x, validation_x = log_x[:split], log_x[split:]
    alpha, beta = ols_hedge_ratio(fit_y, fit_x)
    observation_variance = _observation_variance(fit_y, fit_x)

    scores: list[tuple[float, float]] = []
    for state_variance in q_grid:
        model = HedgeRatioKalmanFilter(
            alpha,
            beta,
            observation_variance=observation_variance,
            state_variance=state_variance,
        )
        nll = 0.0
        for current_y, current_x in zip(validation_y, validation_x, strict=True):
            nll += model.observe(float(current_y), float(current_x)).negative_log_likelihood
        scores.append((nll / len(validation_y), state_variance))

    _, selected_q = min(scores, key=lambda item: item[0])
    return float(selected_q), float(observation_variance)


def warm_kalman_filter(
    log_y: np.ndarray,
    log_x: np.ndarray,
    state_variance: float,
    observation_variance: float,
) -> HedgeRatioKalmanFilter:
    """Causally replay training data so the test starts from the latest state."""

    initial_observations = min(60, max(20, len(log_y) // 10))
    alpha, beta = ols_hedge_ratio(
        log_y[:initial_observations],
        log_x[:initial_observations],
    )
    model = HedgeRatioKalmanFilter(
        alpha,
        beta,
        observation_variance=observation_variance,
        state_variance=state_variance,
    )
    for current_y, current_x in zip(
        log_y[initial_observations:],
        log_x[initial_observations:],
        strict=True,
    ):
        model.observe(float(current_y), float(current_x))
    return model

