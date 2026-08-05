import numpy as np

from stat_arb_kalman.kalman import HedgeRatioKalmanFilter


def test_one_step_update_matches_scalar_matrix_algebra() -> None:
    model = HedgeRatioKalmanFilter(
        initial_alpha=0.2,
        initial_beta=1.1,
        observation_variance=0.04,
        state_variance=0.01,
        initial_covariance=0.1,
    )
    log_x = 2.0
    log_y = 2.7

    observation = np.array([1.0, log_x])
    prior_theta = np.array([0.2, 1.1])
    prior_covariance = np.eye(2) * 0.11
    innovation = log_y - observation @ prior_theta
    innovation_variance = observation @ prior_covariance @ observation + 0.04
    gain = prior_covariance @ observation / innovation_variance
    expected_posterior = prior_theta + gain * innovation

    result = model.observe(log_y, log_x)
    assert np.isclose(result.innovation, innovation)
    assert np.isclose(result.innovation_variance, innovation_variance)
    assert np.isclose(result.z_score, innovation / np.sqrt(innovation_variance))
    assert np.isclose(result.posterior_alpha, expected_posterior[0])
    assert np.isclose(result.posterior_beta, expected_posterior[1])
    assert result.posterior_beta > result.prior_beta


def test_current_observation_is_scored_before_it_updates_state() -> None:
    model = HedgeRatioKalmanFilter(0.0, 1.0, 0.01, 1e-6)
    first = model.observe(3.0, 2.0)
    second = model.observe(3.0, 2.0)
    assert first.prior_beta == 1.0
    assert abs(second.innovation) < abs(first.innovation)

