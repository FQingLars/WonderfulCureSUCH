from __future__ import annotations

import math

import pytest

from wonderful_cure.domain.sequence import (
    KalmanConfig,
    SequenceObservation,
    detect_innovation_changes,
    kalman_log_likelihood,
    kalman_log_likelihood_scheduled,
    observation_variance,
    run_kalman_filter,
    run_kalman_filter_scheduled,
)


def _config(**overrides: object) -> KalmanConfig:
    values: dict[str, object] = {
        "process_variance": 1.0,
        "observation_variance": 1.0,
        "reference_tokens": 1,
        "persistence": 1.0,
        "initial_mean": 0.0,
        "initial_variance": 1.0,
        "change_threshold": 2.0,
    }
    values.update(overrides)
    return KalmanConfig(**values)  # type: ignore[arg-type]


def test_observation_variance_uses_token_scaling_and_explicit_override() -> None:
    config = KalmanConfig(observation_variance=0.04, reference_tokens=32)

    short = SequenceObservation(index=0, value=0.5, token_count=8)
    long = SequenceObservation(index=1, value=0.5, token_count=64)
    explicit = SequenceObservation(index=2, value=0.5, token_count=8, variance=0.125)

    assert observation_variance(short, config) == pytest.approx(0.16)
    assert observation_variance(long, config) == pytest.approx(0.02)
    assert observation_variance(explicit, config) == pytest.approx(0.125)


def test_single_observation_matches_hand_calculation() -> None:
    observations = (SequenceObservation(index=0, value=10.0, token_count=1),)
    result = run_kalman_filter(observations, _config())

    assert result.predicted_mean == pytest.approx((0.0,))
    assert result.predicted_variance == pytest.approx((2.0,))
    assert result.filtered_mean == pytest.approx((20.0 / 3.0,))
    assert result.filtered_variance == pytest.approx((2.0 / 3.0,))
    assert result.smoothed_mean == pytest.approx(result.filtered_mean)
    assert result.smoothed_variance == pytest.approx(result.filtered_variance)
    assert result.innovations == pytest.approx((10.0,))
    assert result.innovation_variances == pytest.approx((3.0,))
    assert result.standardized_innovations[0] == pytest.approx(10.0 / math.sqrt(3.0))
    assert result.change_points == (0,)


def test_two_observations_match_hand_calculation_and_rts_smoothing() -> None:
    observations = (
        SequenceObservation(index=0, value=10.0, token_count=1),
        SequenceObservation(index=1, value=10.0, token_count=1),
    )
    result = run_kalman_filter(observations, _config())

    assert result.predicted_mean == pytest.approx((0.0, 20.0 / 3.0))
    assert result.predicted_variance == pytest.approx((2.0, 5.0 / 3.0))
    assert result.filtered_mean == pytest.approx((20.0 / 3.0, 8.75))
    assert result.filtered_variance == pytest.approx((2.0 / 3.0, 5.0 / 8.0))
    assert result.smoothed_mean == pytest.approx((7.5, 8.75))
    assert result.smoothed_variance == pytest.approx((0.5, 5.0 / 8.0))
    assert result.change_points == (0, 1)


def test_missing_observation_predicts_without_update() -> None:
    observations = (
        SequenceObservation(index=0, value=10.0, token_count=1),
        SequenceObservation(index=1, value=None, token_count=2),
        SequenceObservation(index=2, value=10.0, token_count=1),
    )
    result = run_kalman_filter(observations, _config(change_threshold=1.5))

    assert result.filtered_mean[1] == pytest.approx(result.filtered_mean[0])
    assert result.filtered_variance[1] == pytest.approx(result.filtered_variance[0] + 1.0)
    assert result.innovations[1] is None
    assert result.innovation_variances[1] is None
    assert result.standardized_innovations[1] is None
    assert result.change_points == (0, 2)
    assert len(result.smoothed_mean) == 3
    assert all(math.isfinite(value) for value in result.smoothed_mean)


def test_ar1_persistence_changes_the_first_prediction() -> None:
    observations = (SequenceObservation(index=0, value=0.5, token_count=1),)
    config = _config(persistence=0.5, initial_mean=0.4)

    result = run_kalman_filter(observations, config)

    assert result.predicted_mean[0] == pytest.approx(0.2)
    assert result.predicted_variance[0] == pytest.approx(0.5**2 * 1.0 + 1.0)
    assert result.filtered_mean[0] > result.predicted_mean[0]


def test_detect_innovation_changes_handles_threshold_and_missing() -> None:
    standardized = (0.5, -2.6, None, 2.1, 2.0)

    assert detect_innovation_changes(standardized, 2.0) == (1, 3, 4)
    assert detect_innovation_changes(standardized, 3.0) == ()


def test_kalman_log_likelihood_matches_prediction_error_formula() -> None:
    observations = (SequenceObservation(index=0, value=10.0, token_count=1),)
    expected = -0.5 * (math.log(2.0 * math.pi * 3.0) + 100.0 / 3.0)

    assert kalman_log_likelihood(observations, _config()) == pytest.approx(expected)


def test_missing_observations_do_not_add_likelihood_terms() -> None:
    present = (SequenceObservation(index=0, value=10.0, token_count=1),)
    with_gap = (
        SequenceObservation(index=0, value=10.0, token_count=1),
        SequenceObservation(index=1, value=None, token_count=2),
    )

    assert kalman_log_likelihood(with_gap, _config()) == pytest.approx(
        kalman_log_likelihood(present, _config())
    )


def test_scheduled_constant_schedule_matches_constant_filter() -> None:
    observations = (
        SequenceObservation(index=0, value=10.0, token_count=1),
        SequenceObservation(index=1, value=None, token_count=2),
        SequenceObservation(index=2, value=9.0, token_count=1),
    )
    config = _config(change_threshold=2.0)
    constant = run_kalman_filter(observations, config)
    scheduled = run_kalman_filter_scheduled(observations, (config,) * 3)

    assert scheduled.config == config
    assert scheduled.step_configs == (config,) * 3
    assert constant.step_configs == ()
    assert scheduled.filtered_mean == pytest.approx(constant.filtered_mean)
    assert scheduled.filtered_variance == pytest.approx(constant.filtered_variance)
    assert scheduled.smoothed_mean == pytest.approx(constant.smoothed_mean)
    assert scheduled.smoothed_variance == pytest.approx(constant.smoothed_variance)
    assert scheduled.change_points == constant.change_points
    assert kalman_log_likelihood_scheduled(observations, (config,) * 3) == pytest.approx(
        kalman_log_likelihood(observations, config)
    )


def test_scheduled_smoother_uses_next_step_persistence() -> None:
    observations = (
        SequenceObservation(index=0, value=10.0, token_count=1),
        SequenceObservation(index=1, value=10.0, token_count=1),
    )
    first = _config()
    second = _config(persistence=0.5)

    result = run_kalman_filter_scheduled(observations, (first, second))

    assert result.predicted_mean == pytest.approx((0.0, 10.0 / 3.0))
    assert result.filtered_mean == pytest.approx((20.0 / 3.0, 90.0 / 13.0))
    assert result.smoothed_mean == pytest.approx((100.0 / 13.0, 90.0 / 13.0))
    assert result.change_points == (0, 1)


def test_scheduled_length_mismatch_is_rejected() -> None:
    observations = (SequenceObservation(index=0, value=1.0, token_count=1),)

    with pytest.raises(ValueError, match="количество конфигураций"):
        run_kalman_filter_scheduled(observations, ())
    with pytest.raises(ValueError, match="количество конфигураций"):
        kalman_log_likelihood_scheduled(observations, ())


def test_empty_sequence_is_rejected() -> None:
    with pytest.raises(ValueError, match="хотя бы одна"):
        run_kalman_filter(())
    with pytest.raises(ValueError, match="хотя бы одна"):
        kalman_log_likelihood(())


@pytest.mark.parametrize(
    "overrides",
    [
        {"process_variance": 0.0},
        {"observation_variance": -1.0},
        {"reference_tokens": 0},
        {"persistence": 0.0},
        {"persistence": 1.5},
        {"initial_variance": 0.0},
        {"change_threshold": 0.0},
        {"initial_mean": math.nan},
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _config(**overrides)


def test_invalid_observation_is_rejected() -> None:
    with pytest.raises(ValueError, match="index"):
        SequenceObservation(index=-1, value=0.5, token_count=8)
    with pytest.raises(ValueError, match="конечным"):
        SequenceObservation(index=0, value=math.inf, token_count=8)
    with pytest.raises(ValueError, match="token_count"):
        SequenceObservation(index=0, value=0.5, token_count=-1)
    with pytest.raises(ValueError, match="дисперсия"):
        SequenceObservation(index=0, value=0.5, token_count=8, variance=0.0)
