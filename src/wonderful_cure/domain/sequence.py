"""Experimental one-dimensional Kalman filtering for sentence sequences.

The module is deliberately pure: it has no file, model or CLI dependencies.
It estimates a latent AI-likeness trajectory from noisy per-sentence
observations.  This is signal/noise separation for diagnostics, not
document-level calibration.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SequenceObservation:
    """One noisy observation of the latent state at a sequence position.

    ``value`` is ``None`` when the sentence has no reliable score (for example,
    it is too short).  ``variance`` optionally overrides the variance derived
    from ``token_count``.  ``index`` is the original sentence index.
    """

    index: int
    value: float | None
    token_count: int = 0
    variance: float | None = None

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("index наблюдения не может быть отрицательным")
        if self.value is not None and not math.isfinite(self.value):
            raise ValueError("значение наблюдения должно быть конечным")
        if self.token_count < 0:
            raise ValueError("token_count не может быть отрицательным")
        if self.variance is not None and (not math.isfinite(self.variance) or self.variance <= 0.0):
            raise ValueError("дисперсия наблюдения должна быть положительной и конечной")


@dataclass(frozen=True, slots=True)
class KalmanConfig:
    """Parameters of a scalar local-level (random walk / AR(1)) model.

    ``persistence`` is the AR(1) coefficient (1.0 means a random walk).
    ``reference_tokens`` is the sentence length at which
    ``observation_variance`` applies; shorter sentences automatically receive a
    larger measurement variance.  ``change_threshold`` is in standard
    deviations of the one-step innovation.
    """

    process_variance: float = 0.01
    observation_variance: float = 0.04
    reference_tokens: int = 32
    persistence: float = 1.0
    initial_mean: float = 0.5
    initial_variance: float = 0.10
    change_threshold: float = 2.5

    def __post_init__(self) -> None:
        _require_positive("process_variance", self.process_variance)
        _require_positive("observation_variance", self.observation_variance)
        if self.reference_tokens < 1:
            raise ValueError("reference_tokens должен быть не меньше 1")
        if not math.isfinite(self.persistence) or not 0.0 < self.persistence <= 1.0:
            raise ValueError("persistence должен быть в интервале (0, 1]")
        if not math.isfinite(self.initial_mean):
            raise ValueError("initial_mean должен быть конечным")
        _require_positive("initial_variance", self.initial_variance)
        _require_positive("change_threshold", self.change_threshold)


@dataclass(frozen=True, slots=True)
class KalmanResult:
    """Forward filter, offline RTS smoother and innovation diagnostics.

    ``config`` is the first step configuration.  ``step_configs`` is populated
    only for a time-varying schedule; it is empty for a constant configuration.
    """

    config: KalmanConfig
    filtered_mean: tuple[float, ...]
    filtered_variance: tuple[float, ...]
    predicted_mean: tuple[float, ...]
    predicted_variance: tuple[float, ...]
    smoothed_mean: tuple[float, ...]
    smoothed_variance: tuple[float, ...]
    innovations: tuple[float | None, ...]
    innovation_variances: tuple[float | None, ...]
    standardized_innovations: tuple[float | None, ...]
    change_points: tuple[int, ...]
    step_configs: tuple[KalmanConfig, ...] = ()


def _require_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} должна быть положительной и конечной")


def _require_observations(observations: Sequence[SequenceObservation]) -> None:
    if not observations:
        raise ValueError("нужна хотя бы одна позиция последовательности")


def observation_variance(
    observation: SequenceObservation,
    config: KalmanConfig,
) -> float:
    """Resolve the measurement variance for one observation.

    An explicit variance wins.  Otherwise short sentences are considered less
    reliable: the variance scales inversely with the token count relative to
    ``config.reference_tokens``.
    """

    if observation.variance is not None:
        return observation.variance
    tokens = max(observation.token_count, 1)
    return config.observation_variance * config.reference_tokens / tokens


def detect_innovation_changes(
    standardized_innovations: Sequence[float | None],
    threshold: float,
) -> tuple[int, ...]:
    """Return positions whose absolute standardised innovation reaches threshold."""

    _require_positive("threshold", threshold)
    return tuple(
        position
        for position, value in enumerate(standardized_innovations)
        if value is not None and abs(value) >= threshold
    )


@dataclass(frozen=True, slots=True)
class _ForwardPass:
    filtered_mean: tuple[float, ...]
    filtered_variance: tuple[float, ...]
    predicted_mean: tuple[float, ...]
    predicted_variance: tuple[float, ...]
    innovations: tuple[float | None, ...]
    innovation_variances: tuple[float | None, ...]
    standardized_innovations: tuple[float | None, ...]
    log_likelihood: float


def _forward_pass(
    observations: Sequence[SequenceObservation],
    configs: Sequence[KalmanConfig],
) -> _ForwardPass:
    filtered_mean: list[float] = []
    filtered_variance: list[float] = []
    predicted_mean: list[float] = []
    predicted_variance: list[float] = []
    innovations: list[float | None] = []
    innovation_variances: list[float | None] = []
    standardized: list[float | None] = []
    log_likelihood = 0.0

    mean = configs[0].initial_mean
    variance = configs[0].initial_variance

    for observation, config in zip(observations, configs, strict=True):
        phi = config.persistence
        pred_mean = phi * mean
        pred_variance = phi * phi * variance + config.process_variance
        predicted_mean.append(pred_mean)
        predicted_variance.append(pred_variance)

        if observation.value is None:
            innovations.append(None)
            innovation_variances.append(None)
            standardized.append(None)
            post_mean = pred_mean
            post_variance = pred_variance
        else:
            r = observation_variance(observation, config)
            innovation = observation.value - pred_mean
            s = pred_variance + r
            gain = pred_variance / s
            post_mean = pred_mean + gain * innovation
            post_variance = (1.0 - gain) * pred_variance
            z_score = innovation / math.sqrt(s)
            innovations.append(innovation)
            innovation_variances.append(s)
            standardized.append(z_score)
            log_likelihood += -0.5 * (math.log(2.0 * math.pi * s) + innovation * innovation / s)

        filtered_mean.append(post_mean)
        filtered_variance.append(post_variance)
        mean = post_mean
        variance = post_variance

    return _ForwardPass(
        filtered_mean=tuple(filtered_mean),
        filtered_variance=tuple(filtered_variance),
        predicted_mean=tuple(predicted_mean),
        predicted_variance=tuple(predicted_variance),
        innovations=tuple(innovations),
        innovation_variances=tuple(innovation_variances),
        standardized_innovations=tuple(standardized),
        log_likelihood=log_likelihood,
    )


def _validate_configs(
    observations: Sequence[SequenceObservation],
    configs: Sequence[KalmanConfig],
) -> None:
    _require_observations(observations)
    if len(configs) != len(observations):
        raise ValueError("количество конфигураций должно совпадать с длиной последовательности")


def _smooth(
    forward: _ForwardPass,
    configs: Sequence[KalmanConfig],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    smoothed_mean = list(forward.filtered_mean)
    smoothed_variance = list(forward.filtered_variance)
    for position in range(len(forward.filtered_mean) - 2, -1, -1):
        next_prediction_variance = forward.predicted_variance[position + 1]
        phi = configs[position + 1].persistence
        smoother_gain = forward.filtered_variance[position] * phi / next_prediction_variance
        smoothed_mean[position] = forward.filtered_mean[position] + smoother_gain * (
            smoothed_mean[position + 1] - forward.predicted_mean[position + 1]
        )
        smoothed_variance[position] = forward.filtered_variance[position] + (
            smoother_gain
            * smoother_gain
            * (smoothed_variance[position + 1] - next_prediction_variance)
        )
    return (
        tuple(smoothed_mean),
        tuple(max(0.0, value) for value in smoothed_variance),
    )


def _build_result(
    forward: _ForwardPass,
    configs: Sequence[KalmanConfig],
    *,
    store_steps: bool,
) -> KalmanResult:
    smoothed_mean, smoothed_variance = _smooth(forward, configs)
    change_points = tuple(
        position
        for position, value in enumerate(forward.standardized_innovations)
        if value is not None and abs(value) >= configs[position].change_threshold
    )
    return KalmanResult(
        config=configs[0],
        filtered_mean=forward.filtered_mean,
        filtered_variance=forward.filtered_variance,
        predicted_mean=forward.predicted_mean,
        predicted_variance=forward.predicted_variance,
        smoothed_mean=smoothed_mean,
        smoothed_variance=smoothed_variance,
        innovations=forward.innovations,
        innovation_variances=forward.innovation_variances,
        standardized_innovations=forward.standardized_innovations,
        change_points=change_points,
        step_configs=tuple(configs) if store_steps else (),
    )


def kalman_log_likelihood(
    observations: Sequence[SequenceObservation],
    config: KalmanConfig | None = None,
) -> float:
    """Marginal log-likelihood of observations (prediction-error decomposition)."""

    _require_observations(observations)
    resolved = config or KalmanConfig()
    configs = (resolved,) * len(observations)
    return _forward_pass(observations, configs).log_likelihood


def kalman_log_likelihood_scheduled(
    observations: Sequence[SequenceObservation],
    configs: Sequence[KalmanConfig],
) -> float:
    """Marginal log-likelihood for a per-position configuration schedule."""

    _validate_configs(observations, configs)
    return _forward_pass(observations, tuple(configs)).log_likelihood


def run_kalman_filter(
    observations: Sequence[SequenceObservation],
    config: KalmanConfig | None = None,
) -> KalmanResult:
    """Run the forward Kalman filter, RTS smoother and innovation detector."""

    _require_observations(observations)
    resolved = config or KalmanConfig()
    configs = (resolved,) * len(observations)
    forward = _forward_pass(observations, configs)
    return _build_result(forward, configs, store_steps=False)


def run_kalman_filter_scheduled(
    observations: Sequence[SequenceObservation],
    configs: Sequence[KalmanConfig],
) -> KalmanResult:
    """Run filter and RTS smoother with a per-position configuration schedule."""

    _validate_configs(observations, configs)
    resolved_configs = tuple(configs)
    forward = _forward_pass(observations, resolved_configs)
    return _build_result(forward, resolved_configs, store_steps=True)
