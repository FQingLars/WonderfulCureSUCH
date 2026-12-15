"""Synthetic calibration of window-adaptive Kalman hyperparameters.

Run from the repository root:

    uv run python calibration/kalman_adaptive_experiment.py --seed 0 \
        --json-out reports/kalman-adaptive-experiment.json

The experiment compares constant and window-adaptive ``Q``/``R`` policies on
synthetic sequences whose local noise and process dynamics change from block
to block.  A window policy may use:

* the correlation picture of first differences (variance + lag-1 covariance),
* a local marginal-likelihood fit on a small grid,
* a bank of models selected by local likelihood (hard MMAE),

each with shrinkage toward the global prior.  This is signal/noise separation,
not probability calibration; the main CLI and report are untouched.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from wonderful_cure.domain.sequence import (
    KalmanConfig,
    KalmanResult,
    SequenceObservation,
    kalman_log_likelihood,
    run_kalman_filter,
    run_kalman_filter_scheduled,
)

METHOD_VERSION = "kalman-adaptive-window-experiment-v1"
DISCLAIMER = (
    "Синтетический эксперимент адаптивного фильтра Калмана: разделение "
    "сигнала и шума по окнам, не калибровка вероятности и не вердикт "
    "авторства. Синтетика не заменяет проверку на размеченном корпусе."
)

TOKEN_CYCLE = (8, 12, 24, 40, 6, 16, 32, 10)
MIN_OBSERVED_TOKENS = 8
SHORT_TOKENS_MAX = 16
LONG_TOKENS_MIN = 32
REFERENCE_TOKENS = 32

WINDOW_SIZE = 24
WINDOW_STEP = 6
MIN_WINDOW_OBSERVATIONS = 8
SHRINKAGE = 0.5

BASE_CONFIG = KalmanConfig(
    process_variance=2e-4,
    observation_variance=0.01,
    reference_tokens=REFERENCE_TOKENS,
    persistence=1.0,
    initial_mean=0.5,
    initial_variance=0.10,
    change_threshold=2.0,
)
PROCESS_VARIANCE_GRID = (1e-5, 5e-5, 2e-4, 1e-3, 5e-3)
OBSERVATION_VARIANCE_GRID = (0.0025, 0.005, 0.01, 0.02, 0.04)
REGIME_LEVELS = (
    (1e-5, 0.0025),
    (1e-5, 0.04),
    (5e-4, 0.0025),
    (1e-4, 0.01),
)
DEFAULT_REGIME_BLOCK = 12
DEFAULT_DOCUMENT_BLOCK = 10

METHODS = (
    "global_fixed",
    "global_tuned",
    "window_corr",
    "window_corr_unshrunk",
    "window_likelihood",
    "mmmae",
    "oracle",
)


@dataclass(frozen=True, slots=True)
class RegimeScenario:
    name: str
    true_state: tuple[float, ...]
    observations: tuple[SequenceObservation, ...]
    true_process_variance: tuple[float, ...]
    true_observation_variance: tuple[float, ...]
    edit_segments: tuple[tuple[int, int], ...] = ()
    baseline_state: float | None = None


def _token_count(position: int, cycle_offset: int = 0) -> int:
    return TOKEN_CYCLE[(position + cycle_offset) % len(TOKEN_CYCLE)]


def _block_regimes(
    length: int,
    rng: random.Random,
    *,
    block_length: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    process: list[float] = []
    observation: list[float] = []
    while len(process) < length:
        process_variance, observation_variance = rng.choice(REGIME_LEVELS)
        remaining = length - len(process)
        size = min(block_length, remaining)
        process.extend([process_variance] * size)
        observation.extend([observation_variance] * size)
    return tuple(process), tuple(observation)


def _simulate_states(
    length: int,
    process_variance: Sequence[float],
    rng: random.Random,
    *,
    start: float,
) -> tuple[float, ...]:
    state = start
    states: list[float] = []
    for position in range(length):
        if position > 0:
            state += rng.gauss(0.0, math.sqrt(process_variance[position]))
            state = min(0.98, max(0.02, state))
        states.append(state)
    return tuple(states)


def _observe(
    true_state: Sequence[float],
    observation_variance: Sequence[float],
    rng: random.Random,
    *,
    cycle_offset: int,
) -> tuple[SequenceObservation, ...]:
    observations: list[SequenceObservation] = []
    for position, state in enumerate(true_state):
        tokens = _token_count(position, cycle_offset)
        if tokens < MIN_OBSERVED_TOKENS:
            value: float | None = None
        else:
            sd = math.sqrt(observation_variance[position] * REFERENCE_TOKENS / tokens)
            value = min(1.0, max(0.0, state + rng.gauss(0.0, sd)))
        observations.append(
            SequenceObservation(
                index=position,
                value=value,
                token_count=tokens,
            )
        )
    return tuple(observations)


def make_regime_scenario(
    name: str,
    rng: random.Random,
    *,
    length: int = 80,
    block_length: int = DEFAULT_REGIME_BLOCK,
) -> RegimeScenario:
    """Clean sequence with block-wise changes of ``Q`` and ``R``."""

    process_variance, observation_variance = _block_regimes(
        length,
        rng,
        block_length=block_length,
    )
    true_state = _simulate_states(
        length,
        process_variance,
        rng,
        start=rng.uniform(0.35, 0.65),
    )
    observations = _observe(
        true_state,
        observation_variance,
        rng,
        cycle_offset=rng.randrange(len(TOKEN_CYCLE)),
    )
    return RegimeScenario(
        name=name,
        true_state=true_state,
        observations=observations,
        true_process_variance=process_variance,
        true_observation_variance=observation_variance,
    )


def make_edit_scenario(rng: random.Random) -> RegimeScenario:
    """AI-like baseline with short local edits under varying observation noise."""

    length = 80
    baseline = 0.72
    edit_state = 0.36
    edit_segments = ((15, 17), (40, 41), (62, 64))
    true_state = [baseline] * length
    for start, end in edit_segments:
        for position in range(start, end + 1):
            true_state[position] = edit_state
    process_variance = (1e-5,) * length
    _, observation_variance = _block_regimes(
        length,
        rng,
        block_length=DEFAULT_REGIME_BLOCK,
    )
    observations = _observe(
        true_state,
        observation_variance,
        rng,
        cycle_offset=rng.randrange(len(TOKEN_CYCLE)),
    )
    return RegimeScenario(
        name="ai_with_small_edits",
        true_state=tuple(true_state),
        observations=observations,
        true_process_variance=process_variance,
        true_observation_variance=observation_variance,
        edit_segments=edit_segments,
        baseline_state=baseline,
    )


def make_documents(
    rng: random.Random,
    *,
    source: str,
    count: int,
    length: int = 40,
    with_edits: bool = False,
) -> list[RegimeScenario]:
    """Generate synthetic human/AI documents with varying observation noise."""

    if source not in ("human", "ai"):
        raise ValueError(f"неизвестный источник документов: {source!r}")
    documents: list[RegimeScenario] = []
    for document_index in range(count):
        baseline = rng.uniform(0.18, 0.55) if source == "human" else rng.uniform(0.42, 0.82)
        true_state = [baseline] * length
        edit_segments: tuple[tuple[int, int], ...] = ()
        if with_edits:
            edit_state = max(0.12, baseline - 0.30)
            segments = ((8, 9), (25, 27))
            edit_segments = segments
            for start, end in segments:
                for position in range(start, end + 1):
                    true_state[position] = edit_state
        process_variance = (1e-5,) * length
        _, observation_variance = _block_regimes(
            length,
            rng,
            block_length=DEFAULT_DOCUMENT_BLOCK,
        )
        observations = _observe(
            true_state,
            observation_variance,
            rng,
            cycle_offset=rng.randrange(len(TOKEN_CYCLE)),
        )
        documents.append(
            RegimeScenario(
                name=f"{source}_{document_index}",
                true_state=tuple(true_state),
                observations=observations,
                true_process_variance=process_variance,
                true_observation_variance=observation_variance,
                edit_segments=edit_segments,
                baseline_state=baseline,
            )
        )
    return documents


def _observed_count(observations: Sequence[SequenceObservation]) -> int:
    return sum(1 for observation in observations if observation.value is not None)


def _windows(length: int, width: int, step: int) -> list[tuple[int, int]]:
    if width < 2:
        raise ValueError("window_size должен быть не меньше 2")
    if step < 1:
        raise ValueError("window_step должен быть не меньше 1")
    if length <= width:
        return [(0, length)]
    bounds: list[tuple[int, int]] = []
    start = 0
    while start + width <= length:
        bounds.append((start, start + width))
        start += step
    if bounds[-1][1] < length:
        bounds.append((length - width, length))
    return list(dict.fromkeys(bounds))


def _local_initial_config(
    observations: Sequence[SequenceObservation],
    prior: KalmanConfig,
) -> KalmanConfig:
    values = [observation.value for observation in observations if observation.value is not None]
    if not values:
        return prior
    mean = sum(values) / len(values)
    variance = max(
        sum((value - mean) ** 2 for value in values) / len(values),
        1e-4,
    )
    return replace(prior, initial_mean=mean, initial_variance=variance)


def _tune_window_config(
    observations: Sequence[SequenceObservation],
    prior: KalmanConfig,
) -> KalmanConfig:
    if _observed_count(observations) < 4:
        return prior
    local = _local_initial_config(observations, prior)
    best = local
    best_likelihood = kalman_log_likelihood(observations, local)
    for process_variance in PROCESS_VARIANCE_GRID:
        for observation_variance in OBSERVATION_VARIANCE_GRID:
            candidate = replace(
                local,
                process_variance=process_variance,
                observation_variance=observation_variance,
            )
            likelihood = kalman_log_likelihood(observations, candidate)
            if likelihood > best_likelihood:
                best = candidate
                best_likelihood = likelihood
    return best


def _global_tuned_config(
    observations: Sequence[SequenceObservation],
    prior: KalmanConfig,
) -> KalmanConfig:
    best = prior
    best_likelihood = kalman_log_likelihood(observations, prior)
    for process_variance in PROCESS_VARIANCE_GRID:
        for observation_variance in OBSERVATION_VARIANCE_GRID:
            candidate = replace(
                prior,
                process_variance=process_variance,
                observation_variance=observation_variance,
            )
            likelihood = kalman_log_likelihood(observations, candidate)
            if likelihood > best_likelihood:
                best = candidate
                best_likelihood = likelihood
    return best


def _shrink_config(
    local: KalmanConfig,
    prior: KalmanConfig,
    alpha: float,
) -> KalmanConfig:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("shrinkage должен быть в интервале [0, 1]")
    if alpha == 1.0:
        return prior
    q_weight = 1.0 - alpha
    return replace(
        prior,
        process_variance=math.exp(
            alpha * math.log(prior.process_variance) + q_weight * math.log(local.process_variance)
        ),
        observation_variance=math.exp(
            alpha * math.log(prior.observation_variance)
            + q_weight * math.log(local.observation_variance)
        ),
    )


def _correlation_config(
    observations: Sequence[SequenceObservation],
    prior: KalmanConfig,
) -> KalmanConfig:
    """Estimate ``Q`` and ``R`` from first-difference variance and lag-1 covariance.

    For a local-level model ``d_t = y_t - y_{t-1} = w_t + v_t - v_{t-1}``:

    - ``E[d_t^2] = Q + R * (a_t + a_{t-1})``;
    - ``E[-d_t d_{t+1}] = R * a_t``;

    where ``a_t`` is the token-count variance multiplier.  A robust least-squares
    fit gives local ``Q`` and ``R``.  Large differences (likely edits) are
    trimmed before fitting.
    """

    observed = [
        (position, observation.value, observation.token_count)
        for position, observation in enumerate(observations)
        if observation.value is not None
    ]
    differences: list[tuple[int, float, float, float]] = []
    for (left_pos, left_value, left_tokens), (
        right_pos,
        right_value,
        right_tokens,
    ) in itertools.pairwise(observed):
        if right_pos != left_pos + 1:
            continue
        assert left_value is not None and right_value is not None
        left_scale = prior.reference_tokens / max(left_tokens, 1)
        right_scale = prior.reference_tokens / max(right_tokens, 1)
        differences.append(
            (
                right_pos,
                right_value - left_value,
                left_scale,
                right_scale,
            )
        )
    if len(differences) < 4:
        return prior

    median_abs = statistics.median(abs(item[1]) for item in differences)
    cutoff = max(median_abs * 4.0, 1e-6)
    kept = [item for item in differences if abs(item[1]) <= cutoff]
    if len(kept) < 4:
        kept = differences

    variance_rows = [
        (left_scale + right_scale, difference * difference)
        for _, difference, left_scale, right_scale in kept
    ]
    by_position = {item[0]: item for item in kept}
    covariance_rows: list[tuple[float, float]] = []
    for right_pos, difference, _, right_scale in kept:
        following = by_position.get(right_pos + 1)
        if following is None:
            continue
        covariance_rows.append((right_scale, -difference * following[1]))
    if len(covariance_rows) < 2:
        return prior

    s11 = float(len(variance_rows))
    s12 = sum(scale for scale, _ in variance_rows)
    s22 = sum(scale * scale for scale, _ in variance_rows) + sum(
        scale * scale for scale, _ in covariance_rows
    )
    b1 = sum(target for _, target in variance_rows)
    b2 = sum(scale * target for scale, target in variance_rows) + sum(
        scale * target for scale, target in covariance_rows
    )
    determinant = s11 * s22 - s12 * s12
    if abs(determinant) < 1e-18:
        return prior

    process_variance = (b1 * s22 - s12 * b2) / determinant
    observation_variance = (s11 * b2 - s12 * b1) / determinant
    if (
        not math.isfinite(process_variance)
        or not math.isfinite(observation_variance)
        or process_variance <= 0.0
        or observation_variance <= 0.0
    ):
        return prior
    return replace(
        prior,
        process_variance=min(max(process_variance, 1e-8), 1.0),
        observation_variance=min(max(observation_variance, 1e-6), 1.0),
    )


def _schedule_from_windows(
    length: int,
    prior: KalmanConfig,
    estimates: Sequence[tuple[int, int, KalmanConfig]],
) -> tuple[KalmanConfig, ...]:
    log_process = [0.0] * length
    log_observation = [0.0] * length
    counts = [0] * length
    for start, end, config in estimates:
        log_q = math.log(config.process_variance)
        log_r = math.log(config.observation_variance)
        for position in range(start, end):
            log_process[position] += log_q
            log_observation[position] += log_r
            counts[position] += 1
    schedule: list[KalmanConfig] = []
    for position in range(length):
        if counts[position] == 0:
            schedule.append(prior)
        else:
            schedule.append(
                replace(
                    prior,
                    process_variance=math.exp(log_process[position] / counts[position]),
                    observation_variance=math.exp(log_observation[position] / counts[position]),
                )
            )
    return tuple(schedule)


def _window_schedule(
    observations: Sequence[SequenceObservation],
    prior: KalmanConfig,
    estimator: Callable[[Sequence[SequenceObservation], KalmanConfig], KalmanConfig],
    *,
    alpha: float,
    window_size: int,
    window_step: int,
) -> tuple[KalmanConfig, ...]:
    estimates: list[tuple[int, int, KalmanConfig]] = []
    for start, end in _windows(len(observations), window_size, window_step):
        window = observations[start:end]
        if _observed_count(window) < MIN_WINDOW_OBSERVATIONS:
            local = prior
        else:
            local = estimator(window, prior)
        estimates.append((start, end, _shrink_config(local, prior, alpha)))
    return _schedule_from_windows(len(observations), prior, estimates)


def _mmmae_schedule(
    observations: Sequence[SequenceObservation],
    prior: KalmanConfig,
    *,
    window_size: int,
    window_step: int,
) -> tuple[KalmanConfig, ...]:
    bank = (
        prior,
        *(
            replace(
                prior,
                process_variance=process_variance,
                observation_variance=observation_variance,
            )
            for process_variance in PROCESS_VARIANCE_GRID
            for observation_variance in OBSERVATION_VARIANCE_GRID
        ),
    )
    estimates: list[tuple[int, int, KalmanConfig]] = []
    for start, end in _windows(len(observations), window_size, window_step):
        window = observations[start:end]
        if _observed_count(window) < MIN_WINDOW_OBSERVATIONS:
            local = prior
        else:
            initial = _local_initial_config(window, prior)
            best = prior
            best_likelihood = -math.inf
            for candidate in bank:
                configured = replace(
                    candidate,
                    initial_mean=initial.initial_mean,
                    initial_variance=initial.initial_variance,
                )
                likelihood = kalman_log_likelihood(window, configured)
                if likelihood > best_likelihood:
                    best = configured
                    best_likelihood = likelihood
            local = replace(
                prior,
                process_variance=best.process_variance,
                observation_variance=best.observation_variance,
            )
        estimates.append((start, end, local))
    return _schedule_from_windows(len(observations), prior, estimates)


def _oracle_schedule(
    scenario: RegimeScenario,
    prior: KalmanConfig,
) -> tuple[KalmanConfig, ...]:
    return tuple(
        replace(
            prior,
            process_variance=process_variance,
            observation_variance=observation_variance,
        )
        for process_variance, observation_variance in zip(
            scenario.true_process_variance,
            scenario.true_observation_variance,
            strict=True,
        )
    )


def _run_method(
    scenario: RegimeScenario,
    method: str,
    *,
    window_size: int = WINDOW_SIZE,
    window_step: int = WINDOW_STEP,
    shrinkage: float = SHRINKAGE,
) -> tuple[KalmanResult, tuple[KalmanConfig, ...]]:
    observations = scenario.observations
    if method == "global_fixed":
        schedule = (BASE_CONFIG,) * len(observations)
        result = run_kalman_filter(observations, BASE_CONFIG)
    elif method == "global_tuned":
        config = _global_tuned_config(observations, BASE_CONFIG)
        schedule = (config,) * len(observations)
        result = run_kalman_filter(observations, config)
    elif method == "window_corr":
        schedule = _window_schedule(
            observations,
            BASE_CONFIG,
            _correlation_config,
            alpha=shrinkage,
            window_size=window_size,
            window_step=window_step,
        )
        result = run_kalman_filter_scheduled(observations, schedule)
    elif method == "window_corr_unshrunk":
        schedule = _window_schedule(
            observations,
            BASE_CONFIG,
            _correlation_config,
            alpha=0.0,
            window_size=window_size,
            window_step=window_step,
        )
        result = run_kalman_filter_scheduled(observations, schedule)
    elif method == "window_likelihood":
        schedule = _window_schedule(
            observations,
            BASE_CONFIG,
            _tune_window_config,
            alpha=shrinkage,
            window_size=window_size,
            window_step=window_step,
        )
        result = run_kalman_filter_scheduled(observations, schedule)
    elif method == "mmmae":
        schedule = _mmmae_schedule(
            observations,
            BASE_CONFIG,
            window_size=window_size,
            window_step=window_step,
        )
        result = run_kalman_filter_scheduled(observations, schedule)
    elif method == "oracle":
        schedule = _oracle_schedule(scenario, BASE_CONFIG)
        result = run_kalman_filter_scheduled(observations, schedule)
    else:
        raise ValueError(f"неизвестный метод: {method!r}")
    return result, schedule


def _rmse(estimates: Sequence[float], truth: Sequence[float]) -> float:
    if not estimates:
        return math.nan
    if len(estimates) != len(truth):
        raise ValueError("длины оценок и истины должны совпадать")
    return math.sqrt(
        sum((estimate - actual) ** 2 for estimate, actual in zip(estimates, truth, strict=True))
        / len(estimates)
    )


def _observed_rmse_for_result(
    scenario: RegimeScenario,
    result: KalmanResult,
    attribute: str,
) -> dict[str, float]:
    values: tuple[float, ...] = getattr(result, attribute)
    observed = [
        position
        for position, observation in enumerate(scenario.observations)
        if observation.value is not None
    ]

    def bucket(positions: Sequence[int]) -> float:
        return _rmse(
            [values[position] for position in positions],
            [scenario.true_state[position] for position in positions],
        )

    short = [
        position
        for position in observed
        if scenario.observations[position].token_count <= SHORT_TOKENS_MAX
    ]
    long = [
        position
        for position in observed
        if scenario.observations[position].token_count >= LONG_TOKENS_MIN
    ]
    return {
        "all": bucket(observed),
        "short": bucket(short),
        "long": bucket(long),
    }


def _raw_noise_metrics(scenarios: Sequence[RegimeScenario]) -> dict[str, float]:
    def bucket(positions: Sequence[tuple[RegimeScenario, int]]) -> float:
        return _rmse(
            [
                scenario.observations[position].value  # type: ignore[arg-type]
                for scenario, position in positions
            ],
            [scenario.true_state[position] for scenario, position in positions],
        )

    observed: list[tuple[RegimeScenario, int]] = []
    for scenario in scenarios:
        for position, observation in enumerate(scenario.observations):
            if observation.value is not None:
                observed.append((scenario, position))
    return {
        "all": bucket(observed),
        "short": bucket(
            [
                (scenario, position)
                for scenario, position in observed
                if scenario.observations[position].token_count <= SHORT_TOKENS_MAX
            ]
        ),
        "long": bucket(
            [
                (scenario, position)
                for scenario, position in observed
                if scenario.observations[position].token_count >= LONG_TOKENS_MIN
            ]
        ),
    }


def _method_noise_metrics(
    scenarios: Sequence[RegimeScenario],
    method: str,
    *,
    window_size: int,
    window_step: int,
    shrinkage: float,
) -> dict[str, object]:
    filtered: dict[str, list[float]] = {"all": [], "short": [], "long": []}
    smoothed: dict[str, list[float]] = {"all": [], "short": [], "long": []}
    truth: dict[str, list[float]] = {"all": [], "short": [], "long": []}
    for scenario in scenarios:
        result, _ = _run_method(
            scenario,
            method,
            window_size=window_size,
            window_step=window_step,
            shrinkage=shrinkage,
        )
        observed = [
            position
            for position, observation in enumerate(scenario.observations)
            if observation.value is not None
        ]
        buckets = {
            "all": observed,
            "short": [
                position
                for position in observed
                if scenario.observations[position].token_count <= SHORT_TOKENS_MAX
            ],
            "long": [
                position
                for position in observed
                if scenario.observations[position].token_count >= LONG_TOKENS_MIN
            ],
        }
        for bucket, positions in buckets.items():
            truth[bucket].extend(scenario.true_state[position] for position in positions)
            filtered[bucket].extend(result.filtered_mean[position] for position in positions)
            smoothed[bucket].extend(result.smoothed_mean[position] for position in positions)
    return {
        bucket: {
            "filtered": _rmse(filtered[bucket], truth[bucket]),
            "smoothed": _rmse(smoothed[bucket], truth[bucket]),
        }
        for bucket in ("all", "short", "long")
    }


def _edit_metrics(
    scenarios: Sequence[RegimeScenario],
    method: str,
    *,
    window_size: int,
    window_step: int,
    shrinkage: float,
) -> dict[str, object]:
    total_positions = 0
    total_change_points = 0
    false_positives = 0
    total_segments = 0
    detected_segments = 0
    observed_edit_count = 0
    filtered_error = 0.0
    smoothed_error = 0.0
    filtered_edit_sum = 0.0
    smoothed_edit_sum = 0.0
    baseline_sum = 0.0

    for scenario in scenarios:
        if scenario.baseline_state is None:
            raise ValueError("сценарий правок должен задавать baseline_state")
        result, _ = _run_method(
            scenario,
            method,
            window_size=window_size,
            window_step=window_step,
            shrinkage=shrinkage,
        )
        change_points = set(result.change_points)
        total_positions += len(scenario.observations)
        total_change_points += len(change_points)
        tolerant_positions: set[int] = set()
        for start, end in scenario.edit_segments:
            low = max(0, start - 1)
            high = min(len(scenario.observations) - 1, end + 1)
            tolerant_positions.update(range(low, high + 1))
            total_segments += 1
            if any(position in change_points for position in range(low, high + 1)):
                detected_segments += 1
        false_positives += sum(
            1 for position in change_points if position not in tolerant_positions
        )
        for start, end in scenario.edit_segments:
            for position in range(start, end + 1):
                observation = scenario.observations[position]
                if observation.value is None:
                    continue
                truth = scenario.true_state[position]
                filtered_error += (result.filtered_mean[position] - truth) ** 2
                smoothed_error += (result.smoothed_mean[position] - truth) ** 2
                filtered_edit_sum += result.filtered_mean[position]
                smoothed_edit_sum += result.smoothed_mean[position]
                baseline_sum += scenario.baseline_state
                observed_edit_count += 1
    if observed_edit_count == 0:
        raise ValueError("в сценариях правок нет наблюдаемых позиций")
    return {
        "scenarios": len(scenarios),
        "segments": total_segments,
        "change_points": total_change_points,
        "detection_rate": detected_segments / total_segments,
        "false_positives": false_positives,
        "false_positive_rate": false_positives / total_positions,
        "edit_rmse": {
            "filtered": math.sqrt(filtered_error / observed_edit_count),
            "smoothed": math.sqrt(smoothed_error / observed_edit_count),
        },
        "edit_contrast_vs_baseline": {
            "filtered": (baseline_sum - filtered_edit_sum) / observed_edit_count,
            "smoothed": (baseline_sum - smoothed_edit_sum) / observed_edit_count,
        },
    }


def _false_alarm_metrics(
    documents: Sequence[RegimeScenario],
    method: str,
    *,
    window_size: int,
    window_step: int,
    shrinkage: float,
) -> dict[str, object]:
    total_positions = 0
    total_observed = 0
    total_change_points = 0
    for scenario in documents:
        result, _ = _run_method(
            scenario,
            method,
            window_size=window_size,
            window_step=window_step,
            shrinkage=shrinkage,
        )
        total_positions += len(scenario.observations)
        total_observed += _observed_count(scenario.observations)
        total_change_points += len(result.change_points)
    return {
        "documents": len(documents),
        "positions": total_positions,
        "observed_positions": total_observed,
        "change_points": total_change_points,
        "rate_per_position": (total_change_points / total_positions if total_positions else 0.0),
        "rate_per_observed": (total_change_points / total_observed if total_observed else 0.0),
    }


def _raw_document_score(scenario: RegimeScenario) -> float:
    values = [
        observation.value for observation in scenario.observations if observation.value is not None
    ]
    return sum(values) / len(values) if values else 0.5


def _estimated_document_score(
    scenario: RegimeScenario,
    result: KalmanResult,
    attribute: str,
) -> float:
    field = {
        "filtered": "filtered_mean",
        "smoothed": "smoothed_mean",
    }.get(attribute, attribute)
    values: tuple[float, ...] = getattr(result, field)
    positions = [
        position
        for position, observation in enumerate(scenario.observations)
        if observation.value is not None
    ]
    if not positions:
        return 0.5
    return sum(values[position] for position in positions) / len(positions)


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Rank-based ROC-AUC with average ties."""

    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    positives = [score for label, score in zip(labels, scores, strict=True) if label == 1]
    negatives = [score for label, score in zip(labels, scores, strict=True) if label == 0]
    if not positives or not negatives:
        raise ValueError("ROC-AUC requires both classes")
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _document_auc(
    human_documents: Sequence[RegimeScenario],
    ai_documents: Sequence[RegimeScenario],
    edited_ai_documents: Sequence[RegimeScenario],
    *,
    method: str | None,
    window_size: int,
    window_step: int,
    shrinkage: float,
) -> dict[str, float]:
    def scores(
        documents: Sequence[RegimeScenario],
        attribute: str,
    ) -> list[float]:
        result_scores: list[float] = []
        for scenario in documents:
            if method is None:
                result_scores.append(_raw_document_score(scenario))
            else:
                result, _ = _run_method(
                    scenario,
                    method,
                    window_size=window_size,
                    window_step=window_step,
                    shrinkage=shrinkage,
                )
                result_scores.append(_estimated_document_score(scenario, result, attribute))
        return result_scores

    human_labels = [0] * len(human_documents)
    ai_labels = [1] * len(ai_documents)
    edited_labels = [1] * len(edited_ai_documents)
    attributes = ("raw",) if method is None else ("filtered", "smoothed")
    output: dict[str, float] = {}
    for attribute in attributes:
        human_scores = scores(human_documents, attribute)
        ai_scores = scores(ai_documents, attribute)
        edited_scores = scores(edited_ai_documents, attribute)
        output[f"human_vs_ai_{attribute}"] = roc_auc(
            human_labels + ai_labels,
            human_scores + ai_scores,
        )
        output[f"human_vs_edited_ai_{attribute}"] = roc_auc(
            human_labels + edited_labels,
            human_scores + edited_scores,
        )
    return output


def _raw_edit_metrics(scenarios: Sequence[RegimeScenario]) -> dict[str, float]:
    observed_edit_count = 0
    raw_error = 0.0
    raw_edit_sum = 0.0
    baseline_sum = 0.0
    for scenario in scenarios:
        if scenario.baseline_state is None:
            raise ValueError("сценарий правок должен задавать baseline_state")
        for start, end in scenario.edit_segments:
            for position in range(start, end + 1):
                observation = scenario.observations[position]
                if observation.value is None:
                    continue
                raw = observation.value
                if raw is None:
                    continue
                truth = scenario.true_state[position]
                raw_error += (raw - truth) ** 2
                raw_edit_sum += raw
                baseline_sum += scenario.baseline_state
                observed_edit_count += 1
    if observed_edit_count == 0:
        raise ValueError("в сценариях правок нет наблюдаемых позиций")
    return {
        "edit_rmse": math.sqrt(raw_error / observed_edit_count),
        "edit_contrast_vs_baseline": (baseline_sum - raw_edit_sum) / observed_edit_count,
    }


def _config_recovery(
    scenarios: Sequence[RegimeScenario],
    method: str,
    *,
    window_size: int,
    window_step: int,
    shrinkage: float,
) -> dict[str, float]:
    log_q_squared: list[float] = []
    log_r_squared: list[float] = []
    for scenario in scenarios:
        _, schedule = _run_method(
            scenario,
            method,
            window_size=window_size,
            window_step=window_step,
            shrinkage=shrinkage,
        )
        for position, config in enumerate(schedule):
            log_q_squared.append(
                (
                    math.log(config.process_variance)
                    - math.log(scenario.true_process_variance[position])
                )
                ** 2
            )
            log_r_squared.append(
                (
                    math.log(config.observation_variance)
                    - math.log(scenario.true_observation_variance[position])
                )
                ** 2
            )
    return {
        "log_q_rmse": math.sqrt(sum(log_q_squared) / len(log_q_squared)),
        "log_r_rmse": math.sqrt(sum(log_r_squared) / len(log_r_squared)),
    }


def _config_dict(config: KalmanConfig) -> dict[str, object]:
    return asdict(config)


def run_experiment(
    *,
    seed: int = 0,
    documents_per_class: int = 40,
    regime_scenarios_count: int = 10,
    edit_scenarios_count: int = 12,
    window_size: int = WINDOW_SIZE,
    window_step: int = WINDOW_STEP,
    shrinkage: float = SHRINKAGE,
) -> dict[str, object]:
    if documents_per_class < 1:
        raise ValueError("documents_per_class должен быть не меньше 1")
    if regime_scenarios_count < 1:
        raise ValueError("regime_scenarios_count должен быть не меньше 1")
    if edit_scenarios_count < 1:
        raise ValueError("edit_scenarios_count должен быть не меньше 1")
    if window_size < 2:
        raise ValueError("window_size должен быть не меньше 2")
    if window_step < 1:
        raise ValueError("window_step должен быть не меньше 1")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage должен быть в интервале [0, 1]")

    rng = random.Random(seed)
    regime_scenarios = [
        make_regime_scenario(f"regime_{index}", rng) for index in range(regime_scenarios_count)
    ]
    edit_scenarios = [make_edit_scenario(rng) for _ in range(edit_scenarios_count)]
    human_documents = make_documents(rng, source="human", count=documents_per_class)
    ai_documents = make_documents(rng, source="ai", count=documents_per_class)
    edited_ai_documents = make_documents(
        rng,
        source="ai",
        count=documents_per_class,
        with_edits=True,
    )

    common = {
        "window_size": window_size,
        "window_step": window_step,
        "shrinkage": shrinkage,
    }
    methods: dict[str, object] = {}
    for method in METHODS:
        methods[method] = {
            "noise_rmse": _method_noise_metrics(
                regime_scenarios,
                method,
                **common,
            ),
            "edit_localization": _edit_metrics(
                edit_scenarios,
                method,
                **common,
            ),
            "human_false_alarms": _false_alarm_metrics(
                human_documents,
                method,
                **common,
            ),
            "document_auc": _document_auc(
                human_documents,
                ai_documents,
                edited_ai_documents,
                method=method,
                **common,
            ),
            "config_recovery": _config_recovery(
                regime_scenarios,
                method,
                **common,
            ),
        }

    return {
        "method_version": METHOD_VERSION,
        "disclaimer": DISCLAIMER,
        "seed": seed,
        "sizes": {
            "documents_per_class": documents_per_class,
            "regime_scenarios": regime_scenarios_count,
            "edit_scenarios": edit_scenarios_count,
        },
        "window": {
            "size": window_size,
            "step": window_step,
            "shrinkage": shrinkage,
            "min_observations": MIN_WINDOW_OBSERVATIONS,
        },
        "base_config": _config_dict(BASE_CONFIG),
        "grid": {
            "process_variance": list(PROCESS_VARIANCE_GRID),
            "observation_variance": list(OBSERVATION_VARIANCE_GRID),
            "regime_levels": [list(level) for level in REGIME_LEVELS],
        },
        "raw_baseline": {
            "noise_rmse": _raw_noise_metrics(regime_scenarios),
            "edit_localization": _raw_edit_metrics(edit_scenarios),
            "document_auc": _document_auc(
                human_documents,
                ai_documents,
                edited_ai_documents,
                method=None,
                **common,
            ),
        },
        "methods": methods,
    }


def _format_summary(report: dict[str, object]) -> str:
    lines = [
        f"Kalman adaptive-window experiment, seed={report['seed']}",
        "Синтетический бенчмарк; это не калибровка и не вердикт.",
        "",
    ]
    raw = report["raw_baseline"]
    assert isinstance(raw, dict)
    raw_noise = raw["noise_rmse"]
    raw_edit = raw["edit_localization"]
    raw_auc = raw["document_auc"]
    assert isinstance(raw_noise, dict) and isinstance(raw_edit, dict) and isinstance(raw_auc, dict)
    lines.append(
        "raw baseline: "
        f"RMSE all={raw_noise['all']:.4f} short={raw_noise['short']:.4f} "
        f"long={raw_noise['long']:.4f}; "
        f"edit_rmse={raw_edit['edit_rmse']:.4f} "
        f"edit_contrast={raw_edit['edit_contrast_vs_baseline']:.4f}"
    )
    metrics = report["methods"]
    assert isinstance(metrics, dict)
    for method, section in metrics.items():
        assert isinstance(section, dict)
        noise = section["noise_rmse"]
        edits = section["edit_localization"]
        false_alarms = section["human_false_alarms"]
        auc = section["document_auc"]
        recovery = section["config_recovery"]
        assert (
            isinstance(noise, dict)
            and isinstance(edits, dict)
            and isinstance(false_alarms, dict)
            and isinstance(auc, dict)
            and isinstance(recovery, dict)
        )
        all_noise = noise["all"]
        short_noise = noise["short"]
        assert isinstance(all_noise, dict) and isinstance(short_noise, dict)
        lines.extend(
            [
                "",
                f"[{method}]",
                (
                    "RMSE all: "
                    f"filtered={all_noise['filtered']:.4f} "
                    f"smoothed={all_noise['smoothed']:.4f}"
                ),
                (
                    "RMSE short: "
                    f"filtered={short_noise['filtered']:.4f} "
                    f"smoothed={short_noise['smoothed']:.4f}"
                ),
                (
                    "Edit: "
                    f"detection={edits['detection_rate']:.2f} "
                    f"fp_rate={edits['false_positive_rate']:.3f} "
                    f"edit_rmse(filtered)={edits['edit_rmse']['filtered']:.4f} "
                    f"edit_rmse(smoothed)={edits['edit_rmse']['smoothed']:.4f} "
                    f"contrast(filtered)={edits['edit_contrast_vs_baseline']['filtered']:.4f}"
                ),
                (
                    "Human false alarms: "
                    f"rate={false_alarms['rate_per_position']:.4f} "
                    f"points={false_alarms['change_points']}"
                ),
                (
                    "AUC: "
                    f"human_vs_ai={auc['human_vs_ai_smoothed']:.3f} "
                    f"human_vs_edited_ai={auc['human_vs_edited_ai_smoothed']:.3f}"
                ),
                (
                    "Config recovery: "
                    f"log_q_rmse={recovery['log_q_rmse']:.3f} "
                    f"log_r_rmse={recovery['log_r_rmse']:.3f}"
                ),
            ]
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--documents-per-class", type=int, default=40)
    parser.add_argument("--regime-scenarios", type=int, default=10)
    parser.add_argument("--edit-scenarios", type=int, default=12)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--window-step", type=int, default=WINDOW_STEP)
    parser.add_argument("--shrinkage", type=float, default=SHRINKAGE)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    report = run_experiment(
        seed=args.seed,
        documents_per_class=args.documents_per_class,
        regime_scenarios_count=args.regime_scenarios,
        edit_scenarios_count=args.edit_scenarios,
        window_size=args.window_size,
        window_step=args.window_step,
        shrinkage=args.shrinkage,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(_format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
