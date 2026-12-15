from __future__ import annotations

import json
import math
import random
from dataclasses import replace

import pytest

from calibration.kalman_adaptive_experiment import (
    BASE_CONFIG,
    DISCLAIMER,
    METHODS,
    _correlation_config,
    _run_method,
    _schedule_from_windows,
    _shrink_config,
    _window_schedule,
    _windows,
    make_documents,
    make_edit_scenario,
    make_regime_scenario,
    roc_auc,
    run_experiment,
)
from wonderful_cure.domain.sequence import SequenceObservation


def test_windows_cover_overlaps_and_tail() -> None:
    assert _windows(10, 4, 3) == [(0, 4), (3, 7), (6, 10)]
    assert _windows(11, 4, 3) == [(0, 4), (3, 7), (6, 10), (7, 11)]
    assert _windows(3, 4, 3) == [(0, 3)]


def test_windows_reject_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="window_size"):
        _windows(10, 1, 1)
    with pytest.raises(ValueError, match="window_step"):
        _windows(10, 4, 0)


def test_edit_scenario_contains_known_segments() -> None:
    scenario = make_edit_scenario(random.Random(0))

    assert scenario.baseline_state == pytest.approx(0.72)
    assert scenario.edit_segments == ((15, 17), (40, 41), (62, 64))
    for start, end in scenario.edit_segments:
        assert all(
            scenario.true_state[position] == pytest.approx(0.36)
            for position in range(start, end + 1)
        )
    assert all(
        observation.value is None
        for observation in scenario.observations
        if observation.token_count < 8
    )


def test_documents_reject_unknown_source() -> None:
    with pytest.raises(ValueError, match="источник"):
        make_documents(random.Random(0), source="unknown", count=1)


def test_shrinkage_moves_estimates_geometrically_towards_prior() -> None:
    prior = BASE_CONFIG
    local = replace(prior, process_variance=1e-3, observation_variance=0.001)
    assert _shrink_config(prior, prior, 0.5).process_variance == pytest.approx(
        prior.process_variance
    )
    assert _shrink_config(prior, prior, 1.0) == prior

    shrunk = _shrink_config(local, prior, 0.5)
    assert shrunk.process_variance == pytest.approx(math.sqrt(prior.process_variance * 1e-3))
    assert shrunk.observation_variance == pytest.approx(
        math.sqrt(prior.observation_variance * 0.001)
    )

    with pytest.raises(ValueError, match="shrinkage"):
        _shrink_config(prior, prior, 1.5)


def test_correlation_schedule_is_not_always_prior() -> None:
    rng = random.Random(2)
    scenario = make_regime_scenario("regime", rng)

    schedule = _window_schedule(
        scenario.observations,
        BASE_CONFIG,
        _correlation_config,
        alpha=0.0,
        window_size=24,
        window_step=6,
    )

    assert len(schedule) == len(scenario.observations)
    pairs = {(config.process_variance, config.observation_variance) for config in schedule}
    assert len(pairs) > 1
    assert all(
        config.process_variance > 0.0 and config.observation_variance > 0.0 for config in schedule
    )


def test_correlation_estimator_rejects_short_sequence_with_prior() -> None:
    observations = tuple(
        SequenceObservation(index=index, value=0.5, token_count=32) for index in range(3)
    )

    assert _correlation_config(observations, BASE_CONFIG) == BASE_CONFIG


def test_schedule_from_windows_averages_and_fills_gaps() -> None:
    first = replace(BASE_CONFIG, process_variance=1e-4, observation_variance=0.01)
    second = replace(BASE_CONFIG, process_variance=1e-2, observation_variance=0.04)

    schedule = _schedule_from_windows(
        4,
        BASE_CONFIG,
        [(0, 2, first), (1, 3, second)],
    )

    assert len(schedule) == 4
    assert schedule[0].process_variance == pytest.approx(1e-4)
    assert schedule[1].process_variance == pytest.approx(math.sqrt(1e-4 * 1e-2))
    assert schedule[2].process_variance == pytest.approx(1e-2)
    assert schedule[3] == BASE_CONFIG


@pytest.mark.parametrize("method", METHODS)
def test_each_method_returns_a_valid_schedule(method: str) -> None:
    scenario = make_edit_scenario(random.Random(3))

    result, schedule = _run_method(scenario, method, window_size=12, window_step=4)

    assert len(schedule) == len(scenario.observations)
    assert len(result.filtered_mean) == len(scenario.observations)
    assert all(
        config.process_variance > 0.0 and config.observation_variance > 0.0 for config in schedule
    )


def test_run_experiment_is_deterministic_and_json_friendly() -> None:
    kwargs = {
        "seed": 5,
        "documents_per_class": 2,
        "regime_scenarios_count": 1,
        "edit_scenarios_count": 1,
        "window_size": 12,
        "window_step": 4,
    }
    first = run_experiment(**kwargs)
    second = run_experiment(**kwargs)

    assert first == second
    assert first["method_version"] == "kalman-adaptive-window-experiment-v1"
    assert first["disclaimer"] == DISCLAIMER
    assert set(first["methods"]) == set(METHODS)

    for section in first["methods"].values():
        assert isinstance(section, dict)
        noise = section["noise_rmse"]
        assert isinstance(noise, dict)
        for bucket in ("all", "short", "long"):
            values = noise[bucket]
            assert isinstance(values, dict)
            assert all(
                isinstance(value, float) and math.isfinite(value) for value in values.values()
            )
        auc = section["document_auc"]
        assert isinstance(auc, dict)
        assert all(0.0 <= float(value) <= 1.0 for value in auc.values())

    encoded = json.dumps(first, ensure_ascii=False, allow_nan=False)
    assert "kalman-adaptive-window-experiment-v1" in encoded


def test_run_experiment_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="documents_per_class"):
        run_experiment(documents_per_class=0)
    with pytest.raises(ValueError, match="regime_scenarios_count"):
        run_experiment(regime_scenarios_count=0)
    with pytest.raises(ValueError, match="edit_scenarios_count"):
        run_experiment(edit_scenarios_count=0)
    with pytest.raises(ValueError, match="window_size"):
        run_experiment(window_size=1)
    with pytest.raises(ValueError, match="window_step"):
        run_experiment(window_step=0)
    with pytest.raises(ValueError, match="shrinkage"):
        run_experiment(shrinkage=1.5)


def test_roc_auc_matches_existing_convention() -> None:
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
