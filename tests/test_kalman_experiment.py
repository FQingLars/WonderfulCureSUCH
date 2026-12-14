from __future__ import annotations

import json
import math
import random

import pytest

from calibration.kalman_experiment import (
    DISCLAIMER,
    FIXED_CONFIG,
    make_documents,
    make_edit_scenario,
    make_observations,
    roc_auc,
    run_experiment,
    tune_config,
)
from wonderful_cure.domain.sequence import kalman_log_likelihood


def test_make_observations_marks_short_sentence_as_missing() -> None:
    observations = make_observations([0.5] * 8, random.Random(0), cycle_offset=0)

    assert observations[4].token_count == 6
    assert observations[4].value is None
    assert all(
        item.value is not None for position, item in enumerate(observations) if position != 4
    )
    assert all(item.value is None or 0.0 <= item.value <= 1.0 for item in observations)


def test_make_edit_scenario_has_known_edits_and_missing_possible() -> None:
    scenario = make_edit_scenario(random.Random(0), cycle_offset=0)

    assert scenario.baseline_state == pytest.approx(0.72)
    assert scenario.edit_segments == ((15, 17), (40, 41), (62, 64))
    for start, end in scenario.edit_segments:
        assert all(
            scenario.true_state[position] == pytest.approx(0.36)
            for position in range(start, end + 1)
        )
    assert scenario.observations[4].value is None


def test_tune_config_never_worsens_marginal_likelihood() -> None:
    rng = random.Random(3)
    observations = make_observations([0.4] * 30, rng)
    base = FIXED_CONFIG

    tuned = tune_config(observations, base)

    assert (
        kalman_log_likelihood(observations, tuned)
        >= kalman_log_likelihood(observations, base) - 1e-12
    )


def test_roc_auc_perfect_reversed_and_ties() -> None:
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert roc_auc([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) == pytest.approx(0.875)


def test_roc_auc_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        roc_auc([0, 1], [0.5])
    with pytest.raises(ValueError, match="both classes"):
        roc_auc([0, 0], [0.5, 0.6])


def test_make_documents_rejects_unknown_source() -> None:
    with pytest.raises(ValueError, match="источник"):
        make_documents(random.Random(0), source="unknown", count=1)


def test_run_experiment_is_deterministic_and_json_friendly() -> None:
    kwargs = {
        "seed": 7,
        "documents_per_class": 4,
        "noise_scenarios_per_class": 1,
        "edit_scenarios_count": 2,
    }
    first = run_experiment(**kwargs)
    second = run_experiment(**kwargs)

    assert first == second
    assert first["method_version"] == "kalman-signal-noise-experiment-v1"
    assert first["disclaimer"] == DISCLAIMER
    for variant in ("fixed", "tuned"):
        section = first[variant]
        assert isinstance(section, dict)
        noise = section["noise_suppression"]
        assert isinstance(noise, dict)
        all_observed = noise["observed_all"]
        assert isinstance(all_observed, dict)
        assert all(
            isinstance(value, float) and math.isfinite(value) for value in all_observed.values()
        )
        edits = section["edit_localization"]
        assert isinstance(edits, dict)
        assert 0.0 <= float(edits["detection_rate"]) <= 1.0
        assert 0.0 <= float(edits["false_positive_rate"]) <= 1.0
        auc = section["document_auc"]
        assert isinstance(auc, dict)
        for comparison in auc.values():
            assert isinstance(comparison, dict)
            assert all(0.0 <= float(value) <= 1.0 for value in comparison.values())

    encoded = json.dumps(first, ensure_ascii=False, allow_nan=False)
    assert "kalman-signal-noise-experiment-v1" in encoded


def test_run_experiment_rejects_non_positive_sizes() -> None:
    with pytest.raises(ValueError, match="documents_per_class"):
        run_experiment(documents_per_class=0)
    with pytest.raises(ValueError, match="noise_scenarios_per_class"):
        run_experiment(noise_scenarios_per_class=0)
    with pytest.raises(ValueError, match="edit_scenarios_count"):
        run_experiment(edit_scenarios_count=0)
