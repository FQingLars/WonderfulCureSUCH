"""Synthetic experiment for sentence-level Kalman signal/noise separation.

Run from the repository root:

    uv run python calibration/kalman_experiment.py --seed 0 \
        --json-out reports/kalman-experiment.json

The experiment never uses a language model and never touches the main
pipeline.  It compares raw sentence scores, forward Kalman estimates, offline
RTS smoothed estimates and innovation-based change-point flags on a
reproducible synthetic benchmark: noisy human/AI sequences, AI sequences with
small human-like edits, and document-level AUC.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from wonderful_cure.domain.sequence import (
    KalmanConfig,
    KalmanResult,
    SequenceObservation,
    kalman_log_likelihood,
    run_kalman_filter,
)

METHOD_VERSION = "kalman-signal-noise-experiment-v1"
DISCLAIMER = (
    "Эксперимент по разделению сигнала и шума в последовательностях оценок "
    "предложений. Это не калиброванная вероятность и не вердикт авторства; "
    "синтетические данные не заменяют проверку на размеченном корпусе."
)

TOKEN_CYCLE = (8, 12, 24, 40, 6, 16, 32, 10)
MIN_OBSERVED_TOKENS = 8
SHORT_TOKENS_MAX = 16
LONG_TOKENS_MIN = 32
BASE_NOISE_SD = 0.08
REFERENCE_TOKENS = 32

FIXED_CONFIG = KalmanConfig(
    process_variance=0.002,
    observation_variance=BASE_NOISE_SD * BASE_NOISE_SD,
    reference_tokens=REFERENCE_TOKENS,
    persistence=1.0,
    initial_mean=0.5,
    initial_variance=0.10,
    change_threshold=2.0,
)
PROCESS_VARIANCE_GRID = (1e-4, 5e-4, 2e-3, 1e-2, 5e-2)
OBSERVATION_VARIANCE_GRID = (0.0025, 0.005, 0.01, 0.02, 0.04)


@dataclass(frozen=True, slots=True)
class SequenceScenario:
    name: str
    true_state: tuple[float, ...]
    observations: tuple[SequenceObservation, ...]
    edit_segments: tuple[tuple[int, int], ...] = ()
    baseline_state: float | None = None


@dataclass(frozen=True, slots=True)
class _NoiseSample:
    truth: float
    raw: float | None
    filtered: float
    smoothed: float
    token_count: int


def _token_count(position: int, cycle_offset: int = 0) -> int:
    return TOKEN_CYCLE[(position + cycle_offset) % len(TOKEN_CYCLE)]


def make_observations(
    true_state: Sequence[float],
    rng: random.Random,
    *,
    cycle_offset: int = 0,
    noise_sd: float = BASE_NOISE_SD,
) -> tuple[SequenceObservation, ...]:
    """Turn a latent trajectory into noisy observations.

    Sentences shorter than ``MIN_OBSERVED_TOKENS`` produce a missing
    observation.  Noise amplitude grows for short sentences, mirroring the
    token-count-dependent measurement variance of the Kalman model.
    """

    observations: list[SequenceObservation] = []
    for position, state in enumerate(true_state):
        tokens = _token_count(position, cycle_offset)
        if tokens < MIN_OBSERVED_TOKENS:
            value: float | None = None
        else:
            sd = noise_sd * math.sqrt(REFERENCE_TOKENS / tokens)
            value = min(1.0, max(0.0, state + rng.gauss(0.0, sd)))
        observations.append(
            SequenceObservation(
                index=position,
                value=value,
                token_count=tokens,
            )
        )
    return tuple(observations)


def make_edit_scenario(
    rng: random.Random,
    *,
    cycle_offset: int | None = None,
) -> SequenceScenario:
    """AI text with small human-like edits at known positions."""

    length = 80
    baseline = 0.72
    edit_state = 0.36
    edit_segments = ((15, 17), (40, 41), (62, 64))
    true_state = [baseline] * length
    for start, end in edit_segments:
        for position in range(start, end + 1):
            true_state[position] = edit_state
    offset = rng.randrange(len(TOKEN_CYCLE)) if cycle_offset is None else cycle_offset
    observations = make_observations(true_state, rng, cycle_offset=offset)
    return SequenceScenario(
        name="ai_with_small_edits",
        true_state=tuple(true_state),
        observations=observations,
        edit_segments=edit_segments,
        baseline_state=baseline,
    )


def make_clean_scenario(
    name: str,
    state: float,
    rng: random.Random,
    *,
    length: int = 80,
    cycle_offset: int | None = None,
) -> SequenceScenario:
    true_state = (state,) * length
    offset = rng.randrange(len(TOKEN_CYCLE)) if cycle_offset is None else cycle_offset
    observations = make_observations(true_state, rng, cycle_offset=offset)
    return SequenceScenario(
        name=name,
        true_state=true_state,
        observations=observations,
        baseline_state=state,
    )


def make_documents(
    rng: random.Random,
    *,
    source: str,
    count: int,
    length: int = 40,
    with_edits: bool = False,
) -> list[tuple[SequenceObservation, ...]]:
    """Generate synthetic documents with overlapping human/AI baselines."""

    documents: list[tuple[SequenceObservation, ...]] = []
    for _ in range(count):
        if source == "human":
            baseline = rng.uniform(0.18, 0.55)
        elif source == "ai":
            baseline = rng.uniform(0.42, 0.82)
        else:
            raise ValueError(f"неизвестный источник документов: {source!r}")
        true_state = [baseline] * length
        if with_edits:
            edit_state = max(0.12, baseline - 0.30)
            for start, end in ((8, 9), (25, 27)):
                for position in range(start, end + 1):
                    true_state[position] = edit_state
        offset = rng.randrange(len(TOKEN_CYCLE))
        documents.append(
            make_observations(true_state, rng, cycle_offset=offset),
        )
    return documents


def tune_config(
    observations: Sequence[SequenceObservation],
    base_config: KalmanConfig,
    *,
    process_variances: Sequence[float] = PROCESS_VARIANCE_GRID,
    observation_variances: Sequence[float] = OBSERVATION_VARIANCE_GRID,
) -> KalmanConfig:
    """Pick process/observation variances by maximum marginal likelihood."""

    best_config = base_config
    best_log_likelihood = kalman_log_likelihood(observations, base_config)
    for process_variance in process_variances:
        for observation_variance in observation_variances:
            candidate = replace(
                base_config,
                process_variance=process_variance,
                observation_variance=observation_variance,
            )
            log_likelihood = kalman_log_likelihood(observations, candidate)
            if log_likelihood > best_log_likelihood:
                best_config = candidate
                best_log_likelihood = log_likelihood
    return best_config


def _resolve_config(
    observations: Sequence[SequenceObservation],
    base_config: KalmanConfig,
    *,
    tuned: bool,
) -> KalmanConfig:
    return tune_config(observations, base_config) if tuned else base_config


def _observed_positions(observations: Sequence[SequenceObservation]) -> list[int]:
    return [position for position, item in enumerate(observations) if item.value is not None]


def _rmse(estimates: Sequence[float], truth: Sequence[float]) -> float:
    if not estimates:
        return math.nan
    if len(estimates) != len(truth):
        raise ValueError("длины оценок и истины должны совпадать")
    squared = sum(
        (estimate - actual) ** 2 for estimate, actual in zip(estimates, truth, strict=True)
    )
    return math.sqrt(squared / len(estimates))


def _evaluate_noise_suppression(
    scenarios: Sequence[SequenceScenario],
    base_config: KalmanConfig,
    *,
    tuned: bool,
) -> dict[str, object]:
    observed: list[_NoiseSample] = []
    all_positions: list[_NoiseSample] = []
    for scenario in scenarios:
        config = _resolve_config(scenario.observations, base_config, tuned=tuned)
        result = run_kalman_filter(scenario.observations, config)
        for position, (observation, truth) in enumerate(
            zip(scenario.observations, scenario.true_state, strict=True)
        ):
            sample = _NoiseSample(
                truth=truth,
                raw=observation.value,
                filtered=result.filtered_mean[position],
                smoothed=result.smoothed_mean[position],
                token_count=observation.token_count,
            )
            all_positions.append(sample)
            if observation.value is not None:
                observed.append(sample)

    def observed_rmse(samples: Sequence[_NoiseSample]) -> dict[str, float]:
        return {
            "raw": _rmse(
                [sample.raw for sample in samples if sample.raw is not None],
                [sample.truth for sample in samples if sample.raw is not None],
            ),
            "filtered": _rmse(
                [sample.filtered for sample in samples],
                [sample.truth for sample in samples],
            ),
            "smoothed": _rmse(
                [sample.smoothed for sample in samples],
                [sample.truth for sample in samples],
            ),
        }

    short = [sample for sample in observed if sample.token_count <= SHORT_TOKENS_MAX]
    long = [sample for sample in observed if sample.token_count >= LONG_TOKENS_MIN]
    return {
        "observed_all": observed_rmse(observed),
        "observed_short": {
            "tokens_lte": SHORT_TOKENS_MAX,
            **observed_rmse(short),
        },
        "observed_long": {
            "tokens_gte": LONG_TOKENS_MIN,
            **observed_rmse(long),
        },
        "all_positions": {
            "filtered": _rmse(
                [sample.filtered for sample in all_positions],
                [sample.truth for sample in all_positions],
            ),
            "smoothed": _rmse(
                [sample.smoothed for sample in all_positions],
                [sample.truth for sample in all_positions],
            ),
        },
        "observed_count": {
            "all": len(observed),
            "short": len(short),
            "long": len(long),
        },
    }


def _evaluate_edit_localization(
    scenarios: Sequence[SequenceScenario],
    base_config: KalmanConfig,
    *,
    tuned: bool,
) -> dict[str, object]:
    if not scenarios:
        raise ValueError("нужен хотя бы один сценарий правок")
    total_positions = 0
    total_change_points = 0
    false_positives = 0
    total_segments = 0
    detected_segments = 0
    raw_error_sum = 0.0
    filtered_error_sum = 0.0
    smoothed_error_sum = 0.0
    observed_edit_count = 0
    raw_edit_sum = 0.0
    filtered_edit_sum = 0.0
    smoothed_edit_sum = 0.0
    baseline_sum = 0.0
    tuned_process: list[float] = []
    tuned_observation: list[float] = []

    for scenario in scenarios:
        config = _resolve_config(scenario.observations, base_config, tuned=tuned)
        if tuned:
            tuned_process.append(config.process_variance)
            tuned_observation.append(config.observation_variance)
        result = run_kalman_filter(scenario.observations, config)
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

        baseline = scenario.baseline_state
        if baseline is None:
            raise ValueError("сценарий правок должен задавать baseline_state")
        for start, end in scenario.edit_segments:
            for position in range(start, end + 1):
                observation = scenario.observations[position]
                if observation.value is None:
                    continue
                truth = scenario.true_state[position]
                raw = observation.value
                filtered = result.filtered_mean[position]
                smoothed = result.smoothed_mean[position]
                raw_error_sum += (raw - truth) ** 2
                filtered_error_sum += (filtered - truth) ** 2
                smoothed_error_sum += (smoothed - truth) ** 2
                raw_edit_sum += raw
                filtered_edit_sum += filtered
                smoothed_edit_sum += smoothed
                baseline_sum += baseline
                observed_edit_count += 1

    if observed_edit_count == 0:
        raise ValueError("в сценариях правок нет наблюдаемых позиций")
    result_dict: dict[str, object] = {
        "scenarios": len(scenarios),
        "segments": total_segments,
        "change_points": total_change_points,
        "detection_rate": detected_segments / total_segments,
        "false_positives": false_positives,
        "false_positive_rate": false_positives / total_positions,
        "edit_rmse": {
            "raw": math.sqrt(raw_error_sum / observed_edit_count),
            "filtered": math.sqrt(filtered_error_sum / observed_edit_count),
            "smoothed": math.sqrt(smoothed_error_sum / observed_edit_count),
        },
        "edit_contrast_vs_baseline": {
            "raw": (baseline_sum - raw_edit_sum) / observed_edit_count,
            "filtered": (baseline_sum - filtered_edit_sum) / observed_edit_count,
            "smoothed": (baseline_sum - smoothed_edit_sum) / observed_edit_count,
        },
    }
    if tuned:
        result_dict["tuned_config_range"] = {
            "process_variance": [min(tuned_process), max(tuned_process)],
            "observation_variance": [min(tuned_observation), max(tuned_observation)],
        }
    return result_dict


def _evaluate_false_alarms(
    documents: Sequence[tuple[SequenceObservation, ...]],
    base_config: KalmanConfig,
    *,
    tuned: bool,
) -> dict[str, object]:
    total_positions = 0
    total_observed = 0
    total_change_points = 0
    for document in documents:
        config = _resolve_config(document, base_config, tuned=tuned)
        result = run_kalman_filter(document, config)
        total_positions += len(document)
        total_observed += len(_observed_positions(document))
        total_change_points += len(result.change_points)
    return {
        "documents": len(documents),
        "positions": total_positions,
        "observed_positions": total_observed,
        "change_points": total_change_points,
        "rate_per_position": total_change_points / total_positions if total_positions else 0.0,
        "rate_per_observed": (total_change_points / total_observed if total_observed else 0.0),
    }


def _raw_document_score(observations: Sequence[SequenceObservation]) -> float:
    values = [item.value for item in observations if item.value is not None]
    if not values:
        return 0.5
    return sum(values) / len(values)


def _estimated_document_score(
    observations: Sequence[SequenceObservation],
    result: KalmanResult,
    attribute: str,
) -> float:
    positions = _observed_positions(observations)
    if not positions:
        return 0.5
    values: tuple[float, ...] = getattr(result, attribute)
    return sum(values[position] for position in positions) / len(positions)


def _document_scores(
    documents: Sequence[tuple[SequenceObservation, ...]],
    base_config: KalmanConfig,
    *,
    tuned: bool,
) -> dict[str, list[float]]:
    raw: list[float] = []
    filtered: list[float] = []
    smoothed: list[float] = []
    for document in documents:
        config = _resolve_config(document, base_config, tuned=tuned)
        result = run_kalman_filter(document, config)
        raw.append(_raw_document_score(document))
        filtered.append(_estimated_document_score(document, result, "filtered_mean"))
        smoothed.append(_estimated_document_score(document, result, "smoothed_mean"))
    return {"raw": raw, "filtered": filtered, "smoothed": smoothed}


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Rank-based ROC-AUC with average ties (no sklearn dependency)."""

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


def _auc_block(
    human_documents: Sequence[tuple[SequenceObservation, ...]],
    ai_documents: Sequence[tuple[SequenceObservation, ...]],
    edited_ai_documents: Sequence[tuple[SequenceObservation, ...]],
    base_config: KalmanConfig,
    *,
    tuned: bool,
) -> dict[str, object]:
    human_scores = _document_scores(human_documents, base_config, tuned=tuned)
    ai_scores = _document_scores(ai_documents, base_config, tuned=tuned)
    edited_scores = _document_scores(edited_ai_documents, base_config, tuned=tuned)
    human_labels = [0] * len(human_documents)
    ai_labels = [1] * len(ai_documents)
    edited_labels = [1] * len(edited_ai_documents)

    def compare(other: dict[str, list[float]], other_labels: list[int]) -> dict[str, float]:
        return {
            method: roc_auc(human_labels + other_labels, human_scores[method] + other[method])
            for method in ("raw", "filtered", "smoothed")
        }

    return {
        "human_vs_ai": compare(ai_scores, ai_labels),
        "human_vs_edited_ai": compare(edited_scores, edited_labels),
    }


def _threshold_sweep(
    edit_scenarios: Sequence[SequenceScenario],
    human_documents: Sequence[tuple[SequenceObservation, ...]],
) -> dict[str, object]:
    sweep: dict[str, object] = {}
    for threshold in (1.5, 2.0, 2.5, 3.0):
        config = replace(FIXED_CONFIG, change_threshold=threshold)
        edits = _evaluate_edit_localization(edit_scenarios, config, tuned=False)
        false_alarms = _evaluate_false_alarms(human_documents, config, tuned=False)
        sweep[f"{threshold:.1f}"] = {
            "detection_rate": edits["detection_rate"],
            "edit_false_positive_rate": edits["false_positive_rate"],
            "human_false_alarm_rate": false_alarms["rate_per_position"],
        }
    return sweep


def _config_dict(config: KalmanConfig) -> dict[str, object]:
    return asdict(config)


def run_experiment(
    *,
    seed: int = 0,
    documents_per_class: int = 60,
    noise_scenarios_per_class: int = 10,
    edit_scenarios_count: int = 20,
) -> dict[str, object]:
    if documents_per_class < 1:
        raise ValueError("documents_per_class должен быть не меньше 1")
    if noise_scenarios_per_class < 1:
        raise ValueError("noise_scenarios_per_class должен быть не меньше 1")
    if edit_scenarios_count < 1:
        raise ValueError("edit_scenarios_count должен быть не меньше 1")

    rng = random.Random(seed)
    clean_scenarios: list[SequenceScenario] = []
    for index in range(noise_scenarios_per_class):
        clean_scenarios.append(make_clean_scenario(f"human_clean_{index}", 0.25, rng))
        clean_scenarios.append(make_clean_scenario(f"ai_clean_{index}", 0.72, rng))
    edit_scenarios = [make_edit_scenario(rng) for _ in range(edit_scenarios_count)]

    human_documents = make_documents(rng, source="human", count=documents_per_class)
    ai_documents = make_documents(rng, source="ai", count=documents_per_class)
    edited_ai_documents = make_documents(
        rng,
        source="ai",
        count=documents_per_class,
        with_edits=True,
    )

    fixed_section: dict[str, object] = {
        "noise_suppression": _evaluate_noise_suppression(
            clean_scenarios, FIXED_CONFIG, tuned=False
        ),
        "edit_localization": _evaluate_edit_localization(edit_scenarios, FIXED_CONFIG, tuned=False),
        "human_false_alarms": _evaluate_false_alarms(human_documents, FIXED_CONFIG, tuned=False),
        "document_auc": _auc_block(
            human_documents,
            ai_documents,
            edited_ai_documents,
            FIXED_CONFIG,
            tuned=False,
        ),
    }
    tuned_section: dict[str, object] = {
        "noise_suppression": _evaluate_noise_suppression(clean_scenarios, FIXED_CONFIG, tuned=True),
        "edit_localization": _evaluate_edit_localization(edit_scenarios, FIXED_CONFIG, tuned=True),
        "human_false_alarms": _evaluate_false_alarms(human_documents, FIXED_CONFIG, tuned=True),
        "document_auc": _auc_block(
            human_documents,
            ai_documents,
            edited_ai_documents,
            FIXED_CONFIG,
            tuned=True,
        ),
    }

    return {
        "method_version": METHOD_VERSION,
        "disclaimer": DISCLAIMER,
        "seed": seed,
        "documents_per_class": documents_per_class,
        "noise_scenarios_per_class": noise_scenarios_per_class,
        "edit_scenarios": edit_scenarios_count,
        "fixed_config": _config_dict(FIXED_CONFIG),
        "tuning_grid": {
            "process_variance": list(PROCESS_VARIANCE_GRID),
            "observation_variance": list(OBSERVATION_VARIANCE_GRID),
        },
        "fixed": fixed_section,
        "tuned": tuned_section,
        "threshold_sweep_fixed": _threshold_sweep(edit_scenarios, human_documents),
    }


def _format_summary(report: dict[str, object]) -> str:
    lines = [
        f"Kalman signal/noise experiment, seed={report['seed']}",
        "Синтетический бенчмарк; это не калибровка и не вердикт.",
    ]
    for variant in ("fixed", "tuned"):
        section = report[variant]
        if not isinstance(section, dict):
            continue
        noise = section["noise_suppression"]
        assert isinstance(noise, dict)
        all_obs = noise["observed_all"]
        short = noise["observed_short"]
        long = noise["observed_long"]
        assert isinstance(all_obs, dict) and isinstance(short, dict) and isinstance(long, dict)
        edits = section["edit_localization"]
        false_alarms = section["human_false_alarms"]
        auc = section["document_auc"]
        assert isinstance(edits, dict) and isinstance(false_alarms, dict) and isinstance(auc, dict)
        lines.extend(
            [
                "",
                f"[{variant}]",
                (
                    "RMSE all observed: "
                    f"raw={all_obs['raw']:.4f} filtered={all_obs['filtered']:.4f} "
                    f"smoothed={all_obs['smoothed']:.4f}"
                ),
                (
                    "RMSE short observed: "
                    f"raw={short['raw']:.4f} filtered={short['filtered']:.4f} "
                    f"smoothed={short['smoothed']:.4f}"
                ),
                (
                    "RMSE long observed: "
                    f"raw={long['raw']:.4f} filtered={long['filtered']:.4f} "
                    f"smoothed={long['smoothed']:.4f}"
                ),
                (
                    "Edit localization: "
                    f"scenarios={edits['scenarios']} "
                    f"detection={edits['detection_rate']:.2f} "
                    f"false_positive_rate={edits['false_positive_rate']:.3f} "
                    f"change_points={edits['change_points']}"
                ),
                (
                    "Human false alarms: "
                    f"rate_per_position={false_alarms['rate_per_position']:.4f} "
                    f"change_points={false_alarms['change_points']}"
                ),
            ]
        )
        for comparison in ("human_vs_ai", "human_vs_edited_ai"):
            values = auc[comparison]
            assert isinstance(values, dict)
            lines.append(
                f"AUC {comparison}: "
                f"raw={values['raw']:.3f} filtered={values['filtered']:.3f} "
                f"smoothed={values['smoothed']:.3f}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--documents-per-class", type=int, default=60)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    report = run_experiment(seed=args.seed, documents_per_class=args.documents_per_class)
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
