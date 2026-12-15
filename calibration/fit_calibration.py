"""Калибровка эмпирического индекса на признаках Ru-hard.

Вход — JSONL, полученный ``calibration/extract_features.py``. Основная модель:
``p = sigmoid(a * empirical_score + b)`` (Platt). Альтернатива — монотонная
изотоническая регрессия; выбор делается по Brier на validation, итог считается
один раз на test. Разбиение уже записано в признаках и сделано по группам
исходных текстов, поэтому производные варианты не утекают между выборками.

Скрипт не меняет основной CLI и формат отчёта: это исследовательский этап.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

CALIBRATION_SCHEMA_VERSION = 1
DISCLAIMER = (
    "Калибровка обучена на подвыборке Ru-hard-detection-dataset и применима "
    "прежде всего к похожим русскоязычным научным текстам и той же модели. "
    "Вероятность отражает частоту ИИ-метки в обучающем распределении, а не "
    "доказательство авторства; на других жанрах, языках и моделях возможен сдвиг."
)
SOURCE_ORDER = {"human": 0, "ai": 1, "ai+rew": 2}


@dataclass(frozen=True, slots=True)
class FeatureRecord:
    id: int
    genre: str
    source: str
    split: str
    label: int | None
    score: float
    generator: str | None
    paraphrasing_type: str | None
    model_name: str

    @property
    def group_key(self) -> tuple[str, int]:
        return (self.genre, self.id)


@dataclass(frozen=True, slots=True)
class PlattModel:
    coefficient: float
    intercept: float

    def predict(self, scores: Sequence[float]) -> np.ndarray:
        return np.asarray([_sigmoid(self.coefficient * score + self.intercept) for score in scores])


@dataclass(frozen=True, slots=True)
class IsotonicModel:
    x: tuple[float, ...]
    y: tuple[float, ...]

    def predict(self, scores: Sequence[float]) -> np.ndarray:
        return np.interp(np.asarray(scores, dtype=float), np.asarray(self.x), np.asarray(self.y))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def load_features(path: Path) -> tuple[FeatureRecord, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"файл признаков не найден: {path}")
    records: list[FeatureRecord] = []
    seen: set[tuple[int, str, str]] = set()
    model_names: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: повреждённый JSONL") from error
            source = str(item["source"])
            if source not in SOURCE_ORDER:
                raise ValueError(f"{path}:{line_number}: неизвестный source {source!r}")
            genre = str(item["genre"])
            record_id = int(item["id"])
            key = (genre, source, str(record_id))
            if key in seen:
                raise ValueError(f"{path}:{line_number}: дублирующаяся запись {key}")
            seen.add(key)
            split = item.get("split")
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"{path}:{line_number}: некорректный split {split!r}")
            score = item.get("empirical_score")
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                raise ValueError(f"{path}:{line_number}: нет empirical_score")
            score_float = float(score)
            if not math.isfinite(score_float) or not 0.0 <= score_float <= 1.0:
                raise ValueError(f"{path}:{line_number}: empirical_score вне [0, 1]")
            raw_label = item.get("label")
            label: int | None
            if source == "human":
                if raw_label not in (0, None):
                    raise ValueError(f"{path}:{line_number}: human должен иметь label=0")
                label = 0
            elif source == "ai":
                if raw_label != 1:
                    raise ValueError(f"{path}:{line_number}: ai должен иметь label=1")
                label = 1
            else:
                label = None
            model_name = str(item.get("model", {}).get("name", ""))
            if not model_name:
                raise ValueError(f"{path}:{line_number}: не указана модель")
            model_names.add(model_name)
            records.append(
                FeatureRecord(
                    id=record_id,
                    genre=genre,
                    source=source,
                    split=split,
                    label=label,
                    score=score_float,
                    generator=item.get("generator"),
                    paraphrasing_type=item.get("paraphrasing_type"),
                    model_name=model_name,
                )
            )
    if not records:
        raise ValueError(f"{path}: нет записей")
    if len(model_names) != 1:
        raise ValueError(f"{path}: признаки посчитаны разными моделями: {sorted(model_names)}")
    _validate_group_splits(records)
    return tuple(
        sorted(
            records,
            key=lambda record: (
                record.genre,
                record.id,
                SOURCE_ORDER.get(record.source, 9),
            ),
        )
    )


def _validate_group_splits(records: Sequence[FeatureRecord]) -> None:
    split_by_group: dict[tuple[str, int], str] = {}
    for record in records:
        previous = split_by_group.setdefault(record.group_key, record.split)
        if previous != record.split:
            raise ValueError(
                f"утечка: группа {record.group_key} встречается в {previous} и {record.split}"
            )


def _split_records(
    records: Sequence[FeatureRecord],
    split: str,
    *,
    sources: frozenset[str] = frozenset({"human", "ai"}),
) -> list[FeatureRecord]:
    return [record for record in records if record.split == split and record.source in sources]


def fit_platt(scores: Sequence[float], labels: Sequence[int]) -> PlattModel:
    x = np.asarray(scores, dtype=float).reshape(-1, 1)
    y = np.asarray(labels, dtype=int)
    if len(set(labels)) != 2:
        raise ValueError("для калибровки нужны оба класса")
    classifier = LogisticRegression(solver="lbfgs", alpha=1e-6, max_iter=1000)
    classifier.fit(x, y)
    return PlattModel(
        coefficient=float(classifier.coef_[0][0]),
        intercept=float(classifier.intercept_[0]),
    )


def fit_isotonic(scores: Sequence[float], labels: Sequence[int]) -> IsotonicModel:
    y = np.asarray(labels, dtype=int)
    if len(set(labels)) != 2:
        raise ValueError("для калибровки нужны оба класса")
    regressor = IsotonicRegression(
        increasing=True,
        out_of_bounds="clip",
        y_min=0.0,
        y_max=1.0,
    )
    regressor.fit(np.asarray(scores, dtype=float), y)
    return IsotonicModel(
        x=tuple(float(value) for value in regressor.X_thresholds_),
        y=tuple(float(value) for value in regressor.y_thresholds_),
    )


def reliability_bins(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p):
        raise ValueError("labels и probabilities разной длины")
    if len(y) == 0:
        raise ValueError("нет примеров для reliability")
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(n_bins):
        low = index / n_bins
        high = (index + 1) / n_bins
        upper_mask = p <= high if index == n_bins - 1 else p < high
        mask = (p >= low) & upper_mask
        count = int(mask.sum())
        if count == 0:
            continue
        mean_prediction = float(p[mask].mean())
        positive_rate = float(y[mask].mean())
        ece += (count / len(y)) * abs(mean_prediction - positive_rate)
        bins.append(
            {
                "lower": round(low, 4),
                "upper": round(high, 4),
                "count": count,
                "mean_probability": round(mean_prediction, 6),
                "positive_rate": round(positive_rate, 6),
            }
        )
    return {"ece": ece, "bins": bins}


def _bootstrap(
    labels: Sequence[int],
    probabilities: Sequence[float],
    raw_scores: Sequence[float],
    group_keys: Sequence[tuple[str, int]],
    *,
    seed: int,
    iterations: int,
) -> dict[str, Any]:
    if iterations < 0:
        raise ValueError("bootstrap iterations не может быть отрицательным")
    if iterations == 0:
        return {"iterations": 0}
    unique_groups = sorted(set(group_keys))
    if len(unique_groups) < 2:
        raise ValueError("для bootstrap нужно минимум две группы")
    indices_by_group: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, key in enumerate(group_keys):
        indices_by_group[key].append(index)
    rng = np.random.default_rng(seed)
    auc_values: list[float] = []
    brier_values: list[float] = []
    ece_values: list[float] = []
    for _ in range(iterations):
        sampled_groups = rng.choice(len(unique_groups), size=len(unique_groups), replace=True)
        indices = [
            index
            for group_index in sampled_groups
            for index in indices_by_group[unique_groups[int(group_index)]]
        ]
        y = np.asarray([labels[index] for index in indices], dtype=int)
        if len(set(y.tolist())) != 2:
            continue
        p = np.asarray([probabilities[index] for index in indices], dtype=float)
        scores = np.asarray([raw_scores[index] for index in indices], dtype=float)
        auc_values.append(float(roc_auc_score(y, scores)))
        brier_values.append(float(brier_score_loss(y, p)))
        ece_values.append(float(reliability_bins(y.tolist(), p.tolist())["ece"]))
    if not auc_values:
        raise ValueError("bootstrap не получил ни одного валидного сэмпла")

    def interval(values: list[float]) -> list[float]:
        return [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]

    return {
        "iterations": len(auc_values),
        "seed": seed,
        "roc_auc_ci95": interval(auc_values),
        "brier_ci95": interval(brier_values),
        "ece_ci95": interval(ece_values),
    }


def evaluate_predictions(
    labels: Sequence[int],
    scores: Sequence[float],
    probabilities: Sequence[float],
    *,
    group_keys: Sequence[tuple[str, int]] | None = None,
    bootstrap_seed: int | None = None,
    bootstrap_iterations: int = 0,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if not (len(y) == len(s) == len(p)):
        raise ValueError("длины labels, scores и probabilities не совпадают")
    if len(y) == 0 or len(set(y.tolist())) != 2:
        raise ValueError("для evaluation нужны оба класса")
    reliability = reliability_bins(y.tolist(), p.tolist())
    result: dict[str, Any] = {
        "n": len(y),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()),
        "roc_auc_raw_score": float(roc_auc_score(y, s)),
        "roc_auc_calibrated": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1.0 - 1e-15), labels=[0, 1])),
        "brier_raw_score_as_probability": float(brier_score_loss(y, s)),
        "ece": float(reliability["ece"]),
        "mean_probability": float(p.mean()),
        "reliability_bins": reliability["bins"],
    }
    if bootstrap_seed is not None and bootstrap_iterations > 0:
        if group_keys is None:
            raise ValueError("для bootstrap нужны group_keys")
        result["bootstrap"] = _bootstrap(
            y.tolist(),
            p.tolist(),
            s.tolist(),
            group_keys,
            seed=bootstrap_seed,
            iterations=bootstrap_iterations,
        )
    return result


def _robustness(
    test_records: Sequence[FeatureRecord],
    probabilities: Callable[[Sequence[float]], np.ndarray],
) -> dict[str, Any]:
    humans = [record for record in test_records if record.source == "human"]
    result: dict[str, Any] = {}
    if not humans:
        return result
    for source in ("ai", "ai+rew"):
        positives = [record for record in test_records if record.source == source]
        if not positives:
            continue
        selected = [*humans, *positives]
        labels = [0] * len(humans) + [1] * len(positives)
        scores = [record.score for record in selected]
        probs = probabilities(scores)
        metrics = evaluate_predictions(labels, scores, probs.tolist())
        human_probs = probs[: len(humans)]
        positive_probs = probs[len(humans) :]
        metrics["mean_probability_positives"] = (
            float(np.mean(positive_probs)) if len(positive_probs) else None
        )
        metrics["detection_rate_at_0.5"] = (
            float(np.mean(positive_probs >= 0.5)) if len(positive_probs) else None
        )
        metrics["human_false_positive_rate_at_0.5"] = (
            float(np.mean(human_probs >= 0.5)) if len(human_probs) else None
        )
        result[source] = metrics

        generators = sorted({record.generator for record in positives if record.generator})
        per_generator: dict[str, Any] = {}
        for generator in generators:
            group = [record for record in positives if record.generator == generator]
            selected_group = [*humans, *group]
            group_labels = [0] * len(humans) + [1] * len(group)
            group_scores = [record.score for record in selected_group]
            group_probs = probabilities(group_scores)
            generator_metrics = evaluate_predictions(
                group_labels,
                group_scores,
                group_probs.tolist(),
            )
            per_generator[str(generator)] = {
                "n_positive": len(group),
                "roc_auc_raw_score": generator_metrics["roc_auc_raw_score"],
                "brier": generator_metrics["brier"],
                "ece": generator_metrics["ece"],
                "mean_probability_positive": float(np.mean(group_probs[len(humans) :])),
            }
        if per_generator:
            result[f"{source}_by_generator"] = per_generator
    return result


def fit_and_evaluate(
    records: Sequence[FeatureRecord],
    *,
    seed: int = 0,
    bootstrap_iterations: int = 200,
) -> dict[str, Any]:
    _validate_group_splits(records)
    train = _split_records(records, "train")
    validation = _split_records(records, "validation")
    test = _split_records(records, "test")
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        if not part:
            raise ValueError(f"пустая выборка {name}")
        if len({record.label for record in part}) != 2:
            raise ValueError(f"в выборке {name} должны быть оба класса")

    train_scores = [record.score for record in train]
    train_labels = [int(record.label) for record in train]
    platt = fit_platt(train_scores, train_labels)
    isotonic = fit_isotonic(train_scores, train_labels)
    candidates: dict[str, Callable[[Sequence[float]], np.ndarray]] = {
        "platt": platt.predict,
        "isotonic": isotonic.predict,
    }

    validation_metrics: dict[str, Any] = {}
    validation_scores = [record.score for record in validation]
    validation_labels = [int(record.label) for record in validation]
    for name, predictor in candidates.items():
        validation_metrics[name] = evaluate_predictions(
            validation_labels,
            validation_scores,
            predictor(validation_scores).tolist(),
        )
    selected_name = min(
        validation_metrics,
        key=lambda name: (validation_metrics[name]["brier"], name != "platt"),
    )
    selected_predictor = candidates[selected_name]

    test_scores = [record.score for record in test]
    test_labels = [int(record.label) for record in test]
    test_probabilities = selected_predictor(test_scores)
    test_group_keys = [record.group_key for record in test]
    test_metrics = evaluate_predictions(
        test_labels,
        test_scores,
        test_probabilities.tolist(),
        group_keys=test_group_keys,
        bootstrap_seed=seed,
        bootstrap_iterations=bootstrap_iterations,
    )
    train_metrics = evaluate_predictions(
        train_labels,
        train_scores,
        selected_predictor(train_scores).tolist(),
    )

    def counts(part: Sequence[FeatureRecord]) -> dict[str, Any]:
        return {
            "records": len(part),
            "groups": len({record.group_key for record in part}),
            "human": sum(1 for record in part if record.source == "human"),
            "ai": sum(1 for record in part if record.source == "ai"),
        }

    all_records = list(records)
    models = sorted({record.model_name for record in all_records})
    genres = sorted({record.genre for record in all_records})
    calibration: dict[str, Any] = {
        "selected_method": selected_name,
        "selection_metric": "brier_validation",
        "platt": {
            "coefficient": platt.coefficient,
            "intercept": platt.intercept,
            "formula": "sigmoid(coefficient * empirical_score + intercept)",
        },
        "isotonic": {
            "x": list(isotonic.x),
            "y": list(isotonic.y),
            "prediction": "linear interpolation with clipping outside [min(x), max(x)]",
        },
    }
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "method_version": f"ru-hard-{selected_name}-v1",
        "disclaimer": DISCLAIMER,
        "dataset": {
            "name": "CoffeBank/Ru-hard-detection-dataset",
            "license": "MIT",
            "genres": genres,
            "cleaning": "markdown markers removed symmetrically",
            "target": "human=0, ai=1; ai+rew only for robustness diagnostics",
        },
        "model": {"name": models[0]} if len(models) == 1 else {"names": models},
        "split": {
            "seed": seed,
            "unit": "genre + original id",
            "train": counts(train),
            "validation": counts(validation),
            "test": counts(test),
        },
        "calibration": calibration,
        "metrics": {
            "train_selected": train_metrics,
            "validation_candidates": validation_metrics,
            "test_selected": test_metrics,
        },
        "robustness_test": _robustness(
            [record for record in records if record.split == "test"],
            selected_predictor,
        ),
    }


def _format_summary(artifact: dict[str, Any]) -> str:
    metrics = artifact["metrics"]
    test = metrics["test_selected"]
    bootstrap = test.get("bootstrap", {})
    lines = [
        f"Калибровка Ru-hard: {artifact['method_version']}",
        f"Модель: {artifact['model']}",
        f"Split: {json.dumps(artifact['split'], ensure_ascii=False)}",
        "Validation Brier: "
        + ", ".join(
            f"{name}={values['brier']:.4f}"
            for name, values in metrics["validation_candidates"].items()
        ),
        f"Test: AUC={test['roc_auc_raw_score']:.4f} "
        f"Brier={test['brier']:.4f} ECE={test['ece']:.4f} "
        f"mean_p={test['mean_probability']:.3f} base_rate={test['base_rate']:.3f}",
    ]
    if "roc_auc_ci95" in bootstrap:
        lines.append(
            "Test bootstrap 95% CI: "
            f"AUC={bootstrap['roc_auc_ci95']} Brier={bootstrap['brier_ci95']} "
            f"ECE={bootstrap['ece_ci95']}"
        )
    robustness = artifact.get("robustness_test", {})
    for key, value in robustness.items():
        if key.endswith("_by_generator") or not isinstance(value, dict):
            continue
        lines.append(
            f"Robustness {key}: AUC={value['roc_auc_raw_score']:.4f} "
            f"Brier={value['brier']:.4f} mean_p_pos={value.get('mean_probability_positives')}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("calibration/artifacts/ru-hard-calibration-v1.json"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    records = load_features(args.features)
    artifact = fit_and_evaluate(
        records,
        seed=args.seed,
        bootstrap_iterations=args.bootstrap,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if not args.quiet:
        print(_format_summary(artifact))
        print(f"Артефакт: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
