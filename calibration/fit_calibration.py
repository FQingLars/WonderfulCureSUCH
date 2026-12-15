"""Калибровка эмпирического индекса на признаках Ru-hard.

Вход — JSONL, полученный ``calibration/extract_features.py``. Калибровка
строится отдельно для двух целей:

* ``human_vs_ai`` — человек против сгенерированного ИИ-текста;
* ``human_vs_any_ai`` — человек против любого ИИ-участия (генерация или
  перефразирование).

Метод (Platt или монотонная изотоническая регрессия) выбирается по групповой
k-fold кросс-валидации: все варианты одного исходного ``id`` всегда лежат в
одном фолде. После выбора обе модели переобучаются на всех группах, а внешние
жанры проверяются отдельно и в обучение не попадают. Скрипт не меняет основной
CLI: он готовит JSON-артефакты для ``--calibration``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from wonderful_cure.domain.calibration import (
    CALIBRATION_SCHEMA_VERSION,
    TARGET_HUMAN_VS_AI,
    TARGET_HUMAN_VS_ANY_AI,
    TARGET_LABELS,
    IsotonicParameters,
    PlattParameters,
)

DISCLAIMER = (
    "Калибровка обучена на подвыборке Ru-hard-detection-dataset и применима "
    "прежде всего к похожим русскоязычным научным текстам и той же модели. "
    "Вероятность отражает частоту ИИ-метки в обучающем распределении, а не "
    "доказательство авторства; на других жанрах, языках и моделях возможен сдвиг."
)
SOURCE_ORDER = {"human": 0, "ai": 1, "ai+rew": 2}
OUTPUT_FILES = {
    TARGET_HUMAN_VS_AI: "ru-hard-human-vs-ai.json",
    TARGET_HUMAN_VS_ANY_AI: "ru-hard-human-vs-any-ai.json",
}


@dataclass(frozen=True, slots=True)
class TargetSpec:
    key: str
    positive_sources: frozenset[str]


TARGET_SPECS: dict[str, TargetSpec] = {
    TARGET_HUMAN_VS_AI: TargetSpec(
        key=TARGET_HUMAN_VS_AI,
        positive_sources=frozenset({"ai"}),
    ),
    TARGET_HUMAN_VS_ANY_AI: TargetSpec(
        key=TARGET_HUMAN_VS_ANY_AI,
        positive_sources=frozenset({"ai", "ai+rew"}),
    ),
}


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


def fit_platt(scores: Sequence[float], labels: Sequence[int]) -> PlattParameters:
    x = np.asarray(scores, dtype=float).reshape(-1, 1)
    y = np.asarray(labels, dtype=int)
    if len(set(labels)) != 2:
        raise ValueError("для калибровки нужны оба класса")
    classifier = LogisticRegression(solver="lbfgs", alpha=1e-6, max_iter=1000)
    classifier.fit(x, y)
    return PlattParameters(
        coefficient=float(classifier.coef_[0][0]),
        intercept=float(classifier.intercept_[0]),
    )


def fit_isotonic(scores: Sequence[float], labels: Sequence[int]) -> IsotonicParameters:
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
    return IsotonicParameters(
        x=tuple(float(value) for value in regressor.X_thresholds_),
        y=tuple(float(value) for value in regressor.y_thresholds_),
    )


def reliability_bins(
    labels: Sequence[int],
    probabilities: Sequence[float],
    n_bins: int = 10,
) -> dict[str, Any]:
    if n_bins < 1:
        raise ValueError("n_bins должен быть положительным")
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("нужны непустые списки одинаковой длины")
    buckets: list[list[tuple[int, float]]] = [[] for _ in range(n_bins)]
    for label, probability in zip(labels, probabilities, strict=True):
        if not 0.0 <= probability <= 1.0:
            raise ValueError("вероятность вне [0, 1]")
        index = min(int(probability * n_bins), n_bins - 1)
        buckets[index].append((label, probability))

    bins: list[dict[str, Any]] = []
    ece = 0.0
    total = len(labels)
    for index, bucket in enumerate(buckets):
        if not bucket:
            continue
        mean_probability = sum(probability for _, probability in bucket) / len(bucket)
        positive_rate = sum(label for label, _ in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(positive_rate - mean_probability)
        bins.append(
            {
                "lower": index / n_bins,
                "upper": (index + 1) / n_bins,
                "count": len(bucket),
                "mean_probability": mean_probability,
                "positive_rate": positive_rate,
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


def _eligible(records: Sequence[FeatureRecord], spec: TargetSpec) -> list[FeatureRecord]:
    return [
        record
        for record in records
        if record.source == "human" or record.source in spec.positive_sources
    ]


def _labels(records: Sequence[FeatureRecord]) -> list[int]:
    return [0 if record.source == "human" else 1 for record in records]


def _source_breakdown(
    records: Sequence[FeatureRecord],
    probabilities: Sequence[float],
    positive_sources: Sequence[str] = ("ai", "ai+rew"),
) -> dict[str, Any]:
    """Метрики по отдельным источникам positives на фоне human."""

    breakdown: dict[str, Any] = {}
    for source in positive_sources:
        selected = [
            (record, probability)
            for record, probability in zip(records, probabilities, strict=True)
            if record.source in {"human", source}
        ]
        if not any(record.source == source for record, _ in selected):
            continue
        if not any(record.source == "human" for record, _ in selected):
            continue
        breakdown[f"{source}_vs_human"] = evaluate_predictions(
            [0 if record.source == "human" else 1 for record, _ in selected],
            [record.score for record, _ in selected],
            [probability for _, probability in selected],
        )
    return breakdown


def _assign_folds(
    records: Sequence[FeatureRecord],
    *,
    folds: int,
    seed: int,
) -> dict[tuple[str, int], int]:
    if folds < 2:
        raise ValueError("число фолдов должно быть не меньше двух")
    group_keys = sorted({record.group_key for record in records})
    if len(group_keys) < folds:
        raise ValueError("групп меньше, чем фолдов кросс-валидации")
    rng = random.Random(seed)
    rng.shuffle(group_keys)
    return {key: index % folds for index, key in enumerate(group_keys)}


def _fit_model(
    method: str,
    scores: Sequence[float],
    labels: Sequence[int],
) -> PlattParameters | IsotonicParameters:
    if method == "platt":
        return fit_platt(scores, labels)
    if method == "isotonic":
        return fit_isotonic(scores, labels)
    raise ValueError(f"неизвестный метод калибровки: {method!r}")


def _cross_validate(
    records: Sequence[FeatureRecord],
    spec: TargetSpec,
    *,
    folds: int,
    seed: int,
    bootstrap_iterations: int,
) -> dict[str, Any]:
    eligible = _eligible(records, spec)
    fold_by_group = _assign_folds(eligible, folds=folds, seed=seed)
    candidates: dict[str, Any] = {}
    for method in ("platt", "isotonic"):
        method_records: list[FeatureRecord] = []
        method_probabilities: list[float] = []
        for fold in range(folds):
            train = [record for record in eligible if fold_by_group[record.group_key] != fold]
            validation = [record for record in eligible if fold_by_group[record.group_key] == fold]
            if not validation:
                raise ValueError(f"пустой фолд {fold}")
            model = _fit_model(
                method,
                [record.score for record in train],
                _labels(train),
            )
            method_probabilities.extend(model.predict_many([record.score for record in validation]))
            method_records.extend(validation)
        method_labels = _labels(method_records)
        metrics = evaluate_predictions(
            method_labels,
            [record.score for record in method_records],
            method_probabilities,
            group_keys=[record.group_key for record in method_records],
            bootstrap_seed=seed,
            bootstrap_iterations=bootstrap_iterations,
        )
        breakdown = (
            _source_breakdown(method_records, method_probabilities)
            if len(spec.positive_sources) > 1
            else {}
        )
        candidates[method] = {"metrics": metrics, "breakdown": breakdown}

    selected_method = min(
        candidates,
        key=lambda method: (
            candidates[method]["metrics"]["brier"],
            method != "platt",
        ),
    )
    all_scores = [record.score for record in eligible]
    all_labels = _labels(eligible)
    platt_final = fit_platt(all_scores, all_labels)
    isotonic_final = fit_isotonic(all_scores, all_labels)
    selected_model = platt_final if selected_method == "platt" else isotonic_final
    return {
        "candidates": candidates,
        "selected_method": selected_method,
        "selected_metrics": candidates[selected_method]["metrics"],
        "selected_breakdown": candidates[selected_method]["breakdown"],
        "platt_final": platt_final,
        "isotonic_final": isotonic_final,
        "selected_model": selected_model,
    }


def _external_validation(
    external_records: Sequence[FeatureRecord],
    model: PlattParameters | IsotonicParameters,
    *,
    seed: int,
    bootstrap_iterations: int,
) -> dict[str, Any]:
    if not external_records:
        return {}
    by_genre: dict[str, list[FeatureRecord]] = defaultdict(list)
    for record in external_records:
        by_genre[record.genre].append(record)
    results: dict[str, Any] = {}
    for genre, genre_records in sorted(by_genre.items()):
        humans = [record for record in genre_records if record.source == "human"]
        if not humans:
            continue
        entry: dict[str, Any] = {}
        for source in ("ai", "ai+rew"):
            positives = [record for record in genre_records if record.source == source]
            if not positives:
                continue
            selected = [*humans, *positives]
            probabilities = list(model.predict_many([record.score for record in selected]))
            entry[f"{source}_vs_human"] = evaluate_predictions(
                [0] * len(humans) + [1] * len(positives),
                [record.score for record in selected],
                probabilities,
                group_keys=[record.group_key for record in selected],
                bootstrap_seed=seed,
                bootstrap_iterations=bootstrap_iterations,
            )
        if "ai+rew_vs_human" in entry and "ai_vs_human" in entry:
            both = [
                record for record in genre_records if record.source in {"human", "ai", "ai+rew"}
            ]
            probabilities = list(model.predict_many([record.score for record in both]))
            entry["any_ai_vs_human"] = evaluate_predictions(
                [0 if record.source == "human" else 1 for record in both],
                [record.score for record in both],
                probabilities,
                group_keys=[record.group_key for record in both],
                bootstrap_seed=seed,
                bootstrap_iterations=bootstrap_iterations,
            )
        if entry:
            results[genre] = entry
    return results


def fit_with_cv(
    records: Sequence[FeatureRecord],
    *,
    target: str,
    folds: int = 5,
    seed: int = 0,
    bootstrap_iterations: int = 200,
    external_records: Sequence[FeatureRecord] = (),
) -> dict[str, Any]:
    if target not in TARGET_SPECS:
        raise ValueError(f"неизвестная цель калибровки: {target!r}")
    spec = TARGET_SPECS[target]
    base_records = list(records)
    if not base_records:
        raise ValueError("нет записей для обучения")
    base_models = {record.model_name for record in base_records}
    if len(base_models) != 1:
        raise ValueError("признаки посчитаны разными моделями")
    external_models = {record.model_name for record in external_records}
    if not external_models.issubset(base_models):
        raise ValueError("внешние признаки посчитаны другой моделью")
    if folds < 2:
        raise ValueError("число фолдов должно быть не меньше двух")

    result = _cross_validate(
        base_records,
        spec,
        folds=folds,
        seed=seed,
        bootstrap_iterations=bootstrap_iterations,
    )
    selected_method = result["selected_method"]
    selected_model = result["selected_model"]
    platt_final = result["platt_final"]
    isotonic_final = result["isotonic_final"]
    sources = Counter(record.source for record in base_records)
    group_count = len({record.group_key for record in base_records})
    genres = sorted({record.genre for record in base_records})
    external = _external_validation(
        external_records,
        selected_model,
        seed=seed,
        bootstrap_iterations=bootstrap_iterations,
    )

    method_version = f"ru-hard-{target.replace('_', '-')}-{selected_method}-v2"
    artifact: dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "method_version": method_version,
        "target": target,
        "disclaimer": DISCLAIMER,
        "dataset": {
            "name": "CoffeBank/Ru-hard-detection-dataset",
            "license": "MIT",
            "genres": genres,
            "cleaning": "markdown markers removed symmetrically",
            "target": TARGET_LABELS[target],
        },
        "model": {"name": next(iter(base_models))},
        "protocol": {
            "kind": "grouped_kfold_cv",
            "folds": folds,
            "seed": seed,
            "group_unit": "genre + original id",
            "selection_metric": "cv_brier",
            "final_fit": "all groups of the training sample",
            "groups": group_count,
            "records": len(base_records),
            "source_counts": dict(sorted(sources.items())),
        },
        "calibration": {
            "selected_method": selected_method,
            "selection_metric": "cv_brier",
            "platt": {
                "coefficient": platt_final.coefficient,
                "intercept": platt_final.intercept,
                "formula": "sigmoid(coefficient * empirical_score + intercept)",
            },
            "isotonic": {
                "x": list(isotonic_final.x),
                "y": list(isotonic_final.y),
                "prediction": "linear interpolation with clipping outside [min(x), max(x)]",
            },
        },
        "metrics": {
            "cv_candidates": result["candidates"],
            "cv_selected": {
                "method": selected_method,
                "metrics": result["selected_metrics"],
                "breakdown": result["selected_breakdown"],
            },
        },
        "external_validation": external,
    }
    return artifact


def _format_metrics(name: str, metrics: dict[str, Any]) -> str:
    bootstrap = metrics.get("bootstrap", {})
    lines = [
        f"{name}: n={metrics['n']} AUC={metrics['roc_auc_raw_score']:.4f} "
        f"Brier={metrics['brier']:.4f} ECE={metrics['ece']:.4f} "
        f"mean_p={metrics['mean_probability']:.3f} base_rate={metrics['base_rate']:.3f}"
    ]
    if "roc_auc_ci95" in bootstrap:
        lines.append(
            f"  bootstrap 95% CI: AUC={bootstrap['roc_auc_ci95']} "
            f"Brier={bootstrap['brier_ci95']} ECE={bootstrap['ece_ci95']}"
        )
    return "\n".join(lines)


def _format_summary(artifact: dict[str, Any]) -> str:
    lines = [
        f"Калибровка Ru-hard: {artifact['method_version']}",
        f"Цель: {artifact['target']} — {TARGET_LABELS[artifact['target']]}",
        f"Протокол: {artifact['protocol']['folds']}-fold CV по группам; "
        f"групп={artifact['protocol']['groups']}, записей={artifact['protocol']['records']}",
    ]
    candidates = artifact["metrics"]["cv_candidates"]
    for method, values in candidates.items():
        lines.append(_format_metrics(f"CV {method}", values["metrics"]))
    selected = artifact["metrics"]["cv_selected"]
    lines.append(f"Выбран метод: {selected['method']} (по CV Brier)")
    for breakdown_name, values in selected["breakdown"].items():
        lines.append(_format_metrics(f"CV {breakdown_name}", values))
    for genre, entry in artifact["external_validation"].items():
        for name, metrics in entry.items():
            lines.append(_format_metrics(f"Внешний жанр {genre}/{name}", metrics))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--external-features",
        type=Path,
        action="append",
        default=[],
        help="JSONL признаков другого жанра для внешней проверки; можно повторять",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("calibration/artifacts"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    records = load_features(args.features)
    external_records: list[FeatureRecord] = []
    for path in args.external_features:
        external_records.extend(load_features(path))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for target in (TARGET_HUMAN_VS_AI, TARGET_HUMAN_VS_ANY_AI):
        artifact = fit_with_cv(
            records,
            target=target,
            folds=args.folds,
            seed=args.seed,
            bootstrap_iterations=args.bootstrap,
            external_records=external_records,
        )
        output = args.output_dir / OUTPUT_FILES[target]
        output.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if not args.quiet:
            print(_format_summary(artifact))
            print(f"Артефакт: {output}")
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
