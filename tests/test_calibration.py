from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path

import pytest

from calibration.fit_calibration import (
    DISCLAIMER,
    FeatureRecord,
    evaluate_predictions,
    fit_and_evaluate,
    fit_isotonic,
    fit_platt,
    load_features,
    reliability_bins,
)
from calibration.ru_hard import (
    assign_group_splits,
    clean_markdown,
    load_genre,
    select_groups,
    split_counts,
)


def _write_genre(root: Path, *, ids: list[int], genre: str = "scientific_texts") -> None:
    directory = root / "main" / genre
    directory.mkdir(parents=True)
    files = {
        "orig_scientific.json": "human",
        "generated_scientific.json": "ai",
        "paraphrased_scientific.json": "ai+rew",
    }
    for filename, source in files.items():
        payload = [
            {
                "id": record_id,
                "text": f"**Текст {record_id}**\n\n# Раздел\n\n{source}",
                "source": source,
                "dataset": "test",
                **({"model": "test-model"} if source != "human" else {}),
                **({"paraphrasing_type": "LP"} if source == "ai+rew" else {}),
            }
            for record_id in ids
        ]
        (directory / filename).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _features() -> tuple[FeatureRecord, ...]:
    records: list[FeatureRecord] = []
    splits = {
        1: "train",
        2: "train",
        3: "validation",
        4: "validation",
        5: "test",
        6: "test",
    }
    for record_id, split in splits.items():
        records.append(
            FeatureRecord(
                id=record_id,
                genre="scientific_texts",
                source="human",
                split=split,
                label=0,
                score=0.15 + record_id * 0.02,
                generator=None,
                paraphrasing_type=None,
                model_name="test/model",
            )
        )
        records.append(
            FeatureRecord(
                id=record_id,
                genre="scientific_texts",
                source="ai",
                split=split,
                label=1,
                score=0.65 + record_id * 0.02,
                generator="test-model",
                paraphrasing_type=None,
                model_name="test/model",
            )
        )
    return tuple(records)


def _row(record: FeatureRecord, *, model: str = "test/model") -> dict[str, object]:
    return {
        "schema_version": 1,
        "id": record.id,
        "source": record.source,
        "label": record.label,
        "split": record.split,
        "genre": record.genre,
        "generator": record.generator,
        "paraphrasing_type": record.paraphrasing_type,
        "empirical_score": record.score,
        "model": {"name": model},
    }


def test_clean_markdown_removes_formatting_markers() -> None:
    text = "**Заголовок**\n\n# Раздел\n\nОбычный текст."

    cleaned = clean_markdown(text)

    assert "**" not in cleaned
    assert "#" not in cleaned
    assert "Заголовок" in cleaned
    assert "Обычный текст." in cleaned


def test_load_genre_reads_all_variants_and_cleans_text(tmp_path: Path) -> None:
    _write_genre(tmp_path, ids=[1, 2])

    records = load_genre(tmp_path)

    assert len(records) == 6
    assert {record.source for record in records} == {"human", "ai", "ai+rew"}
    assert all("**" not in record.text and "# Раздел" not in record.text for record in records)
    assert {record.id for record in records} == {1, 2}


def test_load_genre_rejects_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="не найден"):
        load_genre(tmp_path)


def test_select_groups_is_deterministic_and_balanced(tmp_path: Path) -> None:
    _write_genre(tmp_path, ids=list(range(1, 9)))
    records = load_genre(tmp_path)

    first = select_groups(records, limit_groups=3, seed=4)
    second = select_groups(records, limit_groups=3, seed=4)

    assert first == second
    assert len({record.id for record in first}) == 3
    assert len(first) == 9
    with pytest.raises(ValueError, match="limit_groups"):
        select_groups(records, limit_groups=0)


def test_assign_group_splits_keeps_variants_together(tmp_path: Path) -> None:
    _write_genre(tmp_path, ids=list(range(1, 11)))
    records = assign_group_splits(load_genre(tmp_path), seed=3)

    by_group: dict[int, set[str]] = {}
    for record in records:
        by_group.setdefault(record.id, set()).add(record.split or "")
    assert all(len(splits) == 1 for splits in by_group.values())
    counts = split_counts(records)
    assert set(counts) == {"test", "train", "validation"}
    assert all(sum(counts[split].values()) > 0 for split in counts)


def test_assign_group_splits_rejects_invalid_fractions(tmp_path: Path) -> None:
    _write_genre(tmp_path, ids=[1, 2, 3])
    records = load_genre(tmp_path)

    with pytest.raises(ValueError, match="train_fraction"):
        assign_group_splits(records, train_fraction=0.0)
    with pytest.raises(ValueError, match="train_fraction"):
        assign_group_splits(records, train_fraction=0.9, validation_fraction=0.2)


def test_load_features_roundtrip_and_leakage_guard(tmp_path: Path) -> None:
    path = tmp_path / "features.jsonl"
    rows = [_row(record) for record in _features()]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")

    loaded = load_features(path)

    assert len(loaded) == 12
    assert loaded[0].model_name == "test/model"

    rows[0]["split"] = "test"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")
    with pytest.raises(ValueError, match="утечка"):
        load_features(path)


def test_load_features_rejects_mixed_models(tmp_path: Path) -> None:
    path = tmp_path / "features.jsonl"
    rows = [_row(record) for record in _features()]
    rows[0] = _row(_features()[0], model="other/model")
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")

    with pytest.raises(ValueError, match="разными моделями"):
        load_features(path)


def test_platt_and_isotonic_are_monotonic_on_toy_data() -> None:
    scores = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
    labels = [0, 0, 0, 1, 1, 1]

    platt = fit_platt(scores, labels)
    isotonic = fit_isotonic(scores, labels)
    platt_probabilities = platt.predict(scores)
    isotonic_probabilities = isotonic.predict(scores)

    assert platt.coefficient > 0
    assert all(left <= right for left, right in itertools.pairwise(platt_probabilities))
    assert all(left <= right for left, right in itertools.pairwise(isotonic_probabilities))
    assert all(0.0 <= value <= 1.0 for value in platt_probabilities)
    assert all(0.0 <= value <= 1.0 for value in isotonic_probabilities)


def test_reliability_and_evaluation_metrics_are_valid() -> None:
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.8, 0.9]
    scores = [0.1, 0.2, 0.8, 0.9]

    bins = reliability_bins(labels, probabilities)
    metrics = evaluate_predictions(labels, scores, probabilities)

    assert 0.0 <= bins["ece"] <= 1.0
    assert sum(item["count"] for item in bins["bins"]) == 4
    assert metrics["roc_auc_raw_score"] == pytest.approx(1.0)
    assert metrics["brier"] < 0.1
    assert metrics["n"] == 4


def test_fit_and_evaluate_produces_serializable_artifact() -> None:
    artifact = fit_and_evaluate(_features(), seed=0, bootstrap_iterations=10)

    assert artifact["method_version"].startswith("ru-hard-")
    assert artifact["disclaimer"] == DISCLAIMER
    assert artifact["metrics"]["test_selected"]["n"] == 4
    assert 0.0 <= artifact["metrics"]["test_selected"]["brier"] <= 1.0
    assert artifact["metrics"]["test_selected"]["roc_auc_raw_score"] > 0.9
    assert artifact["calibration"]["selected_method"] in {"platt", "isotonic"}
    encoded = json.dumps(artifact, ensure_ascii=False, allow_nan=False)
    assert "ru-hard-" in encoded
    assert "bootstrap" in artifact["metrics"]["test_selected"]


def test_robustness_includes_rewritten_test_records() -> None:
    records = list(_features())
    for record in list(records):
        if record.split == "test" and record.source == "ai":
            records.append(
                replace(
                    record,
                    source="ai+rew",
                    label=None,
                    paraphrasing_type="LP",
                )
            )
    artifact = fit_and_evaluate(tuple(records), seed=0, bootstrap_iterations=0)

    assert artifact["robustness_test"]["ai+rew"]["n"] == 4
    assert "ai+rew_by_generator" in artifact["robustness_test"]


def test_fit_and_evaluate_rejects_group_leakage() -> None:
    records = _features()
    leaked = (replace(records[0], split="test"), *records[1:])

    with pytest.raises(ValueError, match="утечка"):
        fit_and_evaluate(leaked)


def test_fit_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="оба класса"):
        fit_platt([0.1, 0.2], [0, 0])
    with pytest.raises(ValueError, match="оба класса"):
        fit_isotonic([0.1, 0.2], [0, 0])
