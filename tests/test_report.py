from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tests.factories import model_info
from wonderful_cure.domain.interpretation import interpret_empirically
from wonderful_cure.domain.models import (
    AnalysisReport,
    CalibrationResult,
    DocumentInfo,
    MetricResult,
    SentenceStats,
)
from wonderful_cure.infrastructure.report import (
    ConsoleReportWriter,
    JsonReportWriter,
    report_to_dict,
)


def _report() -> AnalysisReport:
    return AnalysisReport(
        schema_version=1,
        tool_version="0.1.0",
        document=DocumentInfo(source="doc.txt", format="txt", characters=42, sentences=2),
        model=model_info(),
        metrics=(
            MetricResult(
                name="perplexity",
                values={"value": 2.0, "nll_mean": 0.693147, "token_count": 10},
            ),
            MetricResult(
                name="entropy",
                values={"mean": 1.0, "normalized": 0.5, "token_count": 10, "vocab_size": 100},
            ),
            MetricResult(
                name="rank",
                values={
                    "mean": 2.0,
                    "median": 1.0,
                    "top1_rate": 0.5,
                    "top10_rate": 1.0,
                    "top100_rate": 1.0,
                    "token_count": 10,
                },
            ),
            MetricResult(
                name="curvature",
                values={
                    "mean_abs": 0.1,
                    "mean_signed": 0.0,
                    "std_signed": 0.1,
                    "triplet_count": 10,
                },
            ),
            MetricResult(
                name="burstiness",
                values={
                    "cv_nll": 0.2,
                    "mean_sentence_nll": 1.0,
                    "std_sentence_nll": 0.2,
                    "sentence_count": 2,
                    "min_sentence_tokens": 3,
                },
            ),
        ),
        sentence_stats=(
            SentenceStats(
                index=0,
                start=0,
                end=10,
                token_count=3,
                nll_mean=0.5,
                perplexity=1.648721,
            ),
        ),
        warnings=("предупреждение",),
    )


def _interpreted_report() -> AnalysisReport:
    report = _report()
    return replace(
        report,
        schema_version=2,
        interpretation=interpret_empirically(report),
    )


def test_report_to_dict_has_stable_shape() -> None:
    data = report_to_dict(_report())

    assert data["schema_version"] == 1
    assert data["tool_version"] == "0.1.0"
    assert data["document"] == {
        "source": "doc.txt",
        "format": "txt",
        "characters": 42,
        "sentences": 2,
    }
    assert data["model"]["name"] == "test/model"
    assert data["metrics"]["perplexity"]["value"] == 2.0
    assert data["metrics"]["rank"]["top1_rate"] == 0.5
    assert data["sentence_stats"][0]["perplexity"] == 1.648721
    assert data["warnings"] == ["предупреждение"]
    assert data["calibration"] is None


def test_json_writer_returns_valid_utf8_json() -> None:
    rendered = JsonReportWriter().render(_report())

    data = json.loads(rendered)

    assert rendered.endswith("\n")
    assert data["metrics"]["entropy"]["normalized"] == 0.5
    assert "предупреждение" in data["warnings"]


def test_console_writer_formats_all_metrics_and_warnings() -> None:
    output = ConsoleReportWriter().render(_report())

    assert "Файл: doc.txt" in output
    assert "Перплексия: 2.0000" in output
    assert "Энтропия: 1.0000" in output
    assert "top-1 50.0%" in output
    assert "triplets 10" in output
    assert "Burstiness: CV NLL 0.2000" in output
    assert "Предупреждения:" in output
    assert "  - предупреждение" in output


def test_report_to_dict_includes_empirical_interpretation() -> None:
    data = report_to_dict(_interpreted_report())
    section = data["empirical_interpretation"]

    assert data["schema_version"] == 2
    assert section["method_version"] == "empirical-ai-likeness-v1"
    assert 0.0 <= section["score"] <= 1.0
    assert section["primary_level"]["label"]
    assert len(section["components"]) == 5
    assert len(section["levels"]) == 5
    assert "Не является" in section["disclaimer"]


def test_console_writer_formats_empirical_interpretation() -> None:
    output = ConsoleReportWriter().render(_interpreted_report())

    assert "Эмпирическая оценка AI-похожести:" in output
    assert "Нечёткие уровни:" in output
    assert "эмпирическая эвристика" in output


def test_report_and_console_include_calibration() -> None:
    calibration = CalibrationResult(
        probability=0.87,
        method_version="ru-hard-human-vs-ai-platt-v2",
        selected_method="platt",
        target="human_vs_ai",
        target_label="человек против сгенерированного ИИ-текста",
        dataset_name="CoffeBank/Ru-hard-detection-dataset",
        disclaimer="Калибровка не является доказательством авторства.",
    )
    report = replace(_interpreted_report(), schema_version=4, calibration=calibration)

    data = report_to_dict(report)
    section = data["calibration"]
    output = ConsoleReportWriter().render(report)

    assert data["schema_version"] == 4
    assert section["probability"] == 0.87
    assert section["method_version"] == calibration.method_version
    assert section["target"] == "human_vs_ai"
    assert section["dataset"] == calibration.dataset_name
    assert "Калиброванная вероятность" in output
    assert "87.0%" in output
    assert "не является доказательством" in output


def test_report_metric_lookup_raises_for_unknown_name() -> None:
    report = _report()

    assert report.metric("perplexity").name == "perplexity"
    with pytest.raises(KeyError):
        report.metric("missing")
