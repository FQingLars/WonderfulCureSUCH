from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.test_cli import FakeScorer
from wonderful_cure import cli
from wonderful_cure.domain.calibration import (
    CALIBRATION_SCHEMA_VERSION,
    TARGET_HUMAN_VS_AI,
    CalibrationArtifact,
    IsotonicParameters,
    PlattParameters,
    apply_calibration,
)
from wonderful_cure.errors import ConfigurationError
from wonderful_cure.infrastructure.calibration_io import (
    load_calibration_artifact,
    parse_calibration_artifact,
)


def _artifact_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "method_version": "ru-hard-human-vs-ai-platt-v2",
        "target": TARGET_HUMAN_VS_AI,
        "disclaimer": "Калибровка не является доказательством авторства.",
        "dataset": {"name": "CoffeBank/Ru-hard-detection-dataset"},
        "calibration": {
            "selected_method": "platt",
            "platt": {"coefficient": 1.0, "intercept": 0.0},
            "isotonic": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        },
    }
    payload.update(overrides)
    return payload


def _write_artifact(path: Path, payload: dict[str, object] | None = None) -> Path:
    path.write_text(
        json.dumps(payload or _artifact_payload(), ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def test_platt_parameters_predict_and_validate() -> None:
    platt = PlattParameters(coefficient=2.0, intercept=-1.0)

    assert platt.predict(0.5) == pytest.approx(0.5)
    assert platt.predict_many([0.0, 1.0]) == pytest.approx(
        (math.exp(-1) / (1 + math.exp(-1)), 1 / (1 + math.exp(-1)))
    )
    with pytest.raises(ValueError, match="положительным"):
        PlattParameters(coefficient=0.0, intercept=0.0)
    with pytest.raises(ValueError, match="диапазоне"):
        platt.predict(1.2)


def test_isotonic_parameters_interpolate_clamp_and_validate() -> None:
    isotonic = IsotonicParameters(x=(0.2, 0.6, 0.8), y=(0.1, 0.5, 0.9))

    assert isotonic.predict(0.0) == pytest.approx(0.1)
    assert isotonic.predict(0.2) == pytest.approx(0.1)
    assert isotonic.predict(0.4) == pytest.approx(0.3)
    assert isotonic.predict(0.6) == pytest.approx(0.5)
    assert isotonic.predict(1.0) == pytest.approx(0.9)
    assert isotonic.predict_many([0.4, 0.8]) == pytest.approx((0.3, 0.9))
    with pytest.raises(ValueError, match="возрастать"):
        IsotonicParameters(x=(0.5, 0.5), y=(0.1, 0.2))
    with pytest.raises(ValueError, match="неубывающими"):
        IsotonicParameters(x=(0.2, 0.4), y=(0.5, 0.4))


def test_calibration_artifact_dispatches_selected_method() -> None:
    artifact = parse_calibration_artifact(_artifact_payload())
    result = apply_calibration(0.8, artifact)

    assert artifact.predict(0.8) == pytest.approx(1 / (1 + math.exp(-0.8)))
    assert result.probability == pytest.approx(artifact.predict(0.8))
    assert result.method_version == "ru-hard-human-vs-ai-platt-v2"
    assert result.target == TARGET_HUMAN_VS_AI
    assert result.dataset_name == "CoffeBank/Ru-hard-detection-dataset"
    assert result.disclaimer == "Калибровка не является доказательством авторства."

    isotonic_payload = _artifact_payload()
    calibration = isotonic_payload["calibration"]
    assert isinstance(calibration, dict)
    calibration["selected_method"] = "isotonic"
    calibration["isotonic"] = {"x": [0.2, 0.8], "y": [0.1, 0.9]}
    isotonic_artifact = parse_calibration_artifact(isotonic_payload)
    assert isotonic_artifact.predict(0.5) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p.update(schema_version=1), "схема|schema"),
        (lambda p: p.update(target="other"), "цель"),
        (lambda p: p["calibration"].update(selected_method="other"), "метод"),
        (lambda p: p["calibration"]["platt"].update(coefficient=0.0), "коэффициент"),
        (lambda p: p["calibration"]["isotonic"].update(x=[0.5, 0.5]), "возрастать"),
        (lambda p: p["calibration"]["isotonic"].update(y=[0.9, 0.1]), "неубывающими"),
        (lambda p: p["dataset"].update(name=""), "dataset.name"),
    ],
)
def test_parse_calibration_artifact_rejects_invalid_payloads(
    mutate: object,
    message: str,
) -> None:
    payload = _artifact_payload()
    assert callable(mutate)
    mutate(payload)

    with pytest.raises(ConfigurationError, match=message):
        parse_calibration_artifact(payload)


def test_load_calibration_artifact_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="не найден"):
        load_calibration_artifact(tmp_path / "missing.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="JSON"):
        load_calibration_artifact(broken)

    valid = _write_artifact(tmp_path / "artifact.json")
    assert isinstance(load_calibration_artifact(valid), CalibrationArtifact)


def test_cli_applies_calibration_to_json_console_and_png(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "doc.txt"
    source.write_text("Привет мир. Это тест.", encoding="utf-8")
    artifact_path = _write_artifact(tmp_path / "artifact.json")
    json_output = tmp_path / "report.json"
    png_output = tmp_path / "chart.png"
    monkeypatch.setattr(cli, "HfTokenScorer", FakeScorer)

    result = CliRunner().invoke(
        cli.app,
        [
            "analyze",
            str(source),
            "--calibration",
            str(artifact_path),
            "--json-out",
            str(json_output),
            "--png-out",
            str(png_output),
        ],
    )

    assert result.exit_code == 0, result.output
    data = json.loads(json_output.read_text(encoding="utf-8"))
    score = data["empirical_interpretation"]["score"]
    calibration = data["calibration"]
    assert data["schema_version"] == 4
    assert calibration["probability"] == pytest.approx(1 / (1 + math.exp(-score)))
    assert calibration["method_version"] == "ru-hard-human-vs-ai-platt-v2"
    assert calibration["target"] == TARGET_HUMAN_VS_AI
    assert calibration["selected_method"] == "platt"
    assert calibration["dataset"] == "CoffeBank/Ru-hard-detection-dataset"
    assert "Калиброванная вероятность" in result.output
    assert "Калибровка не является доказательством авторства." in result.output
    assert png_output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_cli_rejects_invalid_calibration_before_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "doc.txt"
    source.write_text("Привет мир. Это тест.", encoding="utf-8")
    artifact_path = tmp_path / "broken.json"
    artifact_path.write_text("{", encoding="utf-8")
    called = False

    class FailingScorer:
        def __init__(self, config: object) -> None:
            nonlocal called
            called = True

        def score(self, document: object) -> object:
            raise AssertionError("скоринг не должен запускаться")

    monkeypatch.setattr(cli, "HfTokenScorer", FailingScorer)

    result = CliRunner().invoke(
        cli.app,
        ["analyze", str(source), "--calibration", str(artifact_path)],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, ConfigurationError)
    assert "калибровки" in str(result.exception)
    assert not called
