"""Загрузка и проверка JSON-артефакта калибровки."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from wonderful_cure.domain.calibration import (
    SELECTED_METHODS,
    TARGET_LABELS,
    CalibrationArtifact,
    IsotonicParameters,
    PlattParameters,
)
from wonderful_cure.errors import ConfigurationError


def _require_mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"калибровка: поле {field} должно быть объектом")
    return value


def _require_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"калибровка: поле {field} должно быть непустой строкой")
    return value


def _require_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"калибровка: поле {field} должно быть числом")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigurationError(f"калибровка: поле {field} должно быть конечным числом")
    return number


def _number_list(value: object, field: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigurationError(f"калибровка: поле {field} должно быть непустым списком")
    return tuple(_require_number(item, f"{field}[{index}]") for index, item in enumerate(value))


def parse_calibration_artifact(payload: object) -> CalibrationArtifact:
    """Собирает артефакт из уже разобранного JSON и проверяет обязательные поля."""

    root = _require_mapping(payload, "root")
    schema_version = root.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ConfigurationError("калибровка: поле schema_version должно быть целым числом")
    method_version = _require_string(root.get("method_version"), "method_version")
    target = _require_string(root.get("target"), "target")
    if target not in TARGET_LABELS:
        raise ConfigurationError(
            f"калибровка: неизвестная цель {target!r}; доступны: {', '.join(sorted(TARGET_LABELS))}"
        )
    disclaimer = _require_string(root.get("disclaimer"), "disclaimer")
    dataset = _require_mapping(root.get("dataset"), "dataset")
    dataset_name = _require_string(dataset.get("name"), "dataset.name")

    calibration = _require_mapping(root.get("calibration"), "calibration")
    selected_method = _require_string(calibration.get("selected_method"), "selected_method")
    if selected_method not in SELECTED_METHODS:
        raise ConfigurationError(
            f"калибровка: неизвестный метод {selected_method!r}; "
            f"доступны: {', '.join(SELECTED_METHODS)}"
        )
    platt_raw = _require_mapping(calibration.get("platt"), "calibration.platt")
    coefficient = _require_number(platt_raw.get("coefficient"), "platt.coefficient")
    intercept = _require_number(platt_raw.get("intercept"), "platt.intercept")
    isotonic_raw = _require_mapping(calibration.get("isotonic"), "calibration.isotonic")
    x_values = _number_list(isotonic_raw.get("x"), "isotonic.x")
    y_values = _number_list(isotonic_raw.get("y"), "isotonic.y")

    try:
        return CalibrationArtifact(
            schema_version=schema_version,
            method_version=method_version,
            target=target,
            dataset_name=dataset_name,
            selected_method=selected_method,  # type: ignore[arg-type]
            platt=PlattParameters(coefficient=coefficient, intercept=intercept),
            isotonic=IsotonicParameters(x=x_values, y=y_values),
            disclaimer=disclaimer,
        )
    except ValueError as error:
        raise ConfigurationError(f"калибровка: {error}") from error


def load_calibration_artifact(path: Path) -> CalibrationArtifact:
    """Читает артефакт; любые проблемы поднимаются как ConfigurationError."""

    if not path.is_file():
        raise ConfigurationError(f"файл калибровки не найден: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigurationError(f"не удалось прочитать файл калибровки: {path}") from error
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"файл калибровки не является корректным JSON: {path}") from error
    return parse_calibration_artifact(payload)
