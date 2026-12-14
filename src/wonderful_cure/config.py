"""Validated configuration loaded from TOML and CLI overrides."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from wonderful_cure.errors import ConfigurationError


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(default="Qwen/Qwen2.5-0.5B", min_length=1)
    revision: str | None = None
    local_dir: Path = Path("models")
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    max_context_tokens: int = Field(default=512, ge=2)
    stride_tokens: int = Field(default=128, ge=1)
    local_files_only: bool = False
    trust_remote_code: bool = False

    @field_validator("stride_tokens")
    @classmethod
    def _stride_must_be_smaller_than_window(cls, value: int, info: object) -> int:
        data = getattr(info, "data", {})
        window = data.get("max_context_tokens")
        if window is not None and value >= int(window):
            raise ValueError("stride_tokens must be smaller than max_context_tokens")
        return value


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_sentence_tokens: int = Field(default=3, ge=1)
    min_marked_tokens: int = Field(default=8, ge=1)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: ModelConfig = Field(default_factory=ModelConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)


def load_config(path: Path | None) -> AppConfig:
    if path is None:
        return AppConfig()

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(f"не удалось прочитать конфиг {path}: {exc}") from exc

    try:
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(f"некорректный TOML в {path}: {exc}") from exc

    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"некорректный конфиг {path}:\n{exc}") from exc


def with_model_overrides(config: AppConfig, overrides: dict[str, object]) -> AppConfig:
    if not overrides:
        return config

    data = config.model_dump()
    data["model"].update(overrides)
    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"некорректные параметры модели:\n{exc}") from exc
