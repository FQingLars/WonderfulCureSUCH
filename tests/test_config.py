from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from wonderful_cure.config import AppConfig, ModelConfig, load_config, with_model_overrides
from wonderful_cure.errors import ConfigurationError


def test_defaults_are_valid() -> None:
    config = AppConfig()

    assert config.model.name == "Qwen/Qwen2.5-0.5B"
    assert config.model.local_dir == Path("models")
    assert config.model.device == "auto"
    assert config.model.max_context_tokens == 512
    assert config.model.stride_tokens == 128
    assert config.analysis.min_sentence_tokens == 3
    assert config.analysis.min_marked_tokens == 8


def test_load_config_reads_toml(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        """
[model]
name = "test/model"
revision = "v1"
device = "cpu"
dtype = "float32"
max_context_tokens = 64
stride_tokens = 16
local_files_only = true

[analysis]
min_sentence_tokens = 5
min_marked_tokens = 10
""",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.model.name == "test/model"
    assert config.model.revision == "v1"
    assert config.model.device == "cpu"
    assert config.model.dtype == "float32"
    assert config.model.max_context_tokens == 64
    assert config.model.stride_tokens == 16
    assert config.model.local_files_only is True
    assert config.analysis.min_sentence_tokens == 5
    assert config.analysis.min_marked_tokens == 10


def test_load_config_without_path_returns_defaults() -> None:
    assert load_config(None) == AppConfig()


def test_load_config_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[model]\nunknown = 1\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="некорректный конфиг"):
        load_config(path)


def test_load_config_rejects_stride_not_smaller_than_window(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        "[model]\nmax_context_tokens = 10\nstride_tokens = 10\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="некорректный конфиг"):
        load_config(path)


def test_model_config_validates_stride_directly() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(max_context_tokens=10, stride_tokens=10)


def test_load_config_rejects_broken_toml(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[model\nname = 'x'\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="TOML"):
        load_config(path)


def test_load_config_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="прочитать"):
        load_config(tmp_path / "missing.toml")


def test_with_model_overrides_updates_model_only() -> None:
    config = AppConfig()

    updated = with_model_overrides(config, {"name": "other/model", "device": "cpu"})

    assert updated.model.name == "other/model"
    assert updated.model.device == "cpu"
    assert updated.analysis == config.analysis


def test_with_model_overrides_returns_same_config_when_empty() -> None:
    config = AppConfig()

    assert with_model_overrides(config, {}) is config


def test_with_model_overrides_rejects_invalid_values() -> None:
    with pytest.raises(ConfigurationError, match="параметры модели"):
        with_model_overrides(AppConfig(), {"device": "tpu"})
