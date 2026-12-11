from __future__ import annotations

from pathlib import Path

import pytest

from wonderful_cure.errors import ModelError, ModelNotAvailableError
from wonderful_cure.infrastructure import model_store
from wonderful_cure.infrastructure.model_store import LocalModelStore


def test_path_for_uses_safe_repo_and_revision_components(tmp_path: Path) -> None:
    store = LocalModelStore(tmp_path)

    assert store.path_for("org/model", None) == tmp_path / "org--model" / "main"
    assert store.path_for("org/model", "v1") == tmp_path / "org--model" / "v1"


def test_ensure_returns_existing_local_directory(tmp_path: Path) -> None:
    local_model = tmp_path / "my-model"
    local_model.mkdir()

    result = LocalModelStore(tmp_path / "store").ensure(str(local_model))

    assert result == local_model


def test_ensure_returns_cached_snapshot(tmp_path: Path) -> None:
    store = LocalModelStore(tmp_path)
    cached = store.path_for("org/model", "v1")
    cached.mkdir(parents=True)
    (cached / "config.json").write_text("{}", encoding="utf-8")

    assert store.ensure("org/model", "v1") == cached


def test_ensure_fails_when_snapshot_missing_and_network_disabled(tmp_path: Path) -> None:
    store = LocalModelStore(tmp_path)

    with pytest.raises(ModelNotAvailableError, match="скачайте"):
        store.ensure("org/model", local_files_only=True)


def test_ensure_downloads_and_verifies_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> None:
        calls.append(kwargs)
        target = Path(str(kwargs["local_dir"]))
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(model_store, "snapshot_download", fake_download)
    store = LocalModelStore(tmp_path)

    result = store.ensure("org/model", "v1")

    assert result == tmp_path / "org--model" / "v1"
    assert calls == [
        {
            "repo_id": "org/model",
            "revision": "v1",
            "local_dir": tmp_path / "org--model" / "v1",
        }
    ]


def test_ensure_rejects_download_without_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_store, "snapshot_download", lambda **_: None)
    store = LocalModelStore(tmp_path)

    with pytest.raises(ModelError, match=r"config\.json"):
        store.ensure("org/model")


def test_download_passes_force_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(model_store, "snapshot_download", fake_download)
    store = LocalModelStore(tmp_path)

    result = store.download("org/model", "v1", force=True)

    assert result == tmp_path / "org--model" / "v1"
    assert calls[0]["force_download"] is True


def test_download_wraps_snapshot_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_download(**_: object) -> None:
        raise RuntimeError("network down")

    monkeypatch.setattr(model_store, "snapshot_download", failing_download)
    store = LocalModelStore(tmp_path)

    with pytest.raises(ModelError, match="не удалось скачать"):
        store.download("org/model")
