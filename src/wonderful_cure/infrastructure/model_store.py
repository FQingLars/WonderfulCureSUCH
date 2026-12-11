"""Local Hugging Face model storage inside the project."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from huggingface_hub import snapshot_download

from wonderful_cure.errors import ModelError, ModelNotAvailableError

logger = logging.getLogger(__name__)


def _safe_component(value: str) -> str:
    value = value.strip().replace("/", "--")
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value)
    return value.strip("-") or "model"


class LocalModelStore:
    """Keep downloaded model snapshots under ``root`` instead of the global HF cache."""

    def __init__(self, root: Path = Path("models")) -> None:
        self._root = root

    def path_for(self, repo_id: str, revision: str | None) -> Path:
        return self._root / _safe_component(repo_id) / _safe_component(revision or "main")

    def ensure(
        self,
        repo_id: str,
        revision: str | None = None,
        *,
        local_files_only: bool = False,
    ) -> Path:
        local_path = Path(repo_id).expanduser()
        if local_path.exists():
            if not local_path.is_dir():
                raise ModelError(f"путь модели не является каталогом: {local_path}")
            logger.info("Использую локальную модель %s", local_path)
            return local_path

        target = self.path_for(repo_id, revision)
        if target.is_dir() and (target / "config.json").is_file():
            logger.info("Модель уже скачана: %s", target)
            return target

        if local_files_only:
            raise ModelNotAvailableError(
                f"модель {repo_id} не найдена в {target}; "
                f"скачайте её: wonderful-cure download-model {repo_id}"
            )

        logger.info("Скачиваю модель %s в %s", repo_id, target)
        target.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(repo_id=repo_id, revision=revision, local_dir=target)
        except Exception as exc:
            raise ModelError(f"не удалось скачать модель {repo_id}: {exc}") from exc

        if not (target / "config.json").is_file():
            raise ModelError(f"после скачивания в {target} нет config.json")
        return target

    def download(
        self,
        repo_id: str,
        revision: str | None = None,
        *,
        force: bool = False,
    ) -> Path:
        target = self.path_for(repo_id, revision)
        target.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=target,
                force_download=force,
            )
        except Exception as exc:
            raise ModelError(f"не удалось скачать модель {repo_id}: {exc}") from exc
        return target
