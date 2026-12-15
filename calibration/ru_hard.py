"""Загрузка и группировка Ru-hard-detection-dataset.

Датасет не входит в репозиторий: скачайте его в ``datasets/ru-hard-detection``.
Здесь нет модели и расчёта признаков — только чтение, проверка и разбиение,
чтобы варианты одного исходного текста не попадали в разные выборки.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

Source = Literal["human", "ai", "ai+rew"]
Split = Literal["train", "validation", "test"]

_GENRE_FILES: dict[str, dict[Source, str]] = {
    "scientific_texts": {
        "human": "main/scientific_texts/orig_scientific.json",
        "ai": "main/scientific_texts/generated_scientific.json",
        "ai+rew": "main/scientific_texts/paraphrased_scientific.json",
    },
    "news": {
        "human": "main/news/original_news.json",
        "ai": "main/news/generated_news.json",
        "ai+rew": "main/news/paraphrased_news.json",
    },
    "essay": {
        "human": "main/essay/original_essay.json",
        "ai": "main/essay/generated_essays.json",
        "ai+rew": "main/essay/paraphrased_essays.json",
    },
}

SUPPORTED_GENRES = tuple(_GENRE_FILES)
SOURCE_ORDER: dict[Source, int] = {"human": 0, "ai": 1, "ai+rew": 2}


@dataclass(frozen=True, slots=True)
class RuHardRecord:
    id: int
    text: str
    source: Source
    genre: str
    origin: str
    generator: str | None = None
    paraphrasing_type: str | None = None
    split: Split | None = None

    @property
    def label(self) -> int:
        """Бинарная метка для калибровки: ``human=0``, ``ai=1``."""
        if self.source == "human":
            return 0
        if self.source == "ai":
            return 1
        raise ValueError("ai+rew не входит в основную калибровку")

    @property
    def group_key(self) -> int:
        return self.id


def clean_markdown(text: str) -> str:
    """Убирает разметку Markdown, не меняя содержание текста.

    В сгенерированных текстах Ru-hard встречаются ``**заголовки**`` и
    markdown-заголовки. Их нужно убрать симметрично для всех классов, иначе
    модель может реагировать на разметку, а не на стиль текста.
    """

    cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    cleaned = cleaned.replace("**", "").replace("__", "")
    cleaned = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_genre(
    root: Path,
    genre: str = "scientific_texts",
    *,
    clean: bool = True,
) -> tuple[RuHardRecord, ...]:
    """Читает один жанр и проверяет целостность групп.

    Ожидается, что для каждого ``id`` есть ровно один human-, один ai- и один
    ai+rew-текст. Это позволяет делить выборку по ``id`` без утечки: производные
    варианты одного исходника всегда остаются в одной части.
    """

    if genre not in _GENRE_FILES:
        raise ValueError(f"неизвестный жанр {genre!r}; доступны: {', '.join(SUPPORTED_GENRES)}")

    by_source: dict[Source, list[RuHardRecord]] = {}
    for source, relative_path in _GENRE_FILES[genre].items():
        path = root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"файл датасета не найден: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"{path}: ожидался список записей")
        records: list[RuHardRecord] = []
        for row in payload:
            if not isinstance(row, dict):
                raise ValueError(f"{path}: запись должна быть объектом")
            record_id = row.get("id")
            text = row.get("text")
            if not isinstance(record_id, int) or not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}: некорректная запись {record_id!r}")
            records.append(
                RuHardRecord(
                    id=record_id,
                    text=clean_markdown(text) if clean else text.strip(),
                    source=source,
                    genre=genre,
                    origin=str(row.get("dataset") or ""),
                    generator=row.get("model"),
                    paraphrasing_type=row.get("paraphrasing_type"),
                )
            )
        if len({record.id for record in records}) != len(records):
            raise ValueError(f"{path}: повторяющиеся id")
        by_source[source] = records

    id_sets = {source: {record.id for record in records} for source, records in by_source.items()}
    common_ids = set.intersection(*id_sets.values())
    if not common_ids:
        raise ValueError(f"{genre}: нет общих id между human, ai и ai+rew")
    for source, ids in id_sets.items():
        if ids != common_ids:
            missing = sorted(common_ids - ids)[:5]
            extra = sorted(ids - common_ids)[:5]
            raise ValueError(
                f"{genre}/{source}: группы не совпадают; missing={missing}, extra={extra}"
            )

    records = [record for source in SOURCE_ORDER for record in by_source[source]]
    return tuple(sorted(records, key=lambda record: (record.id, SOURCE_ORDER[record.source])))


def select_groups(
    records: tuple[RuHardRecord, ...],
    *,
    limit_groups: int | None = None,
    seed: int = 0,
) -> tuple[RuHardRecord, ...]:
    """Детерминированно выбирает ограниченное число групп ``id``."""

    if limit_groups is not None and limit_groups < 1:
        raise ValueError("limit_groups должен быть не меньше 1")
    groups: dict[int, list[RuHardRecord]] = defaultdict(list)
    for record in records:
        groups[record.id].append(record)
    ids = sorted(groups)
    if limit_groups is not None and limit_groups < len(ids):
        rng = random.Random(seed)
        rng.shuffle(ids)
        ids = sorted(ids[:limit_groups])
    selected = [record for record_id in ids for record in groups[record_id]]
    return tuple(sorted(selected, key=lambda record: (record.id, SOURCE_ORDER[record.source])))


def assign_group_splits(
    records: tuple[RuHardRecord, ...],
    *,
    seed: int = 0,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> tuple[RuHardRecord, ...]:
    """Делит записи по группам ``id`` на train/validation/test."""

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction должен быть в интервале (0, 1)")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction должен быть в интервале [0, 1)")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train_fraction + validation_fraction должны быть меньше 1")

    group_ids = sorted({record.id for record in records})
    if len(group_ids) < 3:
        raise ValueError("для train/validation/test нужно минимум три группы id")

    rng = random.Random(seed)
    rng.shuffle(group_ids)
    count = len(group_ids)
    test_count = max(1, round(count * (1.0 - train_fraction - validation_fraction)))
    validation_count = max(1, round(count * validation_fraction))
    if test_count + validation_count >= count:
        validation_count = 1
        test_count = 1
    test_ids = set(group_ids[:test_count])
    validation_ids = set(group_ids[test_count : test_count + validation_count])
    split_by_id: dict[int, Split] = {}
    for record_id in group_ids:
        if record_id in test_ids:
            split_by_id[record_id] = "test"
        elif record_id in validation_ids:
            split_by_id[record_id] = "validation"
        else:
            split_by_id[record_id] = "train"
    return tuple(replace(record, split=split_by_id[record.id]) for record in records)


def split_counts(records: tuple[RuHardRecord, ...]) -> dict[str, dict[str, int]]:
    """Количество записей по split и source для отчёта."""

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        counts[str(record.split)][record.source] += 1
    return {split: dict(counter) for split, counter in sorted(counts.items())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/ru-hard-detection"))
    parser.add_argument("--genre", choices=SUPPORTED_GENRES, default="scientific_texts")
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    records = load_genre(args.root, args.genre)
    records = select_groups(records, limit_groups=args.limit_groups, seed=args.seed)
    records = assign_group_splits(records, seed=args.seed)
    counts = Counter(record.source for record in records)
    print(f"Жанр: {args.genre}; групп: {len({record.id for record in records})}")
    print(
        f"Записей: {len(records)}; "
        + ", ".join(f"{source}={counts[source]}" for source in SOURCE_ORDER)
    )
    print("Split/source:", json.dumps(split_counts(records), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
