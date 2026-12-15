# WonderfulCureSUCH

[![CI](https://github.com/FQingLars/WonderfulCureSUCH/actions/workflows/ci.yml/badge.svg)](https://github.com/FQingLars/WonderfulCureSUCH/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Статистический анализатор курсовых и научных работ. Считает перплексию,
энтропию, ранговые метрики, кривизну логарифма правдоподобия и burstiness по
тексту, используя локальную языковую модель Hugging Face.

Анализатор выдаёт сырые метрики, статистику по предложениям, предупреждения и
эмпирическую оценку AI-похожести. Бинарного вердикта «ИИ/человек» нет;
калиброванная вероятность для распределения Ru-hard доступна опционально через
`--calibration` и не является универсальным доказательством авторства.

## Возможности

- чтение `TXT`, `DOCX` и `PDF`;
- локальный скоринг causal LM без обращения к внешнему API;
- пять метрик и статистика по предложениям;
- эмпирическая шкала AI-похожести с нечёткими уровнями;
- нативная подсветка предложений в исходных `DOCX` и `PDF`;
- консольный отчёт, JSON и PNG-визуализация;
- работа на CPU; GPU используется автоматически, если доступен.

## Требования

- Python 3.12+;
- [uv](https://docs.astral.sh/uv/);
- свободное место под модель (скачанные веса Qwen2.5-0.5B занимают около 1 ГБ).

## Установка

Из корня репозитория:

```bash
uv sync
```

`uv` создаст `.venv` и установит зависимости, включая CPU-сборку PyTorch.

## Быстрый старт

### 1. Скачать модель

Модель хранится локально в каталоге `models/`, а не в глобальном кеше
Hugging Face.

```bash
uv run wonderful-cure download-model Qwen/Qwen2.5-0.5B
```

Можно указать ревизию:

```bash
uv run wonderful-cure download-model Qwen/Qwen2.5-0.5B --revision main
```

### 2. Проанализировать документ

```bash
uv run wonderful-cure analyze path/to/work.pdf \
  --model Qwen/Qwen2.5-0.5B \
  --json-out reports/work.json \
  --png-out reports/work.png \
  --marked-out reports/work-marked.pdf
```

Если модель уже скачана и нужно запретить обращения к сети:

```bash
uv run wonderful-cure analyze path/to/work.docx \
  --model Qwen/Qwen2.5-0.5B \
  --local-files-only \
  --json-out reports/work.json \
  --png-out reports/work.png \
  --marked-out reports/work-marked.docx
```

### 3. Посмотреть результат

В консоль выводится сводка:

```text
Файл: path/to/work.pdf
Формат: pdf; символов: 80578; предложений: 592
Модель: Qwen/Qwen2.5-0.5B (cpu, float32); окно: 512, stride: 128
Перплексия: 10.4921 (NLL: 2.3506, токенов: 28830)
Энтропия: 2.3167 (норм.: 0.1942)
Ранг: средний 150.39, медиана 1.00, top-1 52.4%, top-10 78.8%, top-100 92.8%
Кривизна: |mean| 4.7209, mean -0.0407, triplets 27646
Burstiness: CV NLL 0.3668, предложений 590

Эмпирическая оценка AI-похожести: 0.58 / 1.00  [###########---------]  средневероятно
Нечёткие уровни: средневероятно 69.4%, вероятно ИИ 30.6%
Важно: это эмпирическая эвристика, не доказательство авторства.
```

JSON-отчёт содержит те же данные в машиночитаемом виде. PNG-файл — шкалу-якорь,
профиль сигналов и таблицу компонентов. `--marked-out` сохраняет копию исходного
`DOCX`/`PDF` с подсветкой предложений и не меняет оригинал.

## Поддерживаемые форматы

| Формат | Что извлекается | Нативная разметка |
|---|---|---|
| `TXT` | текст с автоопределением кодировки (UTF-8, CP1251, CP866 и др.) | нет |
| `DOCX` | абзацы и таблицы | да, заливка фрагментов текста |
| `PDF` | текстовый слой страниц через `pdfplumber` | да, highlight-аннотации |

PDF без текстового слоя (сканы) не распознаётся: для него нужен отдельный OCR.
Нативная разметка поддерживается только для `DOCX` и `PDF`; для `TXT` флаг
`--marked-out` завершится ошибкой с объяснением.

## Команды CLI

```bash
uv run wonderful-cure --help
uv run wonderful-cure analyze --help
uv run wonderful-cure download-model --help
```

### `analyze`

```text
uv run wonderful-cure analyze PATH [OPTIONS]
```

| Опция | Назначение |
|---|---|
| `PATH` | `TXT`, `DOCX` или `PDF` с анализируемым текстом |
| `-c, --config PATH` | TOML-конфигурация |
| `--model TEXT` | Hugging Face repo id или путь к локальной модели |
| `--revision TEXT` | ветка, тег или commit модели |
| `--device` | `auto`, `cpu`, `cuda` или `mps`; по умолчанию `auto` |
| `--dtype` | `auto`, `float32`, `float16` или `bfloat16`; `auto` выбирает BF16 на CUDA и CPU с AVX512-BF16, иначе float32 |
| `--max-context-tokens INT` | размер окна скоринга, по умолчанию `512` |
| `--stride-tokens INT` | перекрытие окон, по умолчанию `128` |
| `--local-files-only` | не обращаться к сети; модель должна быть скачана |
| `--trust-remote-code` | разрешить custom code из модели |
| `--min-sentence-tokens INT` | минимум токенов для burstiness, по умолчанию `3` |
| `--min-marked-tokens INT` | минимум токенов для оценки предложения при разметке, по умолчанию `8` |
| `-o, --json-out PATH` | записать JSON-отчёт |
| `--png-out PATH` | записать PNG-визуализацию |
| `--calibration PATH` | применить JSON-артефакт калибровки к документному индексу |
| `--marked-out PATH` | сохранить `DOCX`/`PDF` с подсветкой предложений |
| `-q, --quiet` | не печатать сводку в консоль |
| `-v, --verbose` | подробный лог |

Параметры CLI переопределяют значения из конфигурационного файла.

`dtype = "auto"` на CPU выбирает `bfloat16`, если процессор поддерживает AVX512-BF16, иначе `float32`. На CUDA выбирается `bfloat16` или `float16`. Для строгого воспроизведения используйте `--dtype float32`.

### `download-model`

```text
uv run wonderful-cure download-model MODEL [OPTIONS]
```

| Опция | Назначение |
|---|---|
| `MODEL` | Hugging Face repo id, например `Qwen/Qwen2.5-0.5B` |
| `--revision TEXT` | ветка, тег или commit; по умолчанию `main` |
| `--local-dir PATH` | каталог моделей; по умолчанию `models` |
| `--force` | перекачать файлы заново |

## Конфигурация

Пример — `config.example.toml`:

```toml
[model]
name = "Qwen/Qwen2.5-0.5B"
revision = "main"
local_dir = "models"
device = "auto"
dtype = "auto"
max_context_tokens = 512
stride_tokens = 128
local_files_only = false
trust_remote_code = false

[analysis]
min_sentence_tokens = 3
min_marked_tokens = 8
```

Запуск с конфигом:

```bash
uv run wonderful-cure analyze path/to/work.txt --config config.toml
```

`stride_tokens` должен быть меньше `max_context_tokens`. Для слабой машины
можно уменьшить окно, например до `256`/`64`, но это может снизить качество
оценки на длинных документах.

## Модели и офлайн-режим

Модели лежат в:

```text
models/<repo-id>/<revision>/
```

Символ `/` в repo id заменяется на `--`:

```text
models/Qwen--Qwen2.5-0.5B/main
models/sshleifer--tiny-gpt2/main
```

Содержимое `models/` не коммитится, кроме `models/README.md`. Скорер по
умолчанию берёт модель из этого каталога. Если модели нет, а
`--local-files-only` не указан, она будет скачана при первом запуске.

Для быстрой проверки без большой модели:

```bash
uv run wonderful-cure download-model sshleifer/tiny-gpt2
```

Такая модель подходит только для smoke-тестов: её оценки не имеют
содержательного смысла.

## Эмпирическая интерпретация

Поверх сырых метрик строится индекс `0…1` и нечёткая классификация:

- «признаки ИИ не выражены»;
- «маловероятно ИИ»;
- «средневероятно»;
- «вероятно ИИ»;
- «наиболее вероятно ИИ».

Принадлежности уровней треугольные, с шагом `0.25`; в консоли показываются две
старшие. Ориентиры и веса:

| Сигнал | Человеческий якорь (0) | ИИ-якорь (1) | Шкала | Вес |
|---|---:|---:|---|---:|
| Перплексия | 30.0 | 5.0 | log | 0.30 |
| Нормированная энтропия | 0.40 | 0.10 | linear | 0.20 |
| Средний ранг | 500.0 | 10.0 | log | 0.15 |
| Top-1 | 0.30 | 0.70 | linear | 0.15 |
| Burstiness (CV NLL) | 0.70 | 0.20 | linear | 0.20 |

Кривизна в индекс не входит и показывается справочно. Метод версионируется
константой `empirical-ai-likeness-v1` в `src/wonderful_cure/domain/interpretation.py`.

Это **не калиброванная вероятность, не процент авторства и не доказательство
использования ИИ**. Шкала нужна для наглядной интерпретации метрик; для
вероятностного вывода требуется обучение на размеченных данных.

## Калиброванная вероятность

Флаг `--calibration PATH` применяет к документному индексу JSON-артефакт,
обученный на `Ru-hard-detection-dataset`. В репозитории лежат два артефакта:

- `calibration/artifacts/ru-hard-human-vs-ai.json` — цель «человек против
  сгенерированного ИИ-текста»;
- `calibration/artifacts/ru-hard-human-vs-any-ai.json` — цель «человек против
  любого ИИ-участия», включая перефразированные `ai+rew`.

```bash
uv run wonderful-cure analyze path/to/work.pdf \
  --model Qwen/Qwen2.5-0.5B \
  --calibration calibration/artifacts/ru-hard-human-vs-any-ai.json \
  --json-out reports/work.json \
  --png-out reports/work.png
```

В консоль и JSON добавляется калиброванная вероятность с версией метода,
целью, датасетом и дисклеймером. Она отображается и на PNG рядом со шкалой
эмпирического индекса. Без флага `--calibration` отчёт остаётся эмпирическим
(`"calibration": null`), а артефакт не применяется автоматически.

Вероятность относится к распределению Ru-hard (русскоязычные научные тексты и
та же модель) и не является универсальной вероятностью авторства. Для
перефразированных текстов используйте только артефакт `human-vs-any-ai` и
учитывайте его ограничения из [`calibration/README.md`](calibration/README.md).

## Нативная разметка предложений

Флаг `--marked-out` сохраняет копию исходного `DOCX` или `PDF` с подсветкой
предложений:

```bash
uv run wonderful-cure analyze path/to/work.pdf \
  --model Qwen/Qwen2.5-0.5B \
  --marked-out reports/work-marked.pdf
```

Цвета соответствуют нечётким уровням:

- зелёный — признаки ИИ не выражены;
- светло-зелёный — маловероятно ИИ;
- жёлтый — средневероятно;
- оранжевый — вероятно ИИ;
- красный — наиболее вероятно ИИ;
- серый — недостаточно токенов.

Предложения короче `--min-marked-tokens` (по умолчанию `8`) не оцениваются и
помечаются серым. Для предложения используются те же ориентиры, что и для
документа, но без burstiness: веса перплексии, энтропии, среднего ранга и top-1
перенормированы в `0.375 / 0.25 / 0.1875 / 0.1875`. Версия метода —
`empirical-ai-likeness-sentence-v1`.

- **DOCX**: оригинальный файл открывается заново, исходное форматирование,
  таблицы и структура сохраняются; заливка добавляется к фрагментам запусков
  через `w:shd`. Размечается только текст, который извлекает читатель `DOCX`.
- **PDF**: страницы не пересобираются; в копию добавляются стандартные
  highlight-аннотации с подсказкой (оценка и уровень). Если предложение или
  страницу не удалось надёжно сопоставить с координатами, она пропускается с
  предупреждением.
- **TXT**: нативная разметка не поддерживается — команда завершится ошибкой с
  объяснением. Используйте `--json-out` или `--png-out`.

Разметка предложений — ещё более шумный эвристический сигнал, чем оценка
документа: короткие предложения, библиография, URL, даты и формулы могут
получать высокие оценки, а специализированный технический текст — низкие.
Не используйте подсветку как доказательство авторства.

## JSON-отчёт

Текущая схема — `schema_version = 4`. Основные ключи:

- `document` — файл, формат, число символов и предложений;
- `model` — модель, устройство, окно, stride;
- `metrics` — пять метрик;
- `sentence_stats` — статистика по предложениям;
- `sentence_interpretations` — оценка каждого предложения, его нечёткие уровни и
  компоненты; для коротких предложений `status = "insufficient_tokens"` и
  `score = null`;
- `calibration` — результат применения `--calibration`: вероятность, метод,
  цель, датасет и дисклеймер; `null`, если флаг не передан;
- `warnings` — предупреждения чтения, скоринга и разметки;
- `empirical_interpretation` — индекс, уровни, компоненты и дисклеймер.

Фрагмент:

```json
{
  "schema_version": 4,
  "empirical_interpretation": {
    "method_version": "empirical-ai-likeness-v1",
    "score": 0.58,
    "primary_level": {
      "key": "medium",
      "label": "средневероятно"
    }
  },
  "calibration": {
    "probability": 0.72,
    "method_version": "ru-hard-human-vs-ai-platt-v2",
    "selected_method": "platt",
    "target": "human_vs_ai",
    "target_label": "человек против сгенерированного ИИ-текста",
    "dataset": "CoffeBank/Ru-hard-detection-dataset",
    "disclaimer": "Калибровка обучена на подвыборке Ru-hard-detection-dataset..."
  },
  "sentence_interpretations": [
    {
      "index": 0,
      "status": "scored",
      "score": 0.71,
      "primary_level": {
        "key": "likely",
        "label": "вероятно ИИ"
      }
    },
    {
      "index": 1,
      "status": "insufficient_tokens",
      "score": null,
      "primary_level": null
    }
  ]
}
```

JSON пишется в UTF-8 с `ensure_ascii=false`.

## Разработка

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

`uv run pytest` по умолчанию исключает маркер `slow`. Интеграционный тест с
реальной моделью запускается отдельно:

```bash
uv run wonderful-cure download-model sshleifer/tiny-gpt2
uv run pytest -m slow
```

Если модель не скачана, slow-тест пропускается.

### Замеры производительности

Полный прогон с таймингами по этапам:

```bash
uv run python benchmarks/benchmark_analysis.py path/to/work.pdf \
  --model Qwen/Qwen2.5-0.5B \
  --local-files-only \
  --repeat 2 \
  --json-out reports/benchmark.json
```

Подробнее — [`benchmarks/README.md`](benchmarks/README.md). Замеры зависят от
железа и настроек модели; сравнивайте их только в одинаковых условиях.

### Эксперимент с фильтром Калмана

Исследовательский эксперимент по разделению сигнала и шума в последовательностях
оценок предложений (не калибровка и не часть основного CLI):

```bash
uv run python calibration/kalman_experiment.py --seed 0 \
  --json-out reports/kalman-experiment.json
```

Чистая математика фильтра и сглаживателя лежит в
`src/wonderful_cure/domain/sequence.py`; описание модели, метрик и ограничений —
в [`calibration/README.md`](calibration/README.md).

Отдельный эксперимент проверяет адаптацию `Q/R` по скользящим окнам — по
локальному правдоподобию, корреляционной картине и банку конфигураций:

```bash
uv run python calibration/kalman_adaptive_experiment.py --seed 0 \
  --json-out reports/kalman-adaptive-experiment.json
```

В синтетическом замере корреляционная оценка не дала выигрыша по RMSE;
наиболее сбалансированным оказался вариант с локальным правдоподобием. Фильтр
по-прежнему не входит в основной CLI.

### Калибровка на Ru-hard

Калибровка эмпирического индекса на выборке
[`Ru-hard-detection-dataset`](https://github.com/CoffeBank/Ru-hard-detection-dataset):
120 групп `scientific_texts` для групповой 5-fold CV, внешняя проверка на 60
группах `news` и 60 группах `essay`. Обучаются два артефакта: `human_vs_ai`
(человек против сгенерированного ИИ-текста) и `human_vs_any_ai` (человек против
любого ИИ-участия, включая перефраз `ai+rew`). Датасет в репозиторий не
коммитится.

```bash
uv run python -m calibration.extract_features \
  --root datasets/ru-hard-detection --genre scientific_texts \
  --limit-groups 120 --seed 0 \
  --output reports/ru-hard-features-120.jsonl \
  --model Qwen/Qwen2.5-0.5B --local-files-only

uv run python -m calibration.extract_features \
  --root datasets/ru-hard-detection --genre news \
  --limit-groups 60 --seed 0 \
  --output reports/ru-hard-features-news-60.jsonl \
  --model Qwen/Qwen2.5-0.5B --local-files-only

uv run python -m calibration.extract_features \
  --root datasets/ru-hard-detection --genre essay \
  --limit-groups 60 --seed 0 \
  --output reports/ru-hard-features-essay-60.jsonl \
  --model Qwen/Qwen2.5-0.5B --local-files-only

uv run python -m calibration.fit_calibration \
  --features reports/ru-hard-features-120.jsonl \
  --external-features reports/ru-hard-features-news-60.jsonl \
  --external-features reports/ru-hard-features-essay-60.jsonl \
  --output-dir calibration/artifacts \
  --seed 0 --folds 5 --bootstrap 200
```

На out-of-fold научных текстах выбран Platt для обеих целей: `human_vs_ai` —
ROC-AUC `0.950`, Brier `0.089`, ECE `0.040`; `human_vs_any_ai` — ROC-AUC
`0.807`, Brier `0.169`, ECE `0.077`, причём по перефразированным `ai+rew` AUC
всего `0.665`. На внешних жанрах прямой ИИ-текст ещё разделяется (AUC `0.81`
news, `0.91` essay), но калибровка хуже, а перефраз почти не отличается от
человека (`news` AUC `0.54`, `essay` `0.61`). Подробные таблицы, ограничения и
дисклеймер — в [`calibration/README.md`](calibration/README.md).

## Структура проекта

```text
src/wonderful_cure/
├── domain/          # модели, метрики, интерпретация, калибровка, sequence
├── application/     # порты и сценарий анализа
├── infrastructure/  # читатели, HF-скоринг, отчёты, PNG, разметка, загрузка калибровки
├── config.py        # TOML-конфигурация на Pydantic
└── cli.py           # CLI и сборка зависимостей
tests/               # быстрые тесты и slow-интеграция
benchmarks/          # замеры полного сценария анализа
calibration/         # офлайн-эксперименты и калибровка на Ru-hard
models/              # локальные модели, не коммитятся
reports/             # результаты анализа, не коммитятся
```

Поток данных:

```text
DocumentReader → нормализация → сегментация → Document
→ HfTokenScorer → ScoredDocument → метрики → AnalysisReport
→ эмпирическая интерпретация → интерпретация предложений
→ опциональная калибровка (--calibration)
→ консоль / JSON / PNG / размеченный DOCX или PDF
```

## Ограничения

- Скоринг на CPU может быть медленным на длинных документах.
- Сканы PDF без текстового слоя требуют OCR, которого пока нет.
- Эмпирическая шкала не является калиброванной вероятностью.
- Калиброванная вероятность (`--calibration`) относится к распределению Ru-hard
  (русскоязычные научные тексты и та же модель); на других жанрах и вне корпуса
  она может быть сильно смещена. Перефразированные тексты (`ai+rew`) остаются
  слабым местом даже у артефакта `human-vs-any-ai`.
- Документ оценивается целиком; доля отдельных AI-фрагментов не вычисляется.
- Подсветка предложений — шумная эвристика; библиография, URL, даты и формулы
  могут получать высокие оценки.
- В PDF сложная вёрстка, колонки, переносы и формулы могут не сопоставиться с
  координатами — такие фрагменты пропускаются с предупреждением.
- В DOCX размечается только текст, извлечённый читателем (абзацы и таблицы);
  текст в фигурах, колонтитулах и надписях может не размечаться.
- Для сравнения работ используйте одну и ту же модель и настройки окна.

## Лицензия

MIT. См. [LICENSE](LICENSE).
