from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from docx import Document as create_docx
from typer.testing import CliRunner

from tests.factories import model_info
from wonderful_cure import cli
from wonderful_cure.config import ModelConfig
from wonderful_cure.domain.models import Document, ScoredDocument, TokenScore
from wonderful_cure.errors import ConfigurationError, ReportError


class FakeScorer:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def score(self, document: Document) -> ScoredDocument:
        tokens: list[TokenScore] = []
        token_index = 0
        for sentence in document.sentences:
            for offset in range(3):
                start = sentence.start + offset
                tokens.append(
                    TokenScore(
                        index=token_index,
                        token_id=token_index,
                        text=document.text[start : start + 1],
                        start=start,
                        end=start + 1,
                        sentence_index=sentence.index,
                        logprob=-0.5,
                        rank=1,
                        entropy=1.0,
                    )
                )
                token_index += 1
        return ScoredDocument(
            document=document,
            tokens=tuple(tokens),
            model=model_info(),
            window_count=1,
        )


def _build_config(**overrides: object) -> object:
    values: dict[str, object] = {
        "config_path": None,
        "model": None,
        "revision": None,
        "device": None,
        "dtype": None,
        "max_context_tokens": None,
        "stride_tokens": None,
        "local_files_only": False,
        "trust_remote_code": False,
        "min_sentence_tokens": None,
        "min_marked_tokens": None,
    }
    values.update(overrides)
    return cli._build_config(**values)  # type: ignore[arg-type]


def test_build_config_applies_cli_overrides() -> None:
    config = _build_config(
        model="test/model",
        revision="v1",
        device="cpu",
        dtype="float32",
        max_context_tokens=64,
        stride_tokens=16,
        local_files_only=True,
        trust_remote_code=True,
        min_sentence_tokens=2,
        min_marked_tokens=4,
    )

    assert config.model.name == "test/model"  # type: ignore[attr-defined]
    assert config.model.revision == "v1"  # type: ignore[attr-defined]
    assert config.model.device == "cpu"  # type: ignore[attr-defined]
    assert config.model.dtype == "float32"  # type: ignore[attr-defined]
    assert config.model.max_context_tokens == 64  # type: ignore[attr-defined]
    assert config.model.stride_tokens == 16  # type: ignore[attr-defined]
    assert config.model.local_files_only is True  # type: ignore[attr-defined]
    assert config.model.trust_remote_code is True  # type: ignore[attr-defined]
    assert config.analysis.min_sentence_tokens == 2  # type: ignore[attr-defined]
    assert config.analysis.min_marked_tokens == 4  # type: ignore[attr-defined]


def test_build_config_rejects_stride_not_smaller_than_window() -> None:
    with pytest.raises(ConfigurationError, match="некорректные параметры"):
        _build_config(max_context_tokens=8, stride_tokens=8)


def test_cli_analyze_writes_json_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "doc.txt"
    source.write_text("Привет мир. Это тест.", encoding="utf-8")
    output = tmp_path / "report.json"
    monkeypatch.setattr(cli, "HfTokenScorer", FakeScorer)

    result = CliRunner().invoke(
        cli.app,
        ["analyze", str(source), "--quiet", "--json-out", str(output)],
    )

    assert result.exit_code == 0, result.output
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["schema_version"] == 4
    assert data["empirical_interpretation"]["primary_level"]["label"]
    assert data["calibration"] is None
    assert len(data["sentence_interpretations"]) == 2
    assert data["document"]["source"] == str(source)
    assert data["document"]["format"] == "txt"
    assert set(data["metrics"]) == {
        "perplexity",
        "entropy",
        "rank",
        "curvature",
        "burstiness",
    }
    assert data["metrics"]["perplexity"]["token_count"] == 6


def test_cli_analyze_prints_console_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "doc.txt"
    source.write_text("Привет мир. Это тест.", encoding="utf-8")
    monkeypatch.setattr(cli, "HfTokenScorer", FakeScorer)

    result = CliRunner().invoke(cli.app, ["analyze", str(source)])

    assert result.exit_code == 0, result.output
    assert "Перплексия:" in result.output
    assert "Burstiness:" in result.output
    assert "Эмпирическая оценка AI-похожести:" in result.output


def test_cli_analyze_writes_png_chart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "doc.txt"
    source.write_text("Привет мир. Это тест.", encoding="utf-8")
    output = tmp_path / "chart.png"
    monkeypatch.setattr(cli, "HfTokenScorer", FakeScorer)

    result = CliRunner().invoke(
        cli.app,
        ["analyze", str(source), "--quiet", "--png-out", str(output)],
    )

    assert result.exit_code == 0, result.output
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_cli_analyze_writes_marked_docx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "doc.docx"
    doc = create_docx()
    doc.add_paragraph("Привет мир. Это тест.")
    doc.save(source)
    output = tmp_path / "marked.docx"
    monkeypatch.setattr(cli, "HfTokenScorer", FakeScorer)

    result = CliRunner().invoke(
        cli.app,
        [
            "analyze",
            str(source),
            "--quiet",
            "--min-marked-tokens",
            "1",
            "--marked-out",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    with zipfile.ZipFile(output) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    assert "w:shd" in xml
    assert any(
        color in xml for color in ("C8E6C9", "DCEDC8", "FFF59D", "FFCC80", "EF9A9A", "E0E0E0")
    )


def test_main_exits_with_clear_code_on_analysis_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail() -> None:
        raise ReportError("понятная ошибка")

    monkeypatch.setattr(cli, "app", fail)

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
