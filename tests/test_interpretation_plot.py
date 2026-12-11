from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.factories import metric_report
from wonderful_cure.domain.interpretation import interpret_empirically
from wonderful_cure.errors import ReportError
from wonderful_cure.infrastructure.interpretation_plot import write_interpretation_png


def test_png_writer_creates_valid_png(tmp_path: Path) -> None:
    report = metric_report()
    interpretation = interpret_empirically(report)
    path = tmp_path / "nested" / "interpretation.png"

    write_interpretation_png(replace(report, interpretation=interpretation), interpretation, path)

    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) > 10_000


def test_png_writer_wraps_write_errors(tmp_path: Path) -> None:
    report = metric_report()
    interpretation = interpret_empirically(report)
    path = tmp_path / "directory"
    path.mkdir()

    with pytest.raises(ReportError, match="PNG-отчёт"):
        write_interpretation_png(
            replace(report, interpretation=interpretation), interpretation, path
        )
