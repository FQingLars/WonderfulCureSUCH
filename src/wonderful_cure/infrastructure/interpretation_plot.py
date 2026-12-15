"""PNG visualisation of the empirical interpretation.

Matplotlib is imported lazily so that ordinary analysis runs do not pay for it
unless ``--png-out`` is used.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

from wonderful_cure.domain.models import (
    AnalysisReport,
    CalibrationResult,
    EmpiricalInterpretation,
    InterpretationComponent,
)
from wonderful_cure.errors import ReportError
from wonderful_cure.infrastructure.formatting import format_number, format_percent

_LEVEL_COLORS = ("#2c7bb6", "#7fb3d5", "#f4d03f", "#f39c12", "#c0392b")
_ACCENT = "#2c7bb6"
_MUTED = "#666666"
_GRID = "#d9d9d9"


def _draw_gauge(
    ax: object,
    interpretation: EmpiricalInterpretation,
    calibration: CalibrationResult | None = None,
) -> None:
    from matplotlib.patches import Circle, FancyArrowPatch, Wedge

    gauge = ax
    gauge.set_xlim(-1.18, 1.18)  # type: ignore[attr-defined]
    gauge.set_ylim(-0.78 if calibration is not None else -0.58, 1.18)  # type: ignore[attr-defined]
    gauge.set_aspect("equal")  # type: ignore[attr-defined]
    gauge.axis("off")  # type: ignore[attr-defined]

    segments = len(_LEVEL_COLORS)
    segment_angle = 180.0 / segments
    for index, color in enumerate(_LEVEL_COLORS):
        theta1 = 180.0 - (index + 1) * segment_angle
        theta2 = 180.0 - index * segment_angle
        gauge.add_patch(  # type: ignore[attr-defined]
            Wedge(
                (0.0, 0.0),
                1.0,
                theta1,
                theta2,
                width=0.28,
                facecolor=color,
                edgecolor="white",
                linewidth=2.0,
            )
        )

    gauge.add_patch(  # type: ignore[attr-defined]
        Wedge((0.0, 0.0), 0.72, 0.0, 180.0, facecolor="white", edgecolor="none")
    )
    gauge.text(  # type: ignore[attr-defined]
        -1.12, 0.02, "0.00", ha="right", va="center", fontsize=9, color=_MUTED
    )
    gauge.text(  # type: ignore[attr-defined]
        1.12, 0.02, "1.00", ha="left", va="center", fontsize=9, color=_MUTED
    )
    gauge.text(  # type: ignore[attr-defined]
        0.0, 1.13, "0.50", ha="center", va="bottom", fontsize=9, color=_MUTED
    )

    angle = math.pi * (1.0 - interpretation.score)
    needle_x = 0.90 * math.cos(angle)
    needle_y = 0.90 * math.sin(angle)
    gauge.add_patch(  # type: ignore[attr-defined]
        FancyArrowPatch(
            (0.0, 0.0),
            (needle_x, needle_y),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=3.0,
            color="#222222",
            shrinkA=0.0,
            shrinkB=0.0,
        )
    )
    gauge.add_patch(  # type: ignore[attr-defined]
        Circle((0.0, 0.0), 0.045, facecolor="#222222", edgecolor="none")
    )

    gauge.text(  # type: ignore[attr-defined]
        0.0,
        -0.15,
        f"{interpretation.score:.2f} / 1.00",
        ha="center",
        va="center",
        fontsize=28,
        fontweight="bold",
        color="#222222",
    )
    gauge.text(  # type: ignore[attr-defined]
        0.0,
        -0.34,
        interpretation.primary_level_label,
        ha="center",
        va="center",
        fontsize=13,
        color="#222222",
    )

    top_levels = sorted(
        interpretation.levels,
        key=lambda level: level.membership,
        reverse=True,
    )[:2]
    membership_text = " · ".join(
        f"{level.label} {format_percent(level.membership)}" for level in top_levels
    )
    gauge.text(  # type: ignore[attr-defined]
        0.0,
        -0.50,
        membership_text,
        ha="center",
        va="center",
        fontsize=8.5,
        color=_MUTED,
    )
    if calibration is not None:
        gauge.text(  # type: ignore[attr-defined]
            0.0,
            -0.69,
            (
                "Калиброванная вероятность: "
                f"{format_percent(calibration.probability)} "
                f"({calibration.probability:.3f})"
            ),
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=_ACCENT,
        )


def _draw_radar(
    ax: object,
    interpretation: EmpiricalInterpretation,
) -> None:
    components = interpretation.components
    count = len(components)
    angles = [2.0 * math.pi * index / count for index in range(count)]
    closed_angles = [*angles, angles[0]]
    values = [component.score for component in components]
    closed_values = [*values, values[0]]
    labels = [component.label for component in components]

    radar = ax
    radar.plot(closed_angles, closed_values, color=_ACCENT, linewidth=2.0)  # type: ignore[attr-defined]
    radar.fill(closed_angles, closed_values, color=_ACCENT, alpha=0.20)  # type: ignore[attr-defined]
    radar.scatter(angles, values, color=_ACCENT, s=26, zorder=3)  # type: ignore[attr-defined]
    radar.set_xticks(angles)  # type: ignore[attr-defined]
    radar.set_xticklabels(labels, fontsize=9)  # type: ignore[attr-defined]
    radar.set_ylim(0.0, 1.0)  # type: ignore[attr-defined]
    radar.set_yticks([0.25, 0.50, 0.75, 1.00])  # type: ignore[attr-defined]
    radar.set_yticklabels(  # type: ignore[attr-defined]
        ["0.25", "0.50", "0.75", "1.00"],
        fontsize=7,
        color=_MUTED,
    )
    radar.grid(color=_GRID, linewidth=0.8)  # type: ignore[attr-defined]
    radar.spines["polar"].set_color(_GRID)  # type: ignore[attr-defined]
    radar.tick_params(axis="x", pad=14)  # type: ignore[attr-defined]
    radar.set_title(  # type: ignore[attr-defined]
        "Профиль сигналов",
        fontsize=13,
        pad=24,
        color="#222222",
    )


def _format_component_raw(component: InterpretationComponent) -> str:
    if component.key == "rank_top1":
        return format_percent(component.raw)
    if component.key in {"perplexity", "rank_mean"}:
        return format_number(component.raw, digits=2)
    return format_number(component.raw)


def _draw_component_table(
    ax: object,
    interpretation: EmpiricalInterpretation,
) -> None:
    from matplotlib.patches import Rectangle

    table = ax
    table.set_xlim(0.0, 1.0)  # type: ignore[attr-defined]
    table.set_ylim(0.0, 1.0)  # type: ignore[attr-defined]
    table.axis("off")  # type: ignore[attr-defined]

    header_y = 0.95
    table.text(  # type: ignore[attr-defined]
        0.0, header_y, "Сигнал", fontsize=8, fontweight="bold", color=_MUTED, va="top"
    )
    table.text(  # type: ignore[attr-defined]
        0.27, header_y, "Значение", fontsize=8, fontweight="bold", color=_MUTED, va="top"
    )
    table.text(  # type: ignore[attr-defined]
        0.42,
        header_y,
        "AI-похожесть",
        fontsize=8,
        fontweight="bold",
        color=_MUTED,
        va="top",
    )
    table.text(  # type: ignore[attr-defined]
        0.84, header_y, "Вес", fontsize=8, fontweight="bold", color=_MUTED, va="top"
    )

    for index, component in enumerate(interpretation.components):
        y = 0.76 - index * 0.155
        table.text(  # type: ignore[attr-defined]
            0.0, y, component.label, fontsize=8.5, color="#222222", va="center"
        )
        table.text(  # type: ignore[attr-defined]
            0.27,
            y,
            _format_component_raw(component),
            fontsize=8.5,
            color="#222222",
            va="center",
        )
        table.add_patch(  # type: ignore[attr-defined]
            Rectangle(
                (0.42, y - 0.035),
                0.30,
                0.07,
                facecolor="#eeeeee",
                edgecolor="none",
            )
        )
        table.add_patch(  # type: ignore[attr-defined]
            Rectangle(
                (0.42, y - 0.035),
                0.30 * component.score,
                0.07,
                facecolor=_ACCENT,
                edgecolor="none",
            )
        )
        table.text(  # type: ignore[attr-defined]
            0.74,
            y,
            format_percent(component.score),
            fontsize=8.5,
            color="#222222",
            va="center",
        )
        table.text(  # type: ignore[attr-defined]
            0.84,
            y,
            format_percent(component.weight),
            fontsize=8.5,
            color=_MUTED,
            va="center",
        )


def write_interpretation_png(
    report: AnalysisReport,
    interpretation: EmpiricalInterpretation,
    path: Path,
) -> None:
    """Render a self-contained PNG with a gauge and a radar chart."""

    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ReportError("для PNG-отчёта не установлен matplotlib") from exc

    figure = Figure(figsize=(12.0, 8.0), dpi=160, facecolor="white")
    FigureCanvasAgg(figure)

    document_name = Path(report.document.source).name or report.document.source
    token_count = report.metric("perplexity").values.get("token_count", "n/a")
    figure.text(
        0.05,
        0.95,
        "Эмпирическая оценка AI-похожести",
        fontsize=22,
        fontweight="bold",
        color="#222222",
        ha="left",
        va="top",
    )
    figure.text(
        0.05,
        0.905,
        f"{document_name} · {report.model.name} · токенов: {format_number(token_count)}",
        fontsize=10,
        color=_MUTED,
        ha="left",
        va="top",
    )

    gauge_axes = figure.add_axes((0.035, 0.33, 0.40, 0.54))
    _draw_gauge(gauge_axes, interpretation, report.calibration)

    radar_axes = figure.add_axes((0.48, 0.33, 0.46, 0.54), projection="polar")
    _draw_radar(radar_axes, interpretation)

    table_axes = figure.add_axes((0.05, 0.075, 0.90, 0.20))
    _draw_component_table(table_axes, interpretation)

    curvature = report.metric("curvature").values
    curvature_text = (
        "Кривизна (справочно, не входит в индекс): "
        f"|mean| {format_number(curvature.get('mean_abs'))}; "
        f"mean {format_number(curvature.get('mean_signed'))}; "
        f"triplets {format_number(curvature.get('triplet_count'))}"
    )
    figure.text(0.05, 0.052, curvature_text, fontsize=9, color=_MUTED, ha="left")

    disclaimer = textwrap.fill(interpretation.disclaimer, width=145)
    figure.text(
        0.05,
        0.018,
        disclaimer,
        fontsize=8,
        color="#777777",
        ha="left",
        va="bottom",
    )

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, format="png", facecolor="white")
    except OSError as exc:
        raise ReportError(f"не удалось записать PNG-отчёт: {path}") from exc
    finally:
        figure.clear()
