from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from cs336_scaling.analysis.power_law import PowerLawFit


@dataclass(frozen=True)
class PlotPoint:
    x: float
    y: float
    label: str


def write_power_law_svg(
    path: str | Path,
    *,
    title: str,
    x_label: str,
    y_label: str,
    points: Iterable[PlotPoint],
    fit: PowerLawFit,
    x_min: float,
    x_max: float,
    width: int = 920,
    height: int = 620,
) -> None:
    points_tuple = tuple(points)
    if not points_tuple:
        raise ValueError("at least one point is required")
    if x_min <= 0 or x_max <= 0 or x_min >= x_max:
        raise ValueError("x_min and x_max must be positive and ordered")

    fit_points = [
        (
            10
            ** (math.log10(x_min) + i * (math.log10(x_max) - math.log10(x_min)) / 160),
            0.0,
        )
        for i in range(161)
    ]
    fit_points = [(x, fit.predict(x)) for x, _ in fit_points]
    xs = [point.x for point in points_tuple] + [x_min, x_max]
    ys = [point.y for point in points_tuple] + [y for _, y in fit_points]

    padding_left = 88
    padding_right = 32
    padding_top = 58
    padding_bottom = 78
    plot_width = width - padding_left - padding_right
    plot_height = height - padding_top - padding_bottom
    x_low, x_high = _log_bounds(xs)
    y_low, y_high = _log_bounds(ys)

    def sx(x: float) -> float:
        return padding_left + (math.log10(x) - x_low) / (x_high - x_low) * plot_width

    def sy(y: float) -> float:
        return padding_top + (y_high - math.log10(y)) / (y_high - y_low) * plot_height

    x_ticks = _decade_ticks(x_low, x_high)
    y_ticks = _decade_ticks(y_low, y_high)
    line_path = " ".join(
        f"{'M' if index == 0 else 'L'} {sx(x):.2f} {sy(y):.2f}"
        for index, (x, y) in enumerate(fit_points)
    )

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; fill: #17202a; }",
        ".grid { stroke: #d8dee9; stroke-width: 1; }",
        ".axis { stroke: #2f3b52; stroke-width: 1.4; }",
        ".fit { fill: none; stroke: #0b6e4f; stroke-width: 3; }",
        ".point { fill: #c44536; stroke: white; stroke-width: 1.4; }",
        ".tick { font-size: 12px; fill: #4b5563; }",
        ".label { font-size: 15px; font-weight: 600; }",
        ".title { font-size: 22px; font-weight: 700; }",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff" />',
        f'<text class="title" x="{width / 2:.0f}" y="32" text-anchor="middle">{html.escape(title)}</text>',
    ]

    for tick in x_ticks:
        x = sx(tick)
        svg_lines.append(
            f'<line class="grid" x1="{x:.2f}" y1="{padding_top}" x2="{x:.2f}" y2="{padding_top + plot_height}" />'
        )
        svg_lines.append(
            f'<text class="tick" x="{x:.2f}" y="{padding_top + plot_height + 22}" text-anchor="middle">{_sci(tick)}</text>'
        )
    for tick in y_ticks:
        y = sy(tick)
        svg_lines.append(
            f'<line class="grid" x1="{padding_left}" y1="{y:.2f}" x2="{padding_left + plot_width}" y2="{y:.2f}" />'
        )
        svg_lines.append(
            f'<text class="tick" x="{padding_left - 10}" y="{y + 4:.2f}" text-anchor="end">{_sci(tick)}</text>'
        )

    svg_lines.extend(
        [
            f'<line class="axis" x1="{padding_left}" y1="{padding_top + plot_height}" x2="{padding_left + plot_width}" y2="{padding_top + plot_height}" />',
            f'<line class="axis" x1="{padding_left}" y1="{padding_top}" x2="{padding_left}" y2="{padding_top + plot_height}" />',
            f'<path class="fit" d="{line_path}" />',
        ]
    )

    for point in points_tuple:
        svg_lines.append(
            f'<circle class="point" cx="{sx(point.x):.2f}" cy="{sy(point.y):.2f}" r="5.5">'
            f"<title>{html.escape(point.label)}</title></circle>"
        )

    svg_lines.extend(
        [
            f'<text class="label" x="{padding_left + plot_width / 2:.0f}" y="{height - 24}" text-anchor="middle">{html.escape(x_label)}</text>',
            f'<text class="label" transform="translate(24 {padding_top + plot_height / 2:.0f}) rotate(-90)" text-anchor="middle">{html.escape(y_label)}</text>',
            '<text class="tick" x="760" y="76">red: selected optima</text>',
            '<text class="tick" x="760" y="96">green: fitted power law</text>',
            "</svg>",
        ]
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(svg_lines) + "\n")


def _log_bounds(values: Iterable[float]) -> tuple[float, float]:
    logs = [math.log10(value) for value in values if value > 0]
    if not logs:
        raise ValueError("values must include at least one positive number")
    low = math.floor(min(logs))
    high = math.ceil(max(logs))
    if low == high:
        low -= 1
        high += 1
    return low, high


def _decade_ticks(log_low: float, log_high: float) -> list[float]:
    return [
        10.0**power for power in range(math.ceil(log_low), math.floor(log_high) + 1)
    ]


def _sci(value: float) -> str:
    exponent = int(round(math.log10(value)))
    return f"1e{exponent}"
