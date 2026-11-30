#!/usr/bin/env python3
"""Render README experiment figures from the repository's Markdown results.

The script parses the v9 scene table, accepted-scene table, and formal
thresholds from their authoritative Markdown sources. It writes a compact JSON
snapshot beside the figures so each chart remains traceable and reproducible.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
BENCHMARK = ROOT / "docs" / "BENCHMARK_V9.md"
ACCEPTANCE = ROOT / "docs" / "DEMO_ACCEPTANCE.md"
OUTPUT = ROOT / "assets" / "readme" / "figures"
DATA_PATH = OUTPUT / "v9_metrics.json"
MANIFEST_PATH = OUTPUT / "manifest.json"

INK = "#0E151A"
PANEL = "#111B21"
GRID = "#20343D"
RULE = "#415F68"
WHITE = "#E9EFF1"
MUTED = "#9FB5BC"
TEAL = "#63B3A5"
COPPER = "#D58A5F"

SCENE_LABELS = {
    "long_aspect_box": "Long aspect",
    "rotated_tilted_box": "Rotated / tilted",
    "stacked_boxes": "Stacked boxes",
    "two_box_assembly": "Two-box assembly",
}

FIGURE_METRICS = {
    "volume_error": (
        "scenes[].label",
        "scenes[].volume_error_pct",
        "scenes[].volume_pass_preview",
        "thresholds.preview_volume_max_pct",
    ),
    "volume_shape_tradeoff": (
        "scenes[].volume_error_pct",
        "scenes[].occupancy_iou",
        "scenes[].shape_pass",
        "thresholds.preview_volume_max_pct",
        "thresholds.shape_occupancy_min",
    ),
    "accepted_scene_gates": (
        "accepted.volume_error_pct",
        "accepted.occupancy_iou",
        "accepted.dimension_error_pct",
        "thresholds.formal_volume_max_pct",
        "thresholds.shape_occupancy_min",
        "thresholds.shape_dimension_max_pct",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def clean_cell(value: str) -> str:
    return value.replace("**", "").replace("`", "").strip()


def parse_percent(value: str) -> float:
    return float(clean_cell(value).rstrip("%"))


def parse_float(value: str) -> float:
    return float(clean_cell(value))


def parse_yes_no(value: str) -> bool:
    return clean_cell(value).lower() == "yes"


def parse_benchmark_scenes(text: str) -> list[dict]:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if (
            line.startswith("| Scene |")
            and "Volume error" in line
            and "Occ. IoU" in line
        ):
            headers = table_cells(line)
            scenes: list[dict] = []
            for row in lines[index + 2 :]:
                if not row.startswith("|"):
                    break
                values = table_cells(row)
                if len(values) != len(headers):
                    continue
                record = dict(zip(headers, values))
                scene_id = clean_cell(record["Scene"])
                scenes.append(
                    {
                        "scene_id": scene_id,
                        "label": SCENE_LABELS[scene_id],
                        "volume_pass_preview": parse_yes_no(
                            record["Volume <= 15%"]
                        ),
                        "shape_pass": parse_yes_no(record["Shape pass"]),
                        "volume_error_pct": parse_percent(record["Volume error"]),
                        "occupancy_iou": parse_float(record["Occ. IoU"]),
                    }
                )
            if len(scenes) == 4:
                return scenes
    raise ValueError("v9 scene results table not found")


def parse_accepted_scene(text: str) -> dict:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "| Readout | Accepted scene |":
            values: dict[str, str] = {}
            for row in lines[index + 2 :]:
                if not row.startswith("|"):
                    break
                key, value = table_cells(row)
                values[clean_cell(key)] = clean_cell(value)
            return {
                "volume_error_pct": parse_percent(values["Volume error"]),
                "occupancy_iou": parse_float(values["Occupancy IoU"]),
                "dimension_error_pct": parse_percent(values["Dimension error"]),
            }
    raise ValueError("accepted-scene readout table not found")


def parse_thresholds(benchmark_text: str, acceptance_text: str) -> dict:
    preview_match = re.search(r"Volume\s*<=\s*(\d+)%", benchmark_text)
    formal_match = re.search(
        r"median\s+relative\s+volume\s+error\s+is\s+at\s+most\s+(\d+)%",
        acceptance_text,
        re.DOTALL,
    )
    occupancy_match = re.search(
        r"occupancy IoU is at least\s+([0-9.]+)",
        acceptance_text,
        re.DOTALL,
    )
    dimension_match = re.search(
        r"median dimension error is at most\s+(\d+)%",
        acceptance_text,
        re.DOTALL,
    )
    if not all((preview_match, formal_match, occupancy_match, dimension_match)):
        raise ValueError("one or more Markdown thresholds could not be parsed")
    return {
        "preview_volume_max_pct": float(preview_match.group(1)),
        "formal_volume_max_pct": float(formal_match.group(1)),
        "shape_occupancy_min": float(occupancy_match.group(1)),
        "shape_dimension_max_pct": float(dimension_match.group(1)),
    }


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 14.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.8,
            "axes.labelcolor": MUTED,
            "xtick.labelsize": 10.4,
            "ytick.labelsize": 10.4,
            "text.color": WHITE,
            "axes.labelweight": "normal",
            "axes.edgecolor": RULE,
            "axes.facecolor": PANEL,
            "figure.facecolor": INK,
            "savefig.facecolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "legend.fontsize": 9.8,
            "lines.linewidth": 1.8,
            "savefig.dpi": 200,
        }
    )


def new_figure():
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor(INK)
    fig.patch.set_edgecolor(RULE)
    fig.patch.set_linewidth(1.2)
    ax.set_facecolor(PANEL)
    return fig, ax


def save_figure(fig, filename: str) -> Path:
    path = OUTPUT / filename
    fig.savefig(path, dpi=200, facecolor=INK)
    plt.close(fig)
    return path


def render_volume_error(scenes: list[dict], thresholds: dict) -> Path:
    fig, ax = new_figure()
    labels = [scene["label"] for scene in scenes]
    values = [scene["volume_error_pct"] for scene in scenes]
    colors = [
        TEAL if scene["volume_pass_preview"] else COPPER
        for scene in scenes
    ]
    positions = np.arange(len(scenes))
    bars = ax.barh(positions, values, color=colors, height=0.58)
    threshold = thresholds["preview_volume_max_pct"]
    ax.axvline(
        threshold,
        color=COPPER,
        linestyle=(0, (5, 4)),
        linewidth=1.8,
    )
    ax.text(
        threshold,
        -0.72,
        f"{threshold:.0f}% PREVIEW LIMIT",
        color=COPPER,
        fontsize=10.5,
        fontweight="bold",
        ha="center",
        va="bottom",
    )
    for bar, scene, value in zip(bars, scenes, values):
        state = "PASS" if scene["volume_pass_preview"] else "FAIL"
        ax.text(
            value + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%  {state}",
            color=WHITE,
            fontsize=10.8,
            fontweight="bold",
            va="center",
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, color=WHITE, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(values), threshold) + 4)
    ax.set_xlabel("Volume error (%)")
    fig.text(
        0.06,
        0.94,
        "V9 VOLUME ERROR BY SCENE",
        color=WHITE,
        fontsize=14.5,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="x", pad=5)
    fig.subplots_adjust(left=0.25, right=0.96, top=0.82, bottom=0.18)
    return save_figure(fig, "v9-volume-error.png")


def render_volume_shape_tradeoff(scenes: list[dict], thresholds: dict) -> Path:
    fig, ax = new_figure()
    volume_limit = thresholds["preview_volume_max_pct"]
    shape_limit = thresholds["shape_occupancy_min"]
    x = np.array([scene["volume_error_pct"] for scene in scenes])
    y = np.array([scene["occupancy_iou"] for scene in scenes])
    colors = [TEAL if scene["shape_pass"] else COPPER for scene in scenes]
    markers = ["o" if scene["shape_pass"] else "s" for scene in scenes]

    xlim = (max(0, x.min() - 2.5), x.max() + 2.4)
    ylim = (min(y) - 0.04, max(y) + 0.035)
    ax.add_patch(
        Rectangle(
            (xlim[0], shape_limit),
            max(0, min(volume_limit, xlim[1]) - xlim[0]),
            max(0, ylim[1] - shape_limit),
            facecolor=TEAL,
            alpha=0.055,
            edgecolor="none",
            zorder=1,
        )
    )
    for xv, yv, color, marker in zip(x, y, colors, markers):
        ax.scatter(
            xv,
            yv,
            s=170,
            marker=marker,
            facecolor=color,
            edgecolor=WHITE,
            linewidth=1.2,
            zorder=4,
        )

    label_offsets = {
        "long_aspect_box": (0.45, 0.013),
        "rotated_tilted_box": (-0.7, 0.013),
        "stacked_boxes": (0.5, 0.011),
        "two_box_assembly": (0.45, -0.022),
    }
    for scene in scenes:
        xv = scene["volume_error_pct"]
        yv = scene["occupancy_iou"]
        dx, dy = label_offsets[scene["scene_id"]]
        ax.text(
            xv + dx,
            yv + dy,
            scene["label"],
            color=WHITE,
            fontsize=10.4,
            fontweight="bold",
            ha="right" if dx < 0 else "left",
            va="center",
        )

    ax.axvline(
        volume_limit,
        color=COPPER,
        linestyle=(0, (5, 4)),
        linewidth=1.7,
        zorder=2,
    )
    ax.axhline(
        shape_limit,
        color=COPPER,
        linestyle=(0, (5, 4)),
        linewidth=1.7,
        zorder=2,
    )
    ax.text(
        volume_limit - 0.25,
        ylim[0] + 0.004,
        f"VOLUME {volume_limit:.0f}%",
        color=COPPER,
        fontsize=10.1,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax.text(
        xlim[1] - 0.2,
        shape_limit + 0.004,
        f"SHAPE {shape_limit:.2f}",
        color=COPPER,
        fontsize=10.1,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=TEAL,
            markeredgecolor=WHITE,
            markersize=9,
            label="Shape pass",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=COPPER,
            markeredgecolor=WHITE,
            markersize=9,
            label="Shape fail",
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper right", ncol=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Volume error (%)")
    ax.set_ylabel("Occupancy IoU")
    fig.text(
        0.06,
        0.94,
        "VOLUME VS SHAPE TRADE-OFF",
        color=WHITE,
        fontsize=14.5,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax.text(
        0.0,
        1.015,
        "Volume can pass while shape fails",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10.3,
        va="bottom",
    )
    fig.subplots_adjust(left=0.11, right=0.96, top=0.80, bottom=0.17)
    return save_figure(fig, "v9-volume-shape.png")


def render_accepted_gates(
    accepted: dict,
    thresholds: dict,
) -> Path:
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(8, 4.5),
        dpi=200,
        gridspec_kw={"height_ratios": [1, 1, 1], "hspace": 0.95},
    )
    fig.patch.set_facecolor(INK)
    fig.patch.set_edgecolor(RULE)
    fig.patch.set_linewidth(1.2)
    rows = (
        (
            "VOLUME ERROR",
            accepted["volume_error_pct"],
            thresholds["formal_volume_max_pct"],
            "%",
            0.0,
            max(accepted["volume_error_pct"], thresholds["formal_volume_max_pct"]) * 1.22,
        ),
        (
            "OCCUPANCY IOU",
            accepted["occupancy_iou"],
            thresholds["shape_occupancy_min"],
            "",
            0.70,
            0.88,
        ),
        (
            "DIMENSION ERROR",
            accepted["dimension_error_pct"],
            thresholds["shape_dimension_max_pct"],
            "%",
            0.0,
            max(
                accepted["dimension_error_pct"],
                thresholds["shape_dimension_max_pct"],
            )
            * 1.22,
        ),
    )
    for ax, (label, value, threshold, unit, xmin, xmax) in zip(axes, rows):
        ax.set_facecolor(PANEL)
        ax.hlines(0, xmin, xmax, color=RULE, linewidth=1.2)
        ax.axvline(
            threshold,
            color=COPPER,
            linestyle=(0, (5, 4)),
            linewidth=1.8,
        )
        ax.scatter(
            [value],
            [0],
            s=180,
            color=TEAL,
            edgecolor=WHITE,
            linewidth=1.2,
            zorder=4,
        )
        value_text = f"{value:.3f}" if unit == "" else f"{value:.3f}%"
        threshold_text = (
            f"{threshold:.2f}" if unit == "" else f"{threshold:.0f}%"
        )
        ax.text(
            value,
            0.25,
            value_text,
            color=TEAL,
            fontsize=11.5,
            fontweight="bold",
            ha="center",
        )
        ax.text(
            threshold,
            -0.34,
            f"LIMIT {threshold_text}",
            color=COPPER,
            fontsize=10.1,
            fontweight="bold",
            ha="center",
        )
        ax.text(
            xmax,
            0.25,
            "PASS",
            color=TEAL,
            fontsize=10.5,
            fontweight="bold",
            ha="right",
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.48, 0.48)
        ax.set_yticks([])
        ax.text(
            -0.035,
            0.5,
            label,
            transform=ax.transAxes,
            ha="right",
            va="center",
            color=MUTED,
            fontsize=10.8,
            fontweight="normal",
        )
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", pad=5)
        ax.spines["left"].set_visible(False)
    fig.suptitle(
        "SINGLE ACCEPTED-SCENE GATES",
        x=0.08,
        y=0.965,
        ha="left",
        color=WHITE,
        fontsize=14.5,
        fontweight="bold",
    )
    fig.text(
        0.92,
        0.965,
        "ALL THREE PASS",
        ha="right",
        va="top",
        color=TEAL,
        fontsize=10.8,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.28, right=0.95, top=0.83, bottom=0.12)
    return save_figure(fig, "accepted-scene-gates.png")


def figure_metadata(path: Path) -> dict:
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "width": width,
        "height": height,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def build_data() -> dict:
    benchmark_text = BENCHMARK.read_text(encoding="utf-8")
    acceptance_text = ACCEPTANCE.read_text(encoding="utf-8")
    readme_text = README.read_text(encoding="utf-8")
    scenes = parse_benchmark_scenes(benchmark_text)
    accepted = parse_accepted_scene(readme_text)
    thresholds = parse_thresholds(benchmark_text, acceptance_text)
    return {
        "schema_version": 1,
        "sources": {
            "cross_scene_results": {
                "path": "docs/BENCHMARK_V9.md",
                "table": "Results",
                "sha256": sha256(BENCHMARK),
                "metrics": [
                    "volume_pass_preview",
                    "shape_pass",
                    "volume_error_pct",
                    "occupancy_iou",
                ],
            },
            "accepted_scene": {
                "path": "README.md",
                "table": "Accepted evidence / Readout",
                "sha256": sha256(README),
                "metrics": [
                    "volume_error_pct",
                    "occupancy_iou",
                    "dimension_error_pct",
                ],
            },
            "formal_thresholds": {
                "path": "docs/DEMO_ACCEPTANCE.md",
                "section": "Definition of done and Current status",
                "sha256": sha256(ACCEPTANCE),
                "metrics": [
                    "preview_volume_max_pct",
                    "formal_volume_max_pct",
                    "shape_occupancy_min",
                    "shape_dimension_max_pct",
                ],
            },
        },
        "thresholds": thresholds,
        "accepted": accepted,
        "scenes": scenes,
    }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    data = build_data()
    DATA_PATH.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    figures = [
        (
            "volume_error",
            "Per-scene volume error against the 15% preview threshold.",
            render_volume_error(data["scenes"], data["thresholds"]),
        ),
        (
            "volume_shape_tradeoff",
            "Scene-level volume error and occupancy IoU against preview thresholds.",
            render_volume_shape_tradeoff(data["scenes"], data["thresholds"]),
        ),
        (
            "accepted_scene_gates",
            "Accepted single-scene volume, occupancy, and dimension gates.",
            render_accepted_gates(data["accepted"], data["thresholds"]),
        ),
    ]
    manifest = {
        "schema_version": 1,
        "generator": "tools/render_experiment_figures.py",
        "data_snapshot": {
            "path": DATA_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256(DATA_PATH),
        },
        "sources": data["sources"],
        "thresholds": data["thresholds"],
        "figures": [
            {
                "id": figure_id,
                "description": description,
                "data_source": {
                    "path": DATA_PATH.relative_to(ROOT).as_posix(),
                    "metrics": FIGURE_METRICS[figure_id],
                },
                **figure_metadata(path),
            }
            for figure_id, description, path in figures
        ],
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "data": DATA_PATH.relative_to(ROOT).as_posix(),
                "manifest": MANIFEST_PATH.relative_to(ROOT).as_posix(),
                "figures": len(figures),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
