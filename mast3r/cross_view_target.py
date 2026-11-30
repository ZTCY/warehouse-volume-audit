"""Non-GT cross-view target association for controlled capture arcs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CrossViewTargetConfig:
    center_prior_xy: tuple[float, float] = (0.5, 0.68)
    center_prior_sigma: float = 0.28
    group_iou_threshold: float = 0.08
    group_gap_fraction: float = 0.02
    group_center_distance: float = 0.22
    track_max_cost: float = 0.32


@dataclass(frozen=True)
class CandidateGeometry:
    index: int
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    width: float
    height: float
    area_fraction: float
    target_score: float


@dataclass(frozen=True)
class CrossViewAssociation:
    selected_detections: tuple[tuple[Mapping, ...], ...]
    selected_indices: tuple[tuple[int, ...], ...]
    candidate_counts: tuple[int, ...]
    anchor_view_index: int
    anchor_candidate_index: int
    per_view_centers: tuple[tuple[float, float] | None, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "cross_view_center_prior_trajectory_v1",
            "anchor_view_index": self.anchor_view_index,
            "anchor_candidate_index": self.anchor_candidate_index,
            "candidate_counts": list(self.candidate_counts),
            "selected_indices": [list(values) for values in self.selected_indices],
            "per_view_centers": [
                None if value is None else list(value)
                for value in self.per_view_centers
            ],
        }


def _bbox_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return intersection / (area_a + area_b - intersection)


def _bbox_gap(a, b) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def _candidate_geometry(
    detections: Sequence[Mapping],
    image_size: tuple[int, int],
    config: CrossViewTargetConfig,
) -> tuple[CandidateGeometry, ...]:
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    candidates = []
    for index, detection in enumerate(detections):
        bbox = tuple(float(value) for value in detection.get("bbox", ()))
        if len(bbox) != 4 or not np.isfinite(bbox).all():
            continue
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            continue
        center_x = (x1 + x2) / (2.0 * width)
        center_y = (y1 + y2) / (2.0 * height)
        area_fraction = (x2 - x1) * (y2 - y1) / (width * height)
        prior_x, prior_y = config.center_prior_xy
        sigma = max(float(config.center_prior_sigma), 1e-6)
        prior = math.exp(
            -0.5 * ((center_x - prior_x) / sigma) ** 2
            -0.5 * ((center_y - prior_y) / sigma) ** 2
        )
        candidates.append(
            CandidateGeometry(
                index=index,
                bbox=bbox,
                center=(center_x, center_y),
                width=(x2 - x1) / width,
                height=(y2 - y1) / height,
                area_fraction=area_fraction,
                target_score=math.sqrt(max(area_fraction, 1e-12)) * prior,
            )
        )
    return tuple(candidates)


def _group_anchor(
    candidates: Sequence[CandidateGeometry],
    anchor_index: int,
    image_diagonal: float,
    config: CrossViewTargetConfig,
) -> tuple[int, ...]:
    anchor = candidates[anchor_index]
    selected = []
    for candidate in candidates:
        if candidate.index == anchor.index:
            selected.append(candidate.index)
            continue
        iou = _bbox_iou(anchor.bbox, candidate.bbox)
        gap = _bbox_gap(anchor.bbox, candidate.bbox)
        center_distance = float(
            np.linalg.norm(np.subtract(anchor.center, candidate.center))
        )
        if (
            iou >= config.group_iou_threshold
            or (
                gap < config.group_gap_fraction * image_diagonal
                and center_distance < config.group_center_distance
            )
        ):
            selected.append(candidate.index)
    return tuple(sorted(selected))


def _track_cost(a: CandidateGeometry, b: CandidateGeometry) -> float:
    center_distance = float(
        np.linalg.norm(np.subtract(a.center, b.center))
    )
    area_delta = abs(
        math.log(
            (b.area_fraction + 1e-9) / (a.area_fraction + 1e-9)
        )
    )
    aspect_a = (a.width + 1e-9) / (a.height + 1e-9)
    aspect_b = (b.width + 1e-9) / (b.height + 1e-9)
    aspect_delta = abs(math.log(aspect_b / aspect_a))
    return center_distance + 0.2 * area_delta + 0.08 * aspect_delta


def associate_cross_view_target(
    detections_per_view: Sequence[Sequence[Mapping] | None],
    *,
    image_sizes: Sequence[tuple[int, int]],
    config: CrossViewTargetConfig | None = None,
) -> CrossViewAssociation:
    """Track one centered foreground target group across ordered views."""

    config = config or CrossViewTargetConfig()
    if len(detections_per_view) != len(image_sizes):
        raise ValueError("detections_per_view and image_sizes must match")
    candidate_views = tuple(
        _candidate_geometry(tuple(values or ()), image_size, config)
        for values, image_size in zip(detections_per_view, image_sizes)
    )
    scored = [
        (candidate.target_score, view_index, candidate)
        for view_index, candidates in enumerate(candidate_views)
        for candidate in candidates
    ]
    if not scored:
        return CrossViewAssociation(
            selected_detections=tuple(() for _ in detections_per_view),
            selected_indices=tuple(() for _ in detections_per_view),
            candidate_counts=tuple(
                len(values or ()) for values in detections_per_view
            ),
            anchor_view_index=-1,
            anchor_candidate_index=-1,
            per_view_centers=tuple(None for _ in detections_per_view),
        )
    _, anchor_view_index, anchor_candidate = max(
        scored,
        key=lambda item: item[0],
    )
    anchor_view_candidates = candidate_views[anchor_view_index]
    anchor_local_index = tuple(
        candidate.index for candidate in anchor_view_candidates
    ).index(anchor_candidate.index)
    width, height = image_sizes[anchor_view_index]
    anchor_group = _group_anchor(
        anchor_view_candidates,
        anchor_local_index,
        math.hypot(width, height),
        config,
    )
    selected_indices: dict[int, set[int]] = {
        anchor_view_index: set(anchor_group)
    }
    tracks = [
        candidate
        for candidate in anchor_view_candidates
        if candidate.index in anchor_group
    ]

    def extend(order: Sequence[int], initial_tracks) -> None:
        current_tracks = list(initial_tracks)
        for view_index in order:
            view_candidates = candidate_views[view_index]
            selected = set()
            next_tracks = []
            for track in current_tracks:
                ranked = sorted(
                    (
                        (_track_cost(track, candidate), candidate)
                        for candidate in view_candidates
                    ),
                    key=lambda item: (item[0], item[1].index),
                )
                if not ranked or ranked[0][0] > config.track_max_cost:
                    continue
                candidate = ranked[0][1]
                selected.add(candidate.index)
                next_tracks.append(candidate)
            selected_indices[view_index] = selected
            current_tracks = next_tracks

    extend(range(anchor_view_index + 1, len(candidate_views)), tracks)
    extend(range(anchor_view_index - 1, -1, -1), tracks)

    selected_detections = []
    selected_index_rows = []
    centers = []
    for view_index, values in enumerate(detections_per_view):
        raw = tuple(values or ())
        indices = tuple(sorted(selected_indices.get(view_index, set())))
        selected_detections.append(tuple(raw[index] for index in indices))
        selected_index_rows.append(indices)
        candidates = {
            candidate.index: candidate
            for candidate in candidate_views[view_index]
        }
        selected_geometry = [
            candidates[index]
            for index in indices
            if index in candidates
        ]
        if selected_geometry:
            x1 = min(item.bbox[0] for item in selected_geometry)
            y1 = min(item.bbox[1] for item in selected_geometry)
            x2 = max(item.bbox[2] for item in selected_geometry)
            y2 = max(item.bbox[3] for item in selected_geometry)
            width, height = image_sizes[view_index]
            centers.append(
                ((x1 + x2) / (2.0 * width), (y1 + y2) / (2.0 * height))
            )
        else:
            centers.append(None)

    return CrossViewAssociation(
        selected_detections=tuple(selected_detections),
        selected_indices=tuple(selected_index_rows),
        candidate_counts=tuple(
            len(values or ()) for values in detections_per_view
        ),
        anchor_view_index=anchor_view_index,
        anchor_candidate_index=anchor_candidate.index,
        per_view_centers=tuple(centers),
    )
