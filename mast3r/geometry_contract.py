"""Lightweight dimensional contracts for dense reconstruction outputs."""

from __future__ import annotations

import math

import numpy as np


def closed_grid_cell_count(extent: float, cell_size: float) -> int:
    """Count physical cells without adding a row for float32 edge residue."""
    if not math.isfinite(extent) or extent < 0:
        raise ValueError("extent must be finite and non-negative")
    if not math.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("cell_size must be positive and finite")
    ratio = extent / cell_size
    nearest = round(ratio)
    if abs(ratio - nearest) <= 1e-5:
        return max(1, nearest)
    return max(1, math.ceil(ratio))


def validate_dense_scene_contract(imgs, pts3d, masks) -> None:
    """Validate RGB, cloud, and mask shapes without silently reshaping."""

    if not (len(imgs) == len(pts3d) == len(masks)):
        raise ValueError(
            f"view-count mismatch: imgs={len(imgs)}, pts3d={len(pts3d)}, masks={len(masks)}"
        )
    for view_index, (image, points, view_mask) in enumerate(zip(imgs, pts3d, masks)):
        image_shape = tuple(image.shape)
        point_shape = tuple(points.shape)
        mask_shape = tuple(view_mask.shape)
        if len(point_shape) != 3 or point_shape[-1] != 3:
            raise ValueError(f"view {view_index}: pts3d must be (H,W,3), got {point_shape}")
        if point_shape != image_shape:
            raise ValueError(
                f"view {view_index}: RGB/cloud mismatch {image_shape} != {point_shape}"
            )
        if mask_shape != point_shape[:2]:
            raise ValueError(
                f"view {view_index}: mask/cloud mismatch {mask_shape} != {point_shape[:2]}"
            )


def normalize_dense_points(points, image_shapes) -> list[np.ndarray]:
    """Convert validated flat ``(H*W,3)`` clouds to ``(H,W,3)``.

    SparseGA returns flat dense clouds in this repository. The reshape is
    accepted only when the element count exactly matches the corresponding
    image dimensions; every other mismatch raises.
    """

    if len(points) != len(image_shapes):
        raise ValueError(
            f"point/image view-count mismatch: {len(points)} != {len(image_shapes)}"
        )
    normalized = []
    for view_index, (cloud, image_shape) in enumerate(zip(points, image_shapes)):
        cloud = np.asarray(cloud)
        height, width = tuple(image_shape[:2])
        if cloud.shape == (height, width, 3):
            normalized.append(cloud)
            continue
        if cloud.shape == (height * width, 3):
            normalized.append(cloud.reshape(height, width, 3))
            continue
        raise ValueError(
            f"view {view_index}: cannot map cloud shape {cloud.shape} "
            f"to image shape {(height, width, 3)}"
        )
    return normalized
