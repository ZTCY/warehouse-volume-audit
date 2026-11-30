from __future__ import annotations

import numpy as np
import pytest

from mast3r.geometry_contract import (
    closed_grid_cell_count,
    normalize_dense_points,
    validate_dense_scene_contract,
)


def test_matching_dense_shapes_pass() -> None:
    validate_dense_scene_contract(
        [np.zeros((8, 6, 3))],
        [np.zeros((8, 6, 3))],
        [np.zeros((8, 6), dtype=bool)],
    )


@pytest.mark.parametrize(
    ("images", "points", "masks"),
    [
        ([np.zeros((8, 6, 3))], [np.zeros((6, 8, 3))], [np.zeros((8, 6), dtype=bool)]),
        ([np.zeros((8, 6, 3))], [np.zeros((8, 6, 3))], [np.zeros((8, 7), dtype=bool)]),
        ([np.zeros((8, 6, 3))], [], []),
    ],
)
def test_dense_shape_mismatch_fails_loudly(images, points, masks) -> None:
    with pytest.raises(ValueError):
        validate_dense_scene_contract(images, points, masks)


def test_closed_grid_ignores_float32_boundary_residue() -> None:
    assert closed_grid_cell_count(np.float32(0.6), np.float32(0.05)) == 12
    assert closed_grid_cell_count(0.61, 0.05) == 13


def test_flat_dense_cloud_requires_exact_pixel_count() -> None:
    normalized = normalize_dense_points([np.zeros((48, 3))], [(8, 6, 3)])
    assert normalized[0].shape == (8, 6, 3)
    with pytest.raises(ValueError):
        normalize_dense_points([np.zeros((47, 3))], [(8, 6, 3)])
