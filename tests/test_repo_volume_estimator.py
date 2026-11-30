from __future__ import annotations

import numpy as np
import pytest

from mast3r.volume_estimator import remove_floor_ransac


def _box_on_floor():
    axis = np.linspace(-1.0, 1.0, 80)
    xx, yy = np.meshgrid(axis, axis)
    floor = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))

    side = np.linspace(0.1, 0.4, 30)
    face_x, face_z = np.meshgrid(axis[30:50], side)
    object_points = [
        np.column_stack(
            (face_x.ravel(), np.full(face_x.size, 0.4), face_z.ravel())
        ),
        np.column_stack(
            (np.full(face_x.size, 0.4), face_x.ravel(), face_z.ravel())
        ),
    ]
    top_x, top_y = np.meshgrid(axis[30:50], axis[30:50])
    object_points.append(
        np.column_stack((top_x.ravel(), top_y.ravel(), np.full(top_x.size, 0.4)))
    )
    return floor, np.concatenate(object_points)


def test_ransac_is_deterministic_and_keeps_non_floor_geometry() -> None:
    floor, target = _box_on_floor()
    points = np.concatenate((floor[::2], target))
    first = remove_floor_ransac(points, max_iterations=300, random_seed=7)
    second = remove_floor_ransac(points, max_iterations=300, random_seed=7)

    first_non_floor, first_floor, first_plane = first
    second_non_floor, second_floor, second_plane = second
    assert first_non_floor is not None
    assert len(first_non_floor) >= len(target) * 0.9
    assert len(first_floor) > len(floor) * 0.4
    assert np.array_equal(first_non_floor, second_non_floor)
    assert np.array_equal(first_floor, second_floor)
    assert np.array_equal(first_plane[0], second_plane[0])
    assert first_plane[1] == pytest.approx(second_plane[1])


def test_ransac_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        remove_floor_ransac(np.zeros((100, 2)))
