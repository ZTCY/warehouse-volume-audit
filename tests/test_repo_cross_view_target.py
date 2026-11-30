from __future__ import annotations

import numpy as np

from mast3r.cross_view_target import associate_cross_view_target


def _detection(bbox):
    return {
        "bbox": bbox,
        "mask": np.ones((48, 64), dtype=bool),
    }


def _target_view(index: int, *, aggregate: bool = False):
    center_x = 38 + index
    target = _detection([center_x - 8, 29, center_x + 8, 45])
    background = _detection([2 + index, 2, 27 + index, 24])
    if aggregate:
        return [
            background,
            target,
            _detection([center_x - 3, 22, center_x + 7, 34]),
        ]
    return [background, target]


def test_cross_view_trajectory_rejects_larger_background_targets() -> None:
    result = associate_cross_view_target(
        [_target_view(index) for index in range(8)],
        image_sizes=[(64, 48)] * 8,
    )
    assert result.selected_indices == tuple((1,) for _ in range(8))
    assert all(center is not None for center in result.per_view_centers)


def test_adjacent_candidates_can_form_one_aggregate_target() -> None:
    result = associate_cross_view_target(
        [_target_view(index, aggregate=True) for index in range(8)],
        image_sizes=[(64, 48)] * 8,
    )
    for indices in result.selected_indices:
        assert 0 not in indices
        assert indices == (1, 2)


def test_lost_middle_track_fails_closed() -> None:
    detections = [_target_view(index) for index in range(8)]
    detections[3] = []
    result = associate_cross_view_target(
        detections,
        image_sizes=[(64, 48)] * 8,
    )
    assert result.selected_detections[3] == ()
    assert all(not view for view in result.selected_detections[3:])


def test_empty_candidates_fail_closed() -> None:
    result = associate_cross_view_target(
        [None, None, None],
        image_sizes=[(64, 48)] * 3,
    )
    assert result.anchor_view_index == -1
    assert result.selected_detections == ((), (), ())
    assert result.per_view_centers == (None, None, None)


def test_invalid_image_size_is_rejected() -> None:
    try:
        associate_cross_view_target(
            [[_detection([1, 1, 10, 10])]],
            image_sizes=[(0, 48)],
        )
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("invalid image size must fail")
