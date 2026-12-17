from __future__ import annotations

import numpy as np

from mast3r.cross_view_target import associate_cross_view_target
from mast3r.geometry_contract import validate_dense_scene_contract


def _view(index: int):
    x = 20 + index
    mask = np.zeros((24, 32), dtype=bool)
    mask[12:22, x - 5 : x + 5] = True
    return [
        {
            "bbox": (x - 5, 12, x + 5, 22),
            "mask": mask,
        }
    ]


def test_association_output_feeds_dense_contract() -> None:
    detections = [_view(index) for index in range(4)]
    association = associate_cross_view_target(
        detections,
        image_sizes=[(32, 24)] * 4,
    )
    masks = [
        np.logical_or.reduce([item["mask"] for item in selected])
        for selected in association.selected_detections
    ]
    points = [np.zeros((24, 32, 3), dtype=np.float32) for _ in range(4)]
    images = [np.zeros((24, 32, 3), dtype=np.uint8) for _ in range(4)]
    validate_dense_scene_contract(images, points, masks)


def test_track_loss_produces_empty_mask_not_background() -> None:
    detections = [_view(index) for index in range(4)]
    detections[2] = []
    association = associate_cross_view_target(
        detections,
        image_sizes=[(32, 24)] * 4,
    )
    view_masks = tuple(
        any(item["mask"].any() for item in selected)
        for selected in association.selected_detections
    )
    assert view_masks == (True, True, False, False)
