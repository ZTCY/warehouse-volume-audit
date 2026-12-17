#!/usr/bin/env python3
"""
Warehouse Volume Audit — Volume Estimator
=========================================
当前模块只实现确定性的 RANSAC 地板平面拟合。

The interactive demo still uses the elevation-map accumulation in
``demo_dino.py`` as a geometry baseline. Aggregate component fitting and
mesh/TSDF/occupancy candidates are evaluated by the project-level benchmark
harness rather than being presented as part of this single module.
Metric scale 的唯一正式入口是 reconstructed ArUco 九 witness gate；
GT/alignment scale 仅可用于评估诊断，不得转换成 metric volume。
"""

import numpy as np
from collections import defaultdict


# ═══════════════════════════════════════════════════════
#  RANSAC 地面移除
# ═══════════════════════════════════════════════════════

def remove_floor_ransac(pts3d_world,
                        distance_threshold=0.02,
                        max_iterations=1000,
                        min_floor_points_ratio=0.05,
                        assume_up_axis=1,
                        random_seed=0):
    """
    RANSAC 检测并移除地面平面。

    Args:
        pts3d_world: (N, 3) world-coordinate 点云
        distance_threshold: 点到平面的 inlier 距离阈值 (米)
        max_iterations: RANSAC 最大迭代次数
        min_floor_points_ratio: 地面点至少占比多少才算有效
        assume_up_axis: 0=X up, 1=Y up, 2=Z up. Used only to orient the normal.
        random_seed: Local deterministic RNG seed.

    Returns:
        (non_floor_pts, floor_pts, plane_params) 或 (None, None, None) 如果检测失败
    """
    pts = np.asarray(pts3d_world, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'pts3d_world must have shape (N,3); got {pts.shape}')
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] < 100:
        return None, None, None
    if assume_up_axis not in (0, 1, 2):
        raise ValueError('assume_up_axis must be 0, 1, or 2')
    if distance_threshold <= 0 or max_iterations <= 0:
        raise ValueError('distance_threshold and max_iterations must be positive')
    if not 0 <= min_floor_points_ratio <= 1:
        raise ValueError('min_floor_points_ratio must be within [0, 1]')

    N = pts.shape[0]
    best_inliers = []
    best_plane = None
    rng = np.random.default_rng(random_seed)

    for _ in range(max_iterations):
        # 随机采样 3 个点（固定 seed，benchmark 可重跑）
        idx = rng.choice(N, 3, replace=False)
        p1, p2, p3 = pts[idx]

        # 两个向量叉积 → 法向量
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm_len = np.linalg.norm(normal)
        if norm_len < 1e-10:
            continue  # 三点共线，跳过
        normal /= norm_len

        # 确保法向量指向上方 (dot with up axis > 0)
        up = np.zeros(3)
        up[assume_up_axis] = 1.0
        if np.dot(normal, up) < 0:
            normal = -normal

        # 计算所有点到平面的距离
        d = -np.dot(normal, p1)
        distances = np.abs(np.dot(pts, normal) + d)

        inliers = np.where(distances < distance_threshold)[0]
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_plane = (normal, d)

    if best_plane is None or len(best_inliers) < N * min_floor_points_ratio:
        return None, None, None  # 没检测到足够大的地面

    normal, d = best_plane
    floor_mask = np.zeros(N, dtype=bool)
    floor_mask[best_inliers] = True
    non_floor_pts = pts[~floor_mask]
    floor_pts = pts[floor_mask]

    return non_floor_pts, floor_pts, (normal, d)


