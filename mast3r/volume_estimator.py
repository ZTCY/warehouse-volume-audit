#!/usr/bin/env python3
"""
NovaSense 3DC — Volume Estimator
================================
从 MASt3R + DINO 融合的 3D 场景中，对每个检测到的纸箱估算体积。

Pipeline:
  ① RANSAC 去除地面点
  ② 利用 DINO 2D 检测框：将世界坐标点投影回各相机像平面，判定归属
  ③ 多视角投票合并 → 每个物理箱子一个点集
  ④ PCA-based OBB → 长/宽/高/体积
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
                        assume_up_axis=1):
    """
    RANSAC 检测并移除地面平面。

    Args:
        pts3d_world: (N, 3) world-coordinate 点云
        distance_threshold: 点到平面的 inlier 距离阈值 (米)
        max_iterations: RANSAC 最大迭代次数
        min_floor_points_ratio: 地面点至少占比多少才算有效
        assume_up_axis: 0=X up, 1=Y up, 2=Z up. MASt3R 默认 Y-up

    Returns:
        (non_floor_pts, floor_pts, plane_params) 或 (None, None, None) 如果检测失败
    """
    pts = np.asarray(pts3d_world, dtype=np.float32)
    if pts.shape[0] < 100:
        return None, None, None

    N = pts.shape[0]
    best_inliers = []
    best_plane = None

    for _ in range(max_iterations):
        # 随机采样 3 个点
        idx = np.random.choice(N, 3, replace=False)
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


