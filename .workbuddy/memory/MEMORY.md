# NovaSense_3DC 项目记忆

## 项目概述
NovaSense_3DC 融合 DINO（目标检测）+ MASt3R（3D 重建），从多视角图像重建带目标检测框的 3D 场景。

## 关键技术决策

### Soft Attenuation 策略
- 背景点不做硬清零，而是乘以 0.1x 衰减
- 通过 min_conf_thr 自然过滤，保留全局空间锚点
- 这是经过多轮调试（技术日志记录的4部分调试历程）后确定的方案

### 后处理拦截（黑盒绕过）
- MASt3R 的 `get_dense_pts3d` 绕过缓存属性直接从计算图重建数组
- 方案：让 MASt3R 完整运行，然后操作输出 NumPy 数组

### DINO 模型加载（DINO base + SAM v1，2026-04-25 更新）
- **已完成优化（2026-04-24）**：模型在 `get_reconstructed_scene` 中加载一次，传入检测函数复用
- **已迁移至 DINO base + SAM v1（2026-04-25）**：DINO 1.5 不存在于 HF Hub，改用两阶段 pipeline
  - DINO base (`grounding-dino-base`) → 输出 bbox
  - SAM ViT-L (`segment_anything` v1) → bbox prompt → 精细像素级 mask
  - SAM checkpoint 自动下载到 `mast3r/sam_vit_l_0b3195.pth`
  - Gallery label: "DINO 2D Mask"

### 多框检测
- **已完成（2026-04-24）**：支持单张图检测多个目标框，union mask 保留所有目标区域

## 待产品化改进
- DINO text prompt 目前硬编码 `'cardboard boxes . pallet .'`，建议外部化
- `attenuation_factor = 0.1` 硬编码为常量，建议参数化

## 文件结构
- `mast3r/demo_dino.py`：DINO-MASt3R 融合管线主文件（含所有改动）
- `mast3r/volume_estimator.py`：**新增 (2026-04-25)** 体积估算模块。RANSAC 去地板 + DINO 2D 框→3D 点分配 + PCA-OBB 体积计算
- `demo_dino.py`（根目录）：入口文件，委托给 mast3r.demo_dino.main_demo

## 体积估算模块 (2026-04-25)
### 设计决策
- **2D→3D 投影分配**：利用 pts3d[i][y, x] 即像素 (x,y) 对应世界坐标的特性，DINO 2D 框直接切片 pts3d[y1:y2, x1:x2] 提取对应 3D 表面点
- **多视角合并**：跨相机的 box 点集通过 3D 空间点集 IoU 判定是否同一物理箱子（KD-tree 最近邻匹配）
- **體積計算**：PCA + Gap Detection 提取三條邊 → volume = L×W×H
  - **演進過程**：2σ eigenvalue（太小）→ min/max（被離群點撐大）→ percentile 2-98%（切掉真實角落）→ ConvexHull+PCA（仍被離群頂點撐大）→ **Gap Detection 邊長提取（最終方案，2026-04-25）**
  - **為何選 Gap Detection**：沿每軸排序投影值，用 diff > median×4 找到箱子主體與離群點之間的 gap，切出真實邊界
  - **可視化**：3 條紅色圓柱線段（非封閉盒子），穿過 PCA 中心點
  - ⚠️ **絕對不能用 RANSAC**：之前嘗試 RANSAC 多平面擬合直接導致電腦卡死，用戶明確禁止任何重迭代方案
- **DBSCAN 子聚类 (2026-04-25)**：DINO 大框问题——紧密排列的多个箱子被检测为一个大框。方案：在 assign→merge 之间插入 DBSCAN 3D 子聚类，自动 eps 估算，将大框点云拆成单个箱子
- **pts3d 数据格式**：`get_dense_pts3d()` 返回 flat `(H*W, 3)` 而非 `(H,W,3)`，使用前必须 `.reshape(H, W, 3)`
- 集成方式：`get_3D_model_from_scene` 在 dino_fusion=True 时自动调用，结果存 `scene_state.volume_results`
