# Synthetic Warehouse Cross-Scene v9

## Purpose

This suite tests cross-view target association and an aggregate pallet target
without per-instance tracking. GT instances are merged only after prediction to
construct one evaluation target.

## Fixed protocol

- detector prompt: `cardboard box .`;
- all 8 captured views per scene;
- camera gate and reconstructed-ArUco scale gate unchanged;
- robust horizontal trim: `0.05`;
- robust vertical trim: `0.02`;
- footprint DBSCAN epsilon: `0.005 m`;
- footprint DBSCAN minimum samples: `20`;
- nearby-point reassignment radius for multiple cores: `0.15 m`;
- no scene-specific thresholds, views, prompts, or trims.

## Results

| Scene | Metric valid | Volume <= 15% | Shape pass | Seg IoU | Volume error | Occ. IoU | Occ.-vol. error | Dim. error | Chamfer | F-score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `long_aspect_box` | yes | yes | yes | 0.9867 | 9.30% | 0.8335 | 7.60% | 6.26% | 0.01160 | 0.8837 |
| `rotated_tilted_box` | yes | no | no | 0.9871 | 19.12% | 0.6565 | 18.72% | 14.88% | 0.02627 | 0.4653 |
| `stacked_boxes` | yes | yes | no | 0.9877 | 12.25% | 0.6723 | 21.47% | 6.35% | 0.03429 | 0.5648 |
| `two_box_assembly` | yes | yes | no | 0.9885 | 7.59% | 0.5988 | 21.34% | 19.65% | 0.03504 | 0.4730 |

Shape pass uses the provisional combination `occupancy_iou >= 0.75` and
`dimension_error <= 0.10`.

## Aggregate

| Metric | Value |
|---|---:|
| Attempted scenes | 4 |
| Metric-valid | 4 |
| 15% volume passes | 3 |
| Shape passes | 1 |
| Volume-error median | 10.77% |
| Volume-error p90 | 19.12% |
| Occupancy-IoU median | 0.6644 |
| Dimension-error median | 10.61% |
| Chamfer median | 0.03028 |
| F-score median | 0.5189 |

## Interpretation

Cross-view target association corrected early arc frames that previously
selected background shelves. Segmentation IoU/F1 is approximately 0.987/0.993.

The aggregate target does not use one circumscribed box in all cases. Dense
footprint cores find distinct components; separated components remain separate
and their volumes are summed. This avoids counting the observed five-centimeter
air gap in `two_box_assembly`.

The remaining blocker is shape fidelity. Scalar volume can pass while occupancy
IoU is low, so volume alone is not evidence of a correct reconstruction.

## Failed paths

- `v3`: original versus preprocessing image-size mismatch caused track loss.
- `v4`: 3D Euclidean clustering merged two separated boxes through sparse
  reconstruction bridges; volume error was about 35%.
- `v5-final`: footprint clustering separated boxes but discarded valid sparse
  surface points.
- `v6/v7`: point-reassignment ablations exposed underfill versus over-expansion.
- `v8/v9`: fixed component rule and final metrics; sparse-surface fidelity and
  rotated/tilted dimensions remain weak.

## Reproduction ownership

The learned runner, dataset adapter, evaluator, and visual-log generator live in
the parent `3D_Perception_Volume_Estimation` project. The operator command is:

```powershell
.\.venv-mast3r\Scripts\python.exe benchmarks\tools\run_warehouse_scene_suite.py `
  --manifest "C:\Users\USER\Documents\agent-data\workspace\projects\warehouse-sim-benchmark\datasets\warehouse_visual_v1\seed_20261130_warehouse_visual_v1_run_e\manifest.json" `
  --output "artifacts\learned_runs\2026-11-30-warehouse-cross-scene-v9" `
  --learned-source-root "artifacts\learned_runs\2026-11-30-warehouse-cross-scene-v4" `
  --scene long_aspect_box --scene rotated_tilted_box `
  --scene stacked_boxes --scene two_box_assembly --device cuda
```

The v9 run reused dense learned outputs from v4 and reran the final fixed
geometry policy with component diagnostics. It is not evidence of a new model
inference run at v9.

## Artifact locations

The large artifacts are intentionally excluded from Git:

- `artifacts/learned_runs/2026-11-30-warehouse-cross-scene-v9/suite_results.json`
- `artifacts/learned_runs/2026-11-30-warehouse-cross-scene-v9/report.md`
- `artifacts/learned_runs/2026-11-30-warehouse-cross-scene-v9/robust_box/<scene>/visual_log/`
- `reports/parallel/evaluation_scale/WAREHOUSE_AGGREGATE_TARGET_REPORT.md`
