# MASt3R Reconstruction with DINO/SAM and Gated Volume Estimation

<p align="center">
  <img src="assets/demo_tsdf_volume.png" alt="Reconstruction and volume demo" width="600"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-orange.svg" alt="License">
  <img src="https://img.shields.io/badge/GPU-CUDA%2012.8-green.svg" alt="CUDA">
  <a href="https://github.com/naver/mast3r"><img src="https://img.shields.io/badge/Based%20on-MASt3R-blueviolet.svg" alt="Based on MASt3R"></a>
</p>

## Position and scope

This repository is a research and demonstration system for controlled,
solid-box reconstruction. It is not a commercial product and is not an
arbitrary-scene end-to-end perception system. The accepted capture family uses
about eight close-up views with a roughly 90-degree arc, at least 60% adjacent
overlap, and a visible metric-scale reference.

The pipeline combines:

- Grounding DINO boxes and SAM masks;
- non-GT cross-view target association;
- MASt3R multi-view reconstruction;
- camera and reconstructed-ArUco fail-closed gates;
- a deterministic elevation-map baseline in the interactive demo; and
- project-level aggregate component robust-box, TSDF, mesh, and occupancy
  evaluation.

Ground truth is evaluation-only. It is never used to choose a detector
candidate or to generate a predicted volume.

### Repository boundary

This Git repository contains the learned reconstruction front-end, target
association, deterministic floor/elevation baseline, and public contract tests.
The versioned warehouse adapter, reconstructed-ArUco implementation,
aggregate robust-box/mesh/occupancy candidates, evaluator, and visual-log
generator currently live in the parent `3D_Perception_Volume_Estimation`
project workspace. The sections below describe the complete measured system and
identify those external components rather than implying that every benchmark
module is vendored here.

## Data flow

```text
original RGB views
  -> Grounding DINO candidates on original-resolution coordinates
  -> SAM masks
  -> cross-view target trajectory / aggregate target group
  -> MASt3R sparse global alignment and dense pointmaps
  -> RGB/cloud/mask dimensional contract validation
  -> camera gate
  -> reconstructed-ArUco nine-witness scale gate
  -> geometry candidate
       elevation-map baseline (interactive demo)
       aggregate robust box / TSDF / occupancy (benchmark harness)
  -> metric volume only when camera and scale gates pass
```

The detector image size must be the original RGB size. Passing MASt3R's resized
preprocessing dimensions into the tracker is a known coordinate-bug failure
mode and is retained as a negative example in the project benchmark history.

## Reconstructed ArUco scale

The scale estimator:

1. detects markers in the original RGB frames;
2. maps original-image corners through the actual crop/resize transform;
3. samples reconstructed 3D marker corners from the pointmap;
4. computes a median scale from nine witnesses; and
5. rejects the scale when IDs, support, displacement, or residual checks fail.

If the scale is invalid, `volume_m3` is `null`/invalid. The pipeline must not
fall back to MASt3R system units, a GT dimension, a GT volume, or an alignment
scale.

## Cross-view target association

`mast3r/cross_view_target.py` replaces independent largest-bbox selection with
a non-GT trajectory model:

- the anchor candidate combines normalized bbox area with a controlled-capture
  lower-center prior;
- adjacent views are linked by center movement, area ratio, and aspect ratio;
- nearby candidates can be represented as one aggregate pallet target; and
- a lost track produces an empty mask rather than silently reverting to
  background geometry.

No GT mask or GT instance identity is read by this module.

## Synthetic cross-scene v9 evidence

The fixed protocol used the same detector prompt, all eight views, camera and
ArUco gates, footprint clustering values, and robust-box trims for every scene.
All attempted scenes remain in the denominator.

| Scene | Metric valid | Volume <= 15% | Shape pass | Volume error | Occupancy IoU | Dimension error | F-score |
|---|---|---:|---:|---:|---:|---:|---:|
| `long_aspect_box` | yes | yes | yes | 9.30% | 0.8335 | 6.26% | 0.8837 |
| `rotated_tilted_box` | yes | no | no | 19.12% | 0.6565 | 14.88% | 0.4653 |
| `stacked_boxes` | yes | yes | no | 12.25% | 0.6723 | 6.35% | 0.5648 |
| `two_box_assembly` | yes | yes | no | 7.59% | 0.5988 | 19.65% | 0.4730 |

Aggregate facts:

- attempted scenes: 4;
- metric-valid after camera and non-oracle scale gates: 4;
- 15% volume-preview passes: 3;
- provisional shape passes: 1;
- volume-error median: 10.77%;
- volume-error p90: 19.12%.

`metric-valid` only means that camera registration and metric scale passed. It
does not mean the volume or shape acceptance criteria passed.

The formal demo acceptance remains the 10% median volume gate, 20% p90 gate,
occupancy IoU >= 0.75, and dimension error <= 10%. The v9 aggregate does not
pass: median volume error is 10.77%, occupancy IoU is 0.665 median, and only
one of four scenes passes the provisional shape criteria. The 15% target is an
interim engineering milestone, not a replacement for the formal gate.

These are synthetic controlled scenes. They do not establish real-world
generalization.

The full results, failed paths, and reproduction commands live in the parent
project workspace:

- `reports/parallel/evaluation_scale/WAREHOUSE_AGGREGATE_TARGET_REPORT.md`
- `docs/ENGINEERING_ITERATION_LOG.md`
- `artifacts/learned_runs/2026-11-30-warehouse-cross-scene-v9/`

Large runs and datasets are intentionally not stored in this Git repository.

## Installation

Python 3.11 is the verified interpreter. The measured learned environment uses
PyTorch 2.7.1 with CUDA 12.8 on an NVIDIA RTX 4070 12 GB. `nvcc` is not
required because MASt3R can use its PyTorch RoPE fallback.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe `
  --index-url https://download.pytorch.org/whl/cu128 `
  torch==2.7.1 torchvision==0.22.1
uv pip install --python .venv\Scripts\python.exe `
  -r requirements.txt `
  -r dust3r\requirements.txt
```

SAM is pinned to the verified upstream commit in `requirements.txt`. The
official model checkpoints are intentionally ignored by Git:

```powershell
New-Item -ItemType Directory -Force checkpoints
curl.exe -L `
  https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth `
  -o checkpoints\MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
```

Grounding DINO and SAM download their model assets on first use. Review model
source and license terms before redistributing any cache or checkpoint.

## Usage

The Gradio demo exposes the learned reconstruction and elevation baseline:

```powershell
python mast3r\demo_dino.py `
  --model checkpoints\MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth `
  --device cuda
```

The demo reports elevation volume in system units and explicitly labels metric
scale as uncalibrated. A metric value must come through the ArUco-gated
benchmark path; it is not fabricated by the interactive elevation button.

Run the lightweight public contract tests:

```powershell
python -m pytest tests -q
python -m py_compile `
  mast3r\demo_dino.py `
  mast3r\volume_estimator.py `
  mast3r\cross_view_target.py `
  mast3r\geometry_contract.py `
  mast3r\cloud_opt\sparse_ga.py
```

## Demo package availability

The accepted project-level demo UI/package was validated locally, but its
packaged scene contains private third-party appearance assets whose
redistribution rights are not granted. It is therefore intentionally absent
from this public repository. Code changes must not add those assets, generated
runs, masks, videos, meshes, point clouds, checkpoints, virtual environments,
or caches.

See `docs/DEMO_ACCEPTANCE.md`, `docs/ARCHITECTURE.md`, and
`docs/BENCHMARK_V9.md` for the contract, implementation boundaries, and honest
result interpretation.

## License and attribution

This project is a modified version of [MASt3R](https://github.com/naver/mast3r)
and [DUSt3R](https://github.com/naver/dust3r) by NAVER Corporation. The
upstream source and dependent model terms include non-commercial restrictions.
The repository remains under CC BY-NC-SA 4.0; it is not relicensed.

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [CHECKPOINTS_NOTICE](CHECKPOINTS_NOTICE)
for the full attribution and model/dataset notice set.
