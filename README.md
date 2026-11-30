<p align="center">
  <a href="#accepted-evidence">
    <img src="assets/readme/hero.svg" width="100%"
         alt="Warehouse Volume Audit: auditable metric volume from eight controlled RGB views, with an accepted synthetic case and explicit gated metric path">
  </a>
</p>

<p align="center">
  <a href="https://github.com/ZTCY/warehouse-volume-audit/actions/workflows/ci.yml">
    <img src="https://github.com/ZTCY/warehouse-volume-audit/actions/workflows/ci.yml/badge.svg"
         alt="CI status">
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-365F78.svg"
       alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/PyTorch-2.7-495762.svg"
       alt="PyTorch 2.7">
  <img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-6C7780.svg"
       alt="CC BY-NC-SA 4.0 license">
</p>

**For 3D perception and robotics engineers who need an auditable metric
estimate from a controlled capture.** This repository exposes the learned
front-end, cross-view target association, geometry contracts, and fail-closed
metric rules. Start with the accepted evidence below, then inspect the v9
cross-scene limits before adopting it.

## Accepted evidence

![Accepted Warehouse Volume Audit UI showing a controlled cuboid, eight RGB views, 2.838% volume error, and 0.8177 occupancy IoU](assets/demo/overview.jpg)

One controlled synthetic cuboid, captured from eight overlapping views,
produced a **0.1049 m³** metric prediction against a **0.1080 m³**
evaluation-only reference. The camera and reconstructed-ArUco scale gates both
passed.

| Signal | Accepted scene |
|---|---:|
| Volume error | **2.838%** |
| Occupancy IoU | **0.8177** |
| Dimension error | **3.53%** |
| Reconstructed ArUco scale | **0.901776 units/m** |

This is a **Controlled synthetic single-cuboid demo**, not a general warehouse perception system. The result **does not establish cross-scene or real-world accuracy**.

## What it does

The project turns a short controlled capture into an evidence trail rather than
an unqualified number:

1. detect the target with Grounding DINO and segment it with SAM;
2. associate the target across adjacent views without ground-truth identity;
3. reconstruct dense geometry with MASt3R;
4. recover metric scale from a reconstructed ArUco reference; and
5. publish volume and shape metrics only after the camera and scale gates pass.

Ground truth is evaluation-only. It never selects a candidate, associates a
target, sets metric scale, or changes the predicted volume.

```mermaid
flowchart LR
    A[8 RGB views] --> B[Grounding DINO]
    B --> C[SAM masks]
    C --> D[Cross-view association]
    D --> E[MASt3R reconstruction]
    E --> F[Dimensional contracts]
    F --> G{Camera gate}
    G -->|fail| X[Invalid metric output]
    G -->|pass| H{ArUco scale gate}
    H -->|fail| X
    H -->|pass| I[Geometry candidate]
    I --> J[Volume and shape metrics]
```

The public tree owns the learned front-end, association, deterministic floor
baseline, and dimensional contracts. The warehouse adapter, aggregate
geometry candidates, evaluator, and visual-log generator remain in the parent
project workspace. See [Architecture](docs/ARCHITECTURE.md) for the boundary.

## Controlled scene coverage

The renders below show three synthetic layouts used to probe aspect ratio and
stacking. They are **scene/layout previews**, not learned benchmark results.

| Brick-grid load | Tall stack | Long-aspect load |
|---|---|---|
| [![Unreal render of a regular brick-grid pallet load](assets/readme/warehouse-brick-grid.jpg)](assets/readme/warehouse-brick-grid.jpg) | [![Unreal render of a tall stacked pallet load](assets/readme/warehouse-tall-stack.jpg)](assets/readme/warehouse-tall-stack.jpg) | [![Unreal render of a long-aspect pallet load](assets/readme/warehouse-long-aspect.jpg)](assets/readme/warehouse-long-aspect.jpg) |
| Repeated box grid | Vertical extent | Horizontal extent |

The capture contract is eight RGB views over an approximately 90-degree
close-up arc with at least 60% adjacent overlap and a metric reference in view.

![Eight-view capture gallery from the accepted Warehouse Volume Audit UI](assets/readme/eight-view-capture.jpg)

## Cross-scene v9 snapshot

v9 keeps all four attempted scenes in the denominator and fixes the detector
prompt, view count, gates, clustering values, and robust-box trims across the
suite.

| Scene | Metric valid | Volume ≤15% | Shape pass | Volume error | Occupancy IoU |
|---|---:|---:|---:|---:|---:|
| Long-aspect box | yes | yes | yes | **9.30%** | **0.8335** |
| Rotated / tilted box | yes | no | no | 19.12% | 0.6565 |
| Stacked boxes | yes | yes | no | 12.25% | 0.6723 |
| Two-box assembly | yes | yes | no | **7.59%** | 0.5988 |

**v9 status:** **4/4 metric-valid**, **3/4 volume passes** at the 15% preview
threshold, and **1/4 shape passes**. Median volume error is **10.77%**, p90 is
**19.12%**, and median occupancy IoU is **0.6644**. The formal gate has not passed because shape fidelity remains limiting.

![Two-view projection for the long-aspect scene, showing green box instances and yellow aggregate geometry](assets/readme/annotated-long-aspect.jpg)

The long-aspect case passes the provisional shape check. Scalar volume can pass
while occupancy remains low in other layouts, so volume alone is not treated as
evidence of a correct reconstruction.

See [Benchmark v9](docs/BENCHMARK_V9.md) for the fixed protocol, failed paths,
and full metrics.

## Measured output

<table>
  <tr>
    <td width="50%">
      <a href="assets/demo/geometry.jpg">
        <img src="assets/demo/geometry.jpg"
             alt="Prediction and ground-truth geometry with camera registration and ArUco scale gates"
             width="100%">
      </a>
    </td>
    <td width="50%">
      <a href="assets/demo/metrics.jpg">
        <img src="assets/demo/metrics.jpg"
             alt="Machine-generated shape and evaluation metrics for the accepted cuboid"
             width="100%">
      </a>
    </td>
  </tr>
  <tr>
    <td><strong>Geometry and gates.</strong> Prediction, GT overlay, camera
    registration, and reconstructed metric scale.</td>
    <td><strong>Machine-generated metrics.</strong> Shape, occupancy, surface,
    and gate diagnostics for the same accepted scene.</td>
  </tr>
</table>

## Scope and limitations

> [!IMPORTANT]
> v9 is not a formal acceptance pass. The 15% volume threshold is a preview
> milestone, not the 10% formal gate. The 2.838% result belongs to one
> controlled synthetic solid-box scene.

**In scope:** one pallet-scale target, homogeneous solid boxes, tight stacking,
a controlled close-up multi-view arc, and comparison against synthetic ground
truth.

**Out of scope:** arbitrary warehouses, mixed-SKU counting, hollow or irregular
objects, real-world generalization claims, and unattended capture without
overlap or metric-reference quality control.

The accepted packages, meshes, masks, checkpoints, run artifacts, and raw
third-party appearance assets are intentionally excluded. Public screenshots
are render-derived evidence with attribution; no asset author endorses the
project.

## Quickstart

Python 3.11 and an NVIDIA CUDA environment are recommended. The verified
reference environment uses PyTorch 2.7.1 with CUDA 12.8.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe `
  --index-url https://download.pytorch.org/whl/cu128 `
  torch==2.7.1 torchvision==0.22.1
uv pip install --python .venv\Scripts\python.exe `
  -r requirements.txt `
  -r dust3r\requirements.txt
```

Download the MASt3R checkpoint:

```powershell
New-Item -ItemType Directory -Force checkpoints
curl.exe -L `
  https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth `
  -o checkpoints\MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
```

Launch the interactive reconstruction demo:

```powershell
python mast3r\demo_dino.py `
  --model checkpoints\MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth `
  --device cuda
```

The interactive elevation baseline is intentionally uncalibrated. A metric
value must pass the reconstructed-ArUco benchmark path.

Run the lightweight public contract suite:

```powershell
python -m pytest tests -q
```

## Engineering contracts

- **Original-coordinate detector contract:** DINO boxes and SAM masks are
  checked against original RGB dimensions.
- **Fail-closed association:** a lost target track produces an empty mask
  instead of silently selecting background geometry.
- **Exact dense-shape validation:** RGB, pointmap, and mask dimensions must
  agree; unsafe reshapes are rejected.
- **Metric fail-closed:** camera or ArUco gate failure produces an invalid
  metric volume rather than falling back to system units or GT dimensions.
- **No oracle geometry:** GT masks, identities, dimensions, volumes, poses, and
  alignment scales are evaluation-only.

## Repository map

```text
.
├── mast3r/                  # Front-end, target association, geometry contracts
├── tests/                   # Fast public contract and packaging tests
├── docs/                    # Architecture, benchmark, acceptance, attribution
├── assets/readme/           # Hero, controlled renders, capture, previews
├── assets/demo/             # Accepted render-derived UI evidence
├── demo_dino.py             # Compatibility entry point
├── requirements.txt         # Additional project dependencies
└── dust3r/                  # Upstream dependency tree
```

## Documentation and license

| Document | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Stage contracts, gates, and repository boundary |
| [Benchmark v9](docs/BENCHMARK_V9.md) | Fixed protocol, metrics, and failed paths |
| [Acceptance criteria](docs/DEMO_ACCEPTANCE.md) | Formal definition of done |
| [Asset attributions](docs/ASSET_ATTRIBUTIONS.md) | Image provenance, CC BY 4.0, and Unreal terms |
| [Roadmap](docs/ROADMAP.md) | Remaining engineering priorities |
| [Changelog](CHANGELOG.md) | Repository-level milestones |

If you reference this implementation, use [CITATION.cff](CITATION.cff). It is a
modified version of [MASt3R](https://github.com/naver/mast3r) and
[DUSt3R](https://github.com/naver/dust3r) by NAVER Corporation. Upstream source
and model terms include non-commercial restrictions; this repository remains
under **CC BY-NC-SA 4.0** and is not relicensed. See [LICENSE](LICENSE),
[NOTICE](NOTICE), [CHECKPOINTS_NOTICE](CHECKPOINTS_NOTICE), and
[Asset attributions](docs/ASSET_ATTRIBUTIONS.md).

<sub>Formerly `MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization`.</sub>
