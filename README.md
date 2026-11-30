<div align="center">

# Warehouse Volume Audit

**Metric 3D reconstruction and volume estimation for controlled captures of
solid, homogeneous pallet stacks.**

[![Tests](https://github.com/ZTCY/warehouse-volume-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/ZTCY/warehouse-volume-audit/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.7](https://img.shields.io/badge/PyTorch-2.7-EE4C2C.svg)](https://pytorch.org/)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)

[Results](#results) · [Pipeline](#pipeline) · [Quickstart](#quickstart) ·
[Limitations](#scope-and-limitations) · [Documentation](#documentation)

<a href="assets/demo/overview.jpg">
  <img src="assets/demo/overview.jpg"
       alt="Warehouse Volume Audit showing a controlled synthetic cuboid, 2.838% volume error, and 0.818 occupancy IoU"
       width="100%">
</a>

</div>

> [!IMPORTANT]
> This is a **Controlled synthetic single-cuboid demo**, not a general
> warehouse perception system. The measured volume error is **2.838%** for this one
> scene and **does not establish cross-scene or real-world accuracy**. Across
> the four-scene v9 suite, the system records **4/4 metric-valid**,
> **3/4 volume passes** at the 15% preview threshold, and **1/4 shape passes**.

## Why this project exists

Warehouse operators often estimate whether a pallet is full by visual
inspection. This project turns a short multi-view capture into an auditable
metric estimate:

1. detect and segment the target;
2. associate the target across adjacent views without ground-truth identity;
3. reconstruct dense geometry with MASt3R;
4. recover metric scale from a reconstructed ArUco reference; and
5. publish a volume only when the camera and scale gates pass.

The intended operating assumption is narrow and explicit: **one pallet,
homogeneous solid boxes, tight stacking, and a controlled capture arc**.

## Results

### Representative accepted scene

| Signal | Result | Meaning |
|---|---:|---|
| Predicted volume | **0.1049 m³** | Metric-gated reconstruction |
| Ground-truth volume | **0.1080 m³** | Evaluation only |
| Relative volume error | **2.838%** | Single accepted synthetic scene |
| Occupancy IoU | **0.8177** | Shape agreement |
| Dimension error | **3.53%** | Cuboid dimensions |
| ArUco scale | **0.901776 units/m** | Accepted from 8 views |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="assets/demo/geometry.jpg">
        <img src="assets/demo/geometry.jpg"
             alt="Predicted and ground-truth geometry with camera and ArUco gates"
             width="100%">
      </a><br>
      <sub><strong>Geometry:</strong> prediction, GT overlay, camera gate, and
      reconstructed metric scale.</sub>
    </td>
    <td align="center" width="50%">
      <a href="assets/demo/metrics.jpg">
        <img src="assets/demo/metrics.jpg"
             alt="Machine-generated shape and evaluation metrics"
             width="100%">
      </a><br>
      <sub><strong>Evaluation:</strong> machine-generated shape, occupancy, and
      surface metrics.</sub>
    </td>
  </tr>
</table>

### Cross-scene v9 snapshot

All four attempted scenes remain in the denominator. The fixed protocol uses
the same detector prompt, eight views, gates, clustering values, and robust-box
trims for every scene.

| Scene | Metric valid | Volume ≤15% | Shape pass | Volume error | Occupancy IoU |
|---|---:|---:|---:|---:|---:|
| Long-aspect box | yes | yes | yes | **9.30%** | **0.8335** |
| Rotated / tilted box | yes | no | no | 19.12% | 0.6565 |
| Stacked boxes | yes | yes | no | 12.25% | 0.6723 |
| Two-box assembly | yes | yes | no | **7.59%** | 0.5988 |

**Aggregate:** median volume error **10.77%**, p90 volume error **19.12%**,
median occupancy IoU **0.6644**. The formal acceptance gate is not yet passed
because shape fidelity remains the limiting factor.

See [BENCHMARK_V9.md](docs/BENCHMARK_V9.md) for the protocol, failed paths, and
full metrics.

## Pipeline

```mermaid
flowchart LR
    A[8 RGB views] --> B[Grounding DINO]
    B --> C[SAM masks]
    C --> D[Cross-view target association]
    D --> E[MASt3R dense reconstruction]
    E --> F[Dimensional contracts]
    F --> G{Camera gate}
    G -->|fail| X[Invalid metric output]
    G -->|pass| H{ArUco scale gate}
    H -->|fail| X
    H -->|pass| I[Geometry candidate]
    I --> J[Metric volume and shape metrics]
```

Ground truth is evaluation-only. It never selects a detector candidate,
associates a target, sets metric scale, or generates a predicted volume.

The public tree owns the learned front-end, target association, deterministic
floor baseline, and dimensional contracts. The versioned warehouse adapter,
aggregate robust-box/mesh/occupancy candidates, evaluator, and visual-log
generator remain in the parent project workspace. See
[ARCHITECTURE.md](docs/ARCHITECTURE.md) for the repository boundary.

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

The interactive elevation baseline is intentionally labelled as uncalibrated.
A metric value must pass the reconstructed-ArUco benchmark path.

Run the lightweight public contract suite:

```powershell
python -m pytest tests -q
```

## Repository map

```text
.
├── mast3r/                  # Front-end, target association, geometry contracts
├── tests/                   # Fast public contract and packaging tests
├── docs/                    # Architecture, benchmark, acceptance, attribution
├── assets/demo/             # Accepted render-derived UI evidence
├── demo_dino.py             # Compatibility entry point
├── requirements.txt         # Additional project dependencies
└── dust3r/                  # Upstream dependency tree
```

## Engineering guarantees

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

## Scope and limitations

**In scope**

- controlled close-up multi-view capture;
- one pallet-scale target;
- homogeneous solid boxes;
- tight stacking, without an expected internal hollow volume;
- comparison of aggregate component geometry against synthetic ground truth.

**Out of scope**

- arbitrary warehouses or unconstrained scenes;
- mixed-SKU counting;
- hollow boxes or irregular objects;
- real-world generalization claims;
- fully automatic capture without overlap or metric-reference quality control.

The accepted package, meshes, masks, run artifacts, checkpoints, and raw
third-party appearance assets are intentionally excluded from this repository.
The included UI screenshots are render-derived evidence with attribution. No
asset author endorses this project.

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Stage contracts, gates, and repository boundary |
| [Benchmark v9](docs/BENCHMARK_V9.md) | Fixed protocol, metrics, and failed paths |
| [Acceptance criteria](docs/DEMO_ACCEPTANCE.md) | Formal definition of done |
| [Asset attributions](docs/ASSET_ATTRIBUTIONS.md) | Image provenance and licenses |
| [Roadmap](docs/ROADMAP.md) | Remaining engineering priorities |
| [Changelog](CHANGELOG.md) | Repository-level milestones |

## Citation and license

If you reference this implementation, use the metadata in
[CITATION.cff](CITATION.cff). The project is a modified version of
[MASt3R](https://github.com/naver/mast3r) and
[DUSt3R](https://github.com/naver/dust3r) by NAVER Corporation.

The upstream source and dependent model terms include non-commercial
restrictions. This repository remains under **CC BY-NC-SA 4.0** and is not
relicensed. See [LICENSE](LICENSE), [NOTICE](NOTICE),
[CHECKPOINTS_NOTICE](CHECKPOINTS_NOTICE), and
[ASSET_ATTRIBUTIONS.md](docs/ASSET_ATTRIBUTIONS.md).

<div align="center">
  <sub>Formerly <code>MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization</code></sub>
</div>
