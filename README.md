<p align="center">
  <a href="#accepted-evidence">
    <img src="assets/readme/hero-audit-instrument.png" width="100%"
         alt="Audit Instrument hero: Warehouse Volume Audit, eight controlled RGB views, an actual Unreal render, accepted volume and occupancy results, and camera, ArUco, and cubic-metre gate labels">
  </a>
</p>

<p align="center">
  <a href="https://github.com/ZTCY/warehouse-volume-audit/actions/workflows/ci.yml">
    <img src="https://github.com/ZTCY/warehouse-volume-audit/actions/workflows/ci.yml/badge.svg?branch=main&style=flat-square"
         alt="CI status">
  </a>
  <img src="https://img.shields.io/badge/PYTHON-3.11%2B-0E151A?style=flat-square&labelColor=63B3A5"
       alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/PYTORCH-2.7-0E151A?style=flat-square&labelColor=495762"
       alt="PyTorch 2.7">
  <img src="https://img.shields.io/badge/LICENSE-CC%20BY--NC--SA%204.0-0E151A?style=flat-square&labelColor=D58A5F"
       alt="CC BY-NC-SA 4.0 license">
</p>

**Audit eight controlled RGB views into a metric volume estimate only when the
camera and reconstructed-ArUco gates pass.** Built for 3D perception and
robotics engineers who need explicit evidence boundaries, not a general
warehouse-perception claim.

<sub><code>AUDIT / 01 · PROOF</code></sub>

## Accepted evidence

<table>
  <tr>
    <td>
      <a href="assets/readme/audit-ui-overview.jpg">
        <img src="assets/readme/audit-ui-overview.jpg"
             alt="Actual Warehouse Volume Audit interface showing the accepted synthetic cuboid overview"
             width="100%">
      </a>
    </td>
  </tr>
  <tr>
    <td><sub>Actual accepted UI. Exact metrics remain in the Markdown table below.</sub></td>
  </tr>
</table>

One controlled synthetic cuboid, captured from eight overlapping views,
produced a **0.1049 m³** metric prediction against a **0.1080 m³**
evaluation-only reference.

<code>CAMERA / PASS</code> &nbsp; <code>ARUCO / PASS</code> &nbsp;
<code>m³ / VALID</code> &nbsp; <code>SCOPE / CONTROLLED</code>

| Readout | Accepted scene |
|---|---:|
| Volume error | **2.838%** |
| Occupancy IoU | **0.8177** |
| Dimension error | **3.53%** |
| Reconstructed ArUco scale | **0.901776 units/m** |

<p align="center">
  <a href="assets/readme/figures/accepted-scene-gates.png">
    <img src="assets/readme/figures/accepted-scene-gates.png"
         alt="Accepted volume error, occupancy IoU, and dimension error compared with formal thresholds"
         width="100%">
  </a>
</p>

The three accepted-scene gates pass. F-score is intentionally omitted because
it is a reported surface metric, not an acceptance gate.

This is a **Controlled synthetic single-cuboid demo**, not a general warehouse perception system. The result **does not establish cross-scene or real-world accuracy**.

<sub><code>AUDIT / 02 · MECHANISM</code></sub>

## What it does

1. Grounding DINO detects the target and SAM produces its mask.
2. Cross-view association follows the target without ground-truth identity.
3. MASt3R reconstructs dense geometry from the eight-view capture.
4. A reconstructed ArUco board supplies metric scale.
5. Volume and shape metrics are published only after the camera and scale
   gates pass.

```text
8 RGB views -> CAMERA gate -> target association -> MASt3R -> ARUCO gate -> METRIC OUTPUT
```

Ground truth is evaluation-only. It never selects a candidate, associates a
target, sets metric scale, or changes the predicted volume.

The public tree owns the learned front-end, association, deterministic floor
baseline, and dimensional contracts. The warehouse adapter, aggregate geometry
candidates, evaluator, and visual-log generator remain in the parent project
workspace. See [Architecture](docs/ARCHITECTURE.md).

### Controlled scene coverage

These are clean synthetic layout previews, not learned benchmark results.

| Brick grid | Tall stack | Long aspect |
|---|---|---|
| [![Unreal render of a brick-grid pallet load](assets/readme/warehouse-brick-grid-grid.jpg)](assets/readme/warehouse-brick-grid-grid.jpg) | [![Unreal render of a tall stacked pallet load](assets/readme/warehouse-tall-stack.jpg)](assets/readme/warehouse-tall-stack.jpg) | [![Unreal render of a long-aspect pallet load](assets/readme/warehouse-long-aspect.jpg)](assets/readme/warehouse-long-aspect.jpg) |
| Repeated box grid | Vertical extent | Horizontal extent |

<p align="center">
  <a href="assets/readme/figures/v9-gate-funnel.png">
    <img src="assets/readme/figures/v9-gate-funnel.png"
         alt="V9 gate funnel: four attempted, four metric-valid, three volume-preview-pass, and one shape-pass scene"
         width="100%">
  </a>
</p>

The funnel keeps the full four-scene denominator and marks the formal gate as
not passed.

<sub><code>AUDIT / 03 · QUICKSTART</code></sub>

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

The elevation baseline is intentionally uncalibrated. A metric value must pass
the reconstructed-ArUco benchmark path.

Run the public contract suite:

```powershell
python -m pytest tests -q
```

<sub><code>AUDIT / 04 · CROSS-SCENE</code></sub>

## v9 snapshot

All four attempted scenes remain in the denominator. The detector prompt, view
count, gates, clustering values, and robust-box trims are fixed across the suite.

<p align="center">
  <a href="assets/readme/figures/v9-volume-error.png">
    <img src="assets/readme/figures/v9-volume-error.png"
         alt="Horizontal bar chart of volume error for four v9 scenes against the 15 percent preview threshold"
         width="100%">
  </a>
</p>

<p align="center">
  <a href="assets/readme/figures/v9-volume-shape.png">
    <img src="assets/readme/figures/v9-volume-shape.png"
         alt="Scatter plot showing volume error against occupancy IoU for four v9 scenes"
         width="100%">
  </a>
</p>

The first chart isolates scalar-volume success. The second makes the limiting
trade-off visible: three scenes pass the 15% preview volume threshold, but only
one also passes the provisional shape gate.

Figure values are parsed from the repository Markdown and recorded in the
[data snapshot](assets/readme/figures/v9_metrics.json) and
[figure manifest](assets/readme/figures/manifest.json). The table below remains
the accessible, copyable source layer.

| Scene | Metric valid | Volume ≤15% | Shape pass | Volume error | Occupancy IoU |
|---|---:|---:|---:|---:|---:|
| Long-aspect box | yes | yes | yes | **9.30%** | **0.8335** |
| Rotated / tilted box | yes | no | no | 19.12% | 0.6565 |
| Stacked boxes | yes | yes | no | 12.25% | 0.6723 |
| Two-box assembly | yes | yes | no | **7.59%** | 0.5988 |

**v9 status:** **4/4 metric-valid**, **3/4 volume passes** at the 15% preview
threshold, and **1/4 shape passes**. Median volume error is **10.77%**, p90 is
**19.12%**, and median occupancy IoU is **0.6644**. The formal gate has not passed because shape fidelity remains limiting.

<p align="center">
  <a href="assets/readme/figures/v9-metrics-matrix.png">
    <img src="assets/readme/figures/v9-metrics-matrix.png"
         alt="Large-label matrix of v9 pass states, occupancy IoU, and dimension error"
         width="100%">
  </a>
</p>

<table>
  <tr>
    <td>
      <a href="assets/readme/annotated-long-aspect.jpg">
        <img src="assets/readme/annotated-long-aspect.jpg"
             alt="Two clean Unreal views of the long-aspect scene with green instance boxes and yellow aggregate geometry"
             width="100%">
      </a>
    </td>
  </tr>
  <tr>
    <td><sub>Long-aspect geometry: green instance boxes; yellow aggregate geometry. Labels are outside the image.</sub></td>
  </tr>
</table>

The long-aspect scene passes the provisional shape check. Other layouts can
pass scalar volume while failing occupancy, so volume alone is not evidence of
a correct reconstruction. See [Benchmark v9](docs/BENCHMARK_V9.md) for the full
protocol and failed paths.

<sub><code>AUDIT / 05 · OUTPUT</code></sub>

## Capture and measured output

The capture contract is eight RGB views over an approximately 90-degree
close-up arc with at least 60% adjacent overlap and a metric reference in view.

<table>
  <tr>
    <td>
      <a href="assets/readme/eight-view-capture.jpg">
        <img src="assets/readme/eight-view-capture.jpg"
             alt="Eight clean Unreal RGB views arranged as a four-by-two capture contact sheet"
             width="100%">
      </a>
    </td>
  </tr>
  <tr>
    <td><sub>Eight actual RGB views. No camera IDs, scene IDs, or split labels are embedded.</sub></td>
  </tr>
</table>

<table>
  <tr>
    <td>
      <a href="assets/readme/audit-geometry.jpg">
        <img src="assets/readme/audit-geometry.jpg"
             alt="Accepted predicted and ground-truth cuboid geometry with camera, ArUco, and cubic-metre gate states"
             width="100%">
      </a>
    </td>
  </tr>
  <tr>
    <td><sub>Prediction / GT geometry and gate status. Exact metrics appear only in Markdown.</sub></td>
  </tr>
</table>

<sub><code>AUDIT / 06 · BOUNDARY</code></sub>

## Scope and limitations

> [!WARNING]
> v9 is not a formal acceptance pass. The 15% volume threshold is a preview
> milestone, not the 10% formal gate. The accepted result belongs to one
> controlled synthetic solid-box scene.

**In scope:** one pallet-scale target, homogeneous solid boxes, tight stacking,
a controlled close-up multi-view arc, and comparison against synthetic ground
truth.

**Out of scope:** arbitrary warehouses, mixed-SKU counting, hollow or irregular
objects, real-world generalization claims, and unattended capture without
overlap or metric-reference quality control.

The accepted packages, meshes, masks, checkpoints, run artifacts, and raw
third-party appearance assets are intentionally excluded. Public imagery is
render-derived evidence with attribution; no asset author endorses the project.

<sub><code>AUDIT / 07 · DETAIL</code></sub>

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
├── tests/                   # Public contract and README asset checks
├── docs/                    # Architecture, benchmark, acceptance, attribution
├── assets/readme/           # Audit Instrument hero and clean README evidence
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
| [Visual generation](docs/README_VISUALS.md) | Asset generation and 900 px acceptance checklist |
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
