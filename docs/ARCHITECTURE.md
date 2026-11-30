# Pipeline Architecture and Data Contracts

## Scope

The implementation targets controlled solid-box reconstruction from a fixed
multi-view capture. It is a research/demo pipeline, not a general warehouse
perception product.

## Repository boundary

The Git repository owns the learned front-end and dense-output contracts.
Reconstructed-ArUco scaling, aggregate robust-box geometry, dataset adaptation,
evaluation, and visual-log generation are project-level components under the
parent workspace. This document specifies their contracts and evidence, but
does not claim that those modules are vendored into the Git tree.

## Stage contracts

### 1. Detection coordinates

Grounding DINO boxes and SAM masks are produced in original RGB pixel
coordinates. Cross-view association must receive the original RGB
`(width, height)`, not the resized MASt3R preprocessing size.

Failure retained from the engineering history: using preprocessing dimensions
for original-resolution boxes made the tracker lose a long-aspect target after
one view.

### 2. Cross-view association

`mast3r.cross_view_target.associate_cross_view_target` selects a target
trajectory and, when appropriate, a nearby candidate group. Inputs are detector
boxes plus original image sizes. The module does not read GT masks or object
identities.

The association output contains:

- selected detections and raw candidate indices for every view;
- anchor view/candidate;
- per-view aggregate centers; and
- per-view candidate counts for diagnostics.

If no candidates exist, or a trajectory is lost, the selected view remains
empty. In `single_target_mode`, an empty view sets its geometry mask to false.
Background fallback is forbidden.

### 3. Dense geometry shape contract

`mast3r.geometry_contract` validates the exact relationship:

```text
view_count(RGB) = view_count(points) = view_count(masks)
points[v]       = (H_v, W_v, 3)
mask[v]         = (H_v, W_v)
```

A flat `(H*W, 3)` cloud is normalized to `(H, W, 3)` only when the element count
matches exactly. Every other mismatch raises. Export never uses an unchecked
reshape that could silently reorder geometry.

### 4. Floor alignment and baseline

The demo floor path fits a deterministic RANSAC plane and rotates the cloud and
camera-to-world matrices by the same transform. It rejects floor residual points
outside a valid foreground mask, preserving the visible bottom of the target.

The elevation map remains an explicit baseline. It is not the accepted general
geometry representation and must not be described as watertight shape.

### 5. Camera gate

A scene is eligible for metric volume only after camera registration checks
pass. Camera-gate failure keeps its artifacts but does not contribute to valid
accuracy aggregates.

### 6. Non-oracle scale gate

ArUco corners are detected in original RGB, transformed into model-image and
pointmap coordinates, and sampled in reconstructed 3D. The median of nine
witness-derived scales and its r90 residual determine validity.

GT camera poses, GT dimensions, GT volume, and eval-only alignment scale are
forbidden inputs. Invalid scale yields an invalid/null metric volume.

### 7. Geometry candidate and volume

The project-level benchmark harness supports:

- elevation-map baseline;
- aggregate target evaluation;
- component-aware upright robust boxes;
- TSDF and occupancy candidates; and
- mesh/visible-surface metrics.

For aggregate geometry, dense floor-aligned XY footprint cores determine
component count. One core uses the complete target cloud. Multiple cores retain
their observed separation, reassign nearby points, fit each component, and sum
occupied component volumes. A single circumscribed box is not used when an
observed air gap separates solids.

## Acceptance separation

The following statuses are independent:

1. **camera-valid**: camera gate passed;
2. **metric-valid**: camera and non-oracle ArUco gates passed;
3. **volume-pass**: metric volume is within the configured preview/formal gate;
4. **shape-pass**: occupancy, dimension, and surface criteria pass.

Reporting `metric-valid` as an accuracy pass is incorrect.

## Known limits

- Synthetic geometry and appearance do not establish real-world robustness.
- The current aggregate implementation assumes solid boxes on a floor-aligned
  support plane.
- Rotated/tilted geometry remains the worst current volume and shape case.
- Stacked and separated boxes can pass scalar volume while failing occupancy,
  dimensions, and visible-surface fidelity.
- Hollow boxes and arbitrary irregular objects are outside scope.
