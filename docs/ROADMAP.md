# Engineering Roadmap

The project is optimized around controlled, single-pallet captures of solid,
homogeneous boxes. Research expansion beyond that scope should not block the
engineering acceptance work.

## P0 — Formal acceptance

- Reduce median cross-scene volume error from 10.77% to at most 10%.
- Raise median occupancy IoU from 0.6644 to at least 0.75.
- Reduce median dimension error from 10.61% to at most 10%.
- Preserve fail-closed camera and metric-scale behavior.

## P1 — Hard cases

- Improve rotated and tilted box recovery.
- Reduce sparse-surface ghosting in stacked and separated-box scenes.
- Add repeated-run determinism checks for geometry and visual logs.
- Test degraded overlap, missing ArUco witnesses, and small scale residuals.

## P2 — Product packaging

- Expose a single command that writes manifest, metrics, point cloud/GLB, and
  visual report into a versioned acceptance package.
- Add an operator-facing capture-quality screen.
- Add a machine-readable acceptance report to CI without publishing restricted
  datasets or appearance assets.

## Evidence policy

Every roadmap claim must distinguish:

1. camera-valid;
2. metric-valid;
3. volume-pass; and
4. shape-pass.

These statuses are independent. A project cannot substitute a scalar volume
pass for shape fidelity or real-world validation.
