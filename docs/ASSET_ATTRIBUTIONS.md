# Third-Party Visual Asset Attributions

Reviewed 2026-12-01. This file documents the render-derived README images in
`assets/readme/`, the UI screenshots in `assets/demo/`, and the CC BY 4.0
appearance assets visible in them. It does not grant rights to the raw Unreal
assets or imply endorsement by any contributor.

## Attribution for the active scene

The selected volume-audit capture uses these four works:

1. **Set of Cardboard Boxes** — NotAnotherApocalypticCo
   - Source: [Fab listing](https://www.fab.com/listings/79b8d23b-f944-406c-b6fa-1f92688919c2)
   - License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - Use: cardboard-box appearance.

2. **Warehouse Shelving Unit** — Jimbogies
   - Source: [Fab listing](https://www.fab.com/listings/d07fb3b8-6530-40f5-8f94-d33d2def2564)
   - License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - Use: warehouse background dressing.

3. **Pallet wooden 02v1** — Simple Assets Store
   - Source: [Fab listing](https://www.fab.com/listings/ef5b7d13-bec4-4400-9990-06b72782c495)
   - License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - Use: pallet appearance.

4. **Abandoned Room Interior** — Jimbogies
   - Source: [Fab listing](https://www.fab.com/listings/f64db0d5-d098-412b-9a93-92114d915af2)
   - License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - Use: floor and wall appearance.

The Unreal source scene was assembled and rendered, and the acceptance UI
captured the resulting image. Changes include scene assembly, rendering,
UI presentation, screenshot capture, JPEG conversion, cropping, and resize.
The project does not redistribute the raw `.uasset`, texture, or source-package
files.

The Fab listing for **Set of Cardboard Boxes** carries a CC BY label while the
seller text contains a raw-redistribution restriction. The upstream asset audit
therefore treats raw package redistribution as unverified. This repository uses
only render-derived screenshots and does not publish the raw asset package.

## Screenshot provenance

- `assets/demo/overview.jpg`
  - Original: `demo/acceptance/screenshots/iab-01-overview-1280x720.jpg`
  - Modification: copied as the accepted browser capture.
- `assets/demo/geometry.jpg`
  - Original: `demo/acceptance/screenshots/iab-07-viewer-aruco-1280x720.jpg`
  - Modification: copied as the accepted browser capture.
- `assets/demo/metrics.jpg`
  - Original: `demo/ui/screenshots/warehouse-volume-audit-full.png`
  - Modification: cropped to the machine-generated shape-metrics section and
    JPEG-encoded.

## README render provenance

- `assets/readme/warehouse-brick-grid.jpg`
  - Original:
    `warehouse_volume_audit_v1/preview_bundle_run_d/renders/held_out_count_036_brick_grid/cam_005.png`
  - Modification: PNG-to-JPEG conversion with progressive encoding.
  - Use: source render composited into the Audit Instrument hero.
- `assets/readme/warehouse-brick-grid-grid.jpg`
  - Original:
    `warehouse_volume_audit_v1/preview_bundle_run_d/renders/held_out_count_036_brick_grid/cam_002.png`
  - Modification: PNG-to-JPEG conversion with progressive encoding.
- `assets/readme/warehouse-tall-stack.jpg`
  - Original:
    `warehouse_volume_audit_v1/preview_bundle_run_d/renders/held_out_count_036_tall_stack/cam_005.png`
  - Modification: PNG-to-JPEG conversion with progressive encoding.
- `assets/readme/warehouse-long-aspect.jpg`
  - Original:
    `warehouse_volume_audit_v1/preview_bundle_run_d/renders/held_out_count_036_long_aspect/cam_005.png`
  - Modification: PNG-to-JPEG conversion with progressive encoding.
- `assets/readme/eight-view-capture.jpg`
  - Original: `demo/acceptance/screenshots/iab-10-full-page.jpg`
  - Modification: eight clear image interiors were cropped from the accepted
    capture gallery, camera labels and surrounding UI were removed, and the
    views were recomposed on a graphite grid.
- `assets/readme/annotated-long-aspect.jpg`
  - Original:
    `warehouse_volume_audit_v1/preview_bundle_run_d/previews/held_out_count_036_long_aspect/annotated_preview.jpg`
  - Modification: camera IDs, split/status text, annotation sentence, and
    footer were cropped out; the two clear render panes were recomposed on a
    graphite grid. Green and yellow lines are machine-generated
    geometry/instance annotations.
- `assets/readme/audit-ui-overview.jpg`
  - Original: `assets/demo/overview.jpg`
  - Modification: cropped to the large accepted-UI heading and navigation
    region; metric cards and fine UI copy moved out of the image.
- `assets/readme/audit-geometry.jpg`
  - Original: `assets/demo/geometry.jpg`
  - Modification: cropped to the accepted prediction/GT geometry and
    recomposed with large project-native gate labels on the Audit Instrument
    grid. Exact metrics remain in README Markdown.
- `assets/readme/hero-audit-instrument.png`
  - Original render:
    `warehouse_volume_audit_v1/preview_bundle_run_d/renders/held_out_count_036_brick_grid/cam_005.png`
  - Modification: composited in `assets/readme/source/hero-audit-instrument.html`
    with a graphite grid, short typography, reticle, ruler, and gate labels;
    rendered from Chromium at 1200×480.

The source artifacts are maintained in the parent simulator project at
`warehouse-sim-benchmark/artifacts/`. The README copies only rendered or
UI-cropped pixels. It does not redistribute Unreal project files, raw
`.uasset` files, or source textures.

The reproducible HTML/CSS source and image recompositor are retained under
`assets/readme/source/`. Exact metrics, limitations, captions, provenance, and
licensing text remain in Markdown rather than being embedded into gallery
images.

## README experiment figure provenance

The five files under `assets/readme/figures/` are original code-rendered
figures. No image-generation model produced their data or appearance:

- `assets/readme/figures/accepted-scene-gates.png`;
- `assets/readme/figures/v9-volume-error.png`;
- `assets/readme/figures/v9-volume-shape.png`;
- `assets/readme/figures/v9-gate-funnel.png`; and
- `assets/readme/figures/v9-metrics-matrix.png`.

They are generated by `tools/render_experiment_figures.py`, which parses:

- `docs/BENCHMARK_V9.md` for cross-scene results;
- `README.md` for the accepted single-scene readouts; and
- `docs/DEMO_ACCEPTANCE.md` for formal and preview thresholds.

The derived values are recorded in
`assets/readme/figures/v9_metrics.json`. Source paths and hashes, output sizes
and hashes, and the metric fields used by each figure are recorded in
`assets/readme/figures/manifest.json`.

The render-derived images show controlled synthetic scene/layout previews or
machine-generated output for one accepted synthetic cuboid. They are not a
population-level learned benchmark or evidence of real-world generalization.
The contact sheets mentioned in the parent benchmark report are likewise
layout-preview coverage, not per-scene learned accuracy results.

## Audit evidence

The active-scene package/license audit is maintained in the simulator project:

- `warehouse-sim-benchmark/docs/ASSET_LICENSES.md`
- `warehouse-sim-benchmark/THIRD_PARTY_NOTICES.md`

The audit decides that public render/social-preview use is allowed with
attribution for the four active CC BY works above. It explicitly excludes
unverified Standard-license Megascans and Cardboard Package Box assets from the
selected public render.

## Trademarks and disclaimer

Rendered with Unreal® Engine. Unreal® is a trademark or registered trademark of
Epic Games, Inc. in the United States of America and elsewhere.

Unreal® Engine, Copyright 1998–2026, Epic Games, Inc. All rights reserved.

No creator, licensor, Epic Games, or other contributor endorses this benchmark
or its results.
