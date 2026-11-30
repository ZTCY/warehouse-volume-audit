# README Visual System

The repository uses a restrained **Audit Instrument** presentation. Images
carry the visual identity; exact metrics, limitations, captions, provenance,
and attribution remain in Markdown so they stay searchable and readable in both
GitHub themes.

## Design tokens

| Role | Value |
|---|---|
| Graphite | `#0E151A` |
| Instrument white | `#E9EFF1` |
| Muted instrument grey | `#9FB5BC` |
| Rule / grid | `#415F68` / `#16262D` |
| Success | `#63B3A5` |
| Limited / warning | `#D58A5F` |

The composition uses a 40-pixel grid, square or 1-pixel framed evidence,
monospace labels, a capture reticle, and sparse ruler ticks. It does not use
neon, glow, glossy gradients, stacked rounded cards, or decorative icon walls.

## Image roles

| Asset | Role | Embedded text |
|---|---|---|
| `assets/readme/hero-audit-instrument.png` | Hero and accepted-result entry point | Title, short sentence, two large numbers, two status words, three gate labels |
| `assets/readme/warehouse-brick-grid-grid.jpg` | Brick-grid scene coverage | None |
| `assets/readme/warehouse-tall-stack.jpg` | Tall-stack scene coverage | None |
| `assets/readme/warehouse-long-aspect.jpg` | Long-aspect scene coverage | None |
| `assets/readme/eight-view-capture.jpg` | Eight-view capture contract | None |
| `assets/readme/annotated-long-aspect.jpg` | Instance and aggregate geometry | None |
| `assets/readme/audit-ui-overview.jpg` | Accepted UI overview | Large UI heading only |
| `assets/readme/audit-geometry.jpg` | Prediction/GT geometry and gate state | `GEOMETRY`, `CAMERA`, `ARUCO`, `m³`, or their short status values |
| `assets/readme/figures/accepted-scene-gates.png` | Accepted-scene volume, occupancy, and dimension gates | Large metric and threshold labels |
| `assets/readme/figures/v9-volume-error.png` | Four-scene volume error | Scene labels, values, pass state, and 15% preview limit |
| `assets/readme/figures/v9-volume-shape.png` | Volume/shape trade-off | Axis labels, four scene labels, threshold labels |
| `assets/readme/figures/v9-gate-funnel.png` | Attempted-to-shape-pass funnel | Four stage labels, counts, and formal-gate status |
| `assets/readme/figures/v9-metrics-matrix.png` | Large-label pass and shape-metric matrix | Four scene rows and six metric columns |

No gallery image includes camera IDs, scene IDs, split prefixes, long footer
text, fine-print attribution, or embedded metric tables.

## Rebuild

Render the PNG hero from the committed HTML/CSS source and actual UE render:

```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" `
  --headless --disable-gpu --hide-scrollbars `
  --window-size=1200,480 --force-device-scale-factor=1 `
  --screenshot="assets\readme\hero-audit-instrument.png" `
  "file:///C:/Users/USER/Documents/agent-data/workspace/projects/3D_Perception_Volume_Estimation/repo/mast3r-dino-volume/assets/readme/source/hero-audit-instrument.html"
```

Rebuild the cropped and recomposed evidence images:

```powershell
python assets\readme\source\render_readme_visuals.py
```

Rebuild the experiment figures directly from the Markdown results:

```powershell
python tools\render_experiment_figures.py
```

The figure generator parses:

- `docs/BENCHMARK_V9.md` for the four-scene result table;
- `README.md` for the accepted single-scene readouts; and
- `docs/DEMO_ACCEPTANCE.md` for the 10% volume, 0.75 occupancy-IoU, 10%
  dimension thresholds, and 15% preview milestone.

It writes the derived data snapshot to
`assets/readme/figures/v9_metrics.json` and dimensions, byte sizes, source
hashes, and output hashes to `assets/readme/figures/manifest.json`.

Table-to-figure mapping:

| Markdown source | Figure |
|---|---|
| Accepted evidence readout table | `accepted-scene-gates.png` |
| v9 scene `Volume error` and `Volume <= 15%` | `v9-volume-error.png` |
| v9 scene `Volume error`, `Occ. IoU`, and `Shape pass` | `v9-volume-shape.png` |
| v9 aggregate gate counts and status | `v9-gate-funnel.png` |
| v9 pass states, `Occ. IoU`, and `Dim. error` | `v9-metrics-matrix.png` |

The source HTML is
`assets/readme/source/hero-audit-instrument.html`. The render compositor is
`assets/readme/source/render_readme_visuals.py`.

## Visual acceptance

Every image is inspected at the GitHub content width of approximately 900 px.
Images whose essential text is unreadable at that width are rejected rather
than accepted as decorative evidence.

Current checklist:

- hero: **PASS** — title, short sentence, two large results, and three gate
  labels remain legible;
- three scene renders: **PASS** — no embedded text;
- eight-view gallery: **PASS** — camera labels and footer removed;
- annotated geometry: **PASS** — scene/camera labels, annotation sentence, and
  footer removed;
- UI overview: **PASS** — cropped to the large heading only; exact metrics
  moved to Markdown;
- geometry/gates: **PASS** — only large project-native labels; exact metrics
  remain below in Markdown.
- accepted-scene gates: **PASS** — three large gauges; the non-gate F-score is
  intentionally omitted;
- volume error: **PASS** — four scene labels, large values, and an explicit
  15% preview line;
- volume/shape trade-off: **PASS** — four points and two threshold lines remain
  legible without denser annotations;
- gate funnel: **PASS** — large 4/4, 4/4, 3/4, and 1/4 stage counts;
- metrics matrix: **PASS** — large scene, pass, occupancy, and dimension text.
