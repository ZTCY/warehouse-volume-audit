from __future__ import annotations

import re
import struct
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"


class _LocalReferenceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.references: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        for name, value in attrs:
            if name in {"href", "src"} and value:
                self.references.append(value)

    handle_startendtag = handle_starttag


def _local_path(reference: str) -> Path | None:
    split = urlsplit(reference)
    if split.scheme or split.netloc or not split.path or reference.startswith("#"):
        return None
    return (README.parent / unquote(split.path)).resolve()


def test_readme_uses_current_demo_assets_and_keeps_links_valid() -> None:
    text = README.read_text(encoding="utf-8")
    for stale in (
        "assets/demo_tsdf_volume.png",
        "assets/demo_dino_mask.png",
        "assets/demo_3d_pointcloud.png",
    ):
        assert stale not in text

    expected = {
        "assets/readme/hero-audit-instrument.png",
        "assets/readme/warehouse-brick-grid-grid.jpg",
        "assets/readme/warehouse-tall-stack.jpg",
        "assets/readme/warehouse-long-aspect.jpg",
        "assets/readme/eight-view-capture.jpg",
        "assets/readme/annotated-long-aspect.jpg",
        "assets/readme/audit-ui-overview.jpg",
        "assets/readme/audit-geometry.jpg",
        "assets/readme/figures/v9-volume-error.png",
        "assets/readme/figures/v9-volume-shape.png",
        "assets/readme/figures/v9-gate-funnel.png",
        "assets/readme/figures/accepted-scene-gates.png",
        "assets/readme/figures/v9-metrics-matrix.png",
    }
    assert all(asset in text for asset in expected)
    assert "assets/readme/hero.svg" not in text

    parser = _LocalReferenceParser()
    parser.feed(text)
    references = parser.references + re.findall(r"\[[^\]]+\]\(([^)]+)\)", text)
    for reference in references:
        path = _local_path(reference)
        if path is not None:
            assert path.exists(), f"broken README reference: {reference}"

    for name in (
        "warehouse-brick-grid-grid.jpg",
        "warehouse-tall-stack.jpg",
        "warehouse-long-aspect.jpg",
        "eight-view-capture.jpg",
        "annotated-long-aspect.jpg",
        "audit-ui-overview.jpg",
        "audit-geometry.jpg",
    ):
        image = REPO_ROOT / "assets" / "readme" / name
        assert image.stat().st_size > 10_000
        assert image.read_bytes()[:2] == b"\xff\xd8"


def test_readme_hero_is_renderable_and_bounded() -> None:
    hero = README.parent / "assets" / "readme" / "hero-audit-instrument.png"
    data = hero.read_bytes()

    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", data[16:24]) == (1200, 480)
    assert hero.stat().st_size < 600_000

    source = (
        README.parent
        / "assets"
        / "readme"
        / "source"
        / "hero-audit-instrument.html"
    )
    html = source.read_text(encoding="utf-8")
    assert "../warehouse-brick-grid.jpg" in html
    assert "CAMERA PASS" in html
    assert "ARUCO PASS" in html
    assert "m³ VALID" in html
    assert "Single accepted scene" not in html
    assert "cam_005" not in html


def test_readme_render_assets_are_documented_in_attribution() -> None:
    attribution = (REPO_ROOT / "docs" / "ASSET_ATTRIBUTIONS.md").read_text(
        encoding="utf-8"
    )
    for name in (
        "warehouse-brick-grid.jpg",
        "warehouse-brick-grid-grid.jpg",
        "warehouse-tall-stack.jpg",
        "warehouse-long-aspect.jpg",
        "eight-view-capture.jpg",
        "annotated-long-aspect.jpg",
        "audit-ui-overview.jpg",
        "audit-geometry.jpg",
        "hero-audit-instrument.png",
        "figures/accepted-scene-gates.png",
        "figures/v9-volume-error.png",
        "figures/v9-volume-shape.png",
        "figures/v9-gate-funnel.png",
        "figures/v9-metrics-matrix.png",
    ):
        assert f"assets/readme/{name}" in attribution


def test_readme_states_scope_and_links_current_benchmark_evidence() -> None:
    text = README.read_text(encoding="utf-8")
    assert "Controlled synthetic single-cuboid demo" in text
    assert "2.838%" in text
    assert "does not establish cross-scene or real-world accuracy" in text
    assert "docs/BENCHMARK_V9.md" in text
    assert "4/4 metric-valid" in text
    assert "3/4 volume passes" in text
    assert "1/4 shape passes" in text
    assert "not a general warehouse perception system" in text
    assert "The formal gate has not passed" in text
    assert "docs/ASSET_ATTRIBUTIONS.md" in text
