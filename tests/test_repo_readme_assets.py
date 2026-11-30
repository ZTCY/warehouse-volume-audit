from __future__ import annotations

import re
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
        "assets/demo/overview.jpg",
        "assets/demo/geometry.jpg",
        "assets/demo/metrics.jpg",
    }
    assert all(asset in text for asset in expected)

    parser = _LocalReferenceParser()
    parser.feed(text)
    references = parser.references + re.findall(r"\[[^\]]+\]\(([^)]+)\)", text)
    for reference in references:
        path = _local_path(reference)
        if path is not None:
            assert path.exists(), f"broken README reference: {reference}"

    for name in ("overview.jpg", "geometry.jpg", "metrics.jpg"):
        image = REPO_ROOT / "assets" / "demo" / name
        assert image.stat().st_size > 10_000
        assert image.read_bytes()[:2] == b"\xff\xd8"


def test_readme_states_scope_and_links_current_benchmark_evidence() -> None:
    text = README.read_text(encoding="utf-8")
    assert "Controlled synthetic single-cuboid demo" in text
    assert "2.838%" in text
    assert "does not establish cross-scene or real-world accuracy" in text
    assert "docs/BENCHMARK_V9.md" in text
    assert "4/4 metric-valid" in text
    assert "3/4 volume passes" in text
    assert "1/4 shape passes" in text
    assert "docs/ASSET_ATTRIBUTIONS.md" in text
