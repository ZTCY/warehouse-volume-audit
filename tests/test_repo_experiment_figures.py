from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from tools.render_experiment_figures import DATA_PATH, MANIFEST_PATH, build_data


REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_committed_data_snapshot_matches_current_markdown_sources() -> None:
    committed = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert committed == build_data()


def test_figure_manifest_hashes_and_dimensions_are_current() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    data_snapshot = manifest["data_snapshot"]
    assert data_snapshot["path"] == "assets/readme/figures/v9_metrics.json"
    assert data_snapshot["sha256"] == sha256(DATA_PATH)

    expected_ids = {
        "volume_error",
        "volume_shape_tradeoff",
        "gate_funnel",
        "accepted_scene_gates",
        "metrics_matrix",
    }
    assert {figure["id"] for figure in manifest["figures"]} == expected_ids

    for figure in manifest["figures"]:
        path = REPO_ROOT / figure["path"]
        assert path.is_file()
        assert figure["data_source"]["path"] == data_snapshot["path"]
        assert figure["data_source"]["metrics"]
        assert path.stat().st_size == figure["bytes"]
        assert sha256(path) == figure["sha256"]
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", data[16:24]) == (
            figure["width"],
            figure["height"],
        )
        assert figure["width"] == 1600
        assert figure["height"] == 900


def test_figure_manifest_records_authoritative_sources_and_claims() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["generator"] == "tools/render_experiment_figures.py"
    assert manifest["formal_gate_status"] == "not passed"
    assert manifest["gate_counts"] == {
        "attempted": 4,
        "metric_valid": 4,
        "volume_pass_preview": 3,
        "shape_pass": 1,
    }
    assert manifest["thresholds"] == {
        "preview_volume_max_pct": 15.0,
        "formal_volume_max_pct": 10.0,
        "shape_occupancy_min": 0.75,
        "shape_dimension_max_pct": 10.0,
    }
    for source in manifest["sources"].values():
        path = REPO_ROOT / source["path"]
        assert path.is_file()
        assert source["sha256"] == sha256(path)
