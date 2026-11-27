"""Unit tests for Stage 4 vectorized NumPy .ply -> .splat export and trainer log parser."""

from pathlib import Path

import numpy as np

from app.pipeline.stage_export import SPLAT_DTYPE, convert_ply_to_splat, generate_synthetic_ply
from app.pipeline.stage_train import parse_trainer_line


def test_ply_to_splat_conversion(tmp_path: Path) -> None:
    ply_path = tmp_path / "scene.ply"
    splat_path = tmp_path / "scene.splat"

    count = generate_synthetic_ply(ply_path, num_points=256)
    assert count == 256
    assert ply_path.is_file()

    num_gs, splat_bytes = convert_ply_to_splat(ply_path, splat_path)
    assert num_gs == 256
    assert splat_bytes == 256 * 32

    arr = np.fromfile(str(splat_path), dtype=SPLAT_DTYPE)
    assert len(arr) == 256
    assert np.all(np.isfinite(arr["pos"]))
    assert np.all(arr["scale"] > 0)
    assert np.all(arr["color"][:, 3] > 200)  # sigmoid(2.2) ~ 0.90 -> ~230


def test_parse_trainer_line() -> None:
    line = "loss=0.0194 | sh degree=3 | :  48%|#### | 7200/15000 [01:12<01:18, 99.1it/s] GS=184520 mem=4.2GB"
    parsed = parse_trainer_line(line, expected_total_steps=15000)
    assert parsed is not None
    assert parsed.step == 7200
    assert parsed.total_steps == 15000
    assert parsed.loss == 0.0194
    assert parsed.num_gaussians == 184520
    assert parsed.vram_mb == int(4.2 * 1024)
