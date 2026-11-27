"""Stage 4: Vectorized NumPy .ply -> .splat converter (32 bytes/Gaussian)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814

SPLAT_DTYPE = np.dtype(
    [
        ("pos", "<f4", (3,)),
        ("scale", "<f4", (3,)),
        ("color", "u1", (4,)),
        ("rot", "u1", (4,)),
    ]
)


def convert_ply_to_splat(ply_path: Path, splat_path: Path) -> Tuple[int, int]:
    """Convert a standard 3DGS PLY file into a compact 32B/splat file.

    Returns (num_gaussians, splat_bytes).
    """
    plydata = PlyData.read(str(ply_path))
    vert = plydata["vertex"]
    n = len(vert)
    if n == 0:
        splat_path.write_bytes(b"")
        return 0, 0

    x = np.asarray(vert["x"], dtype=np.float32)
    y = np.asarray(vert["y"], dtype=np.float32)
    z = np.asarray(vert["z"], dtype=np.float32)

    scale_0 = np.asarray(vert["scale_0"], dtype=np.float32)
    scale_1 = np.asarray(vert["scale_1"], dtype=np.float32)
    scale_2 = np.asarray(vert["scale_2"], dtype=np.float32)
    scales = np.exp(np.stack([scale_0, scale_1, scale_2], axis=1))

    f_dc_0 = np.asarray(vert["f_dc_0"], dtype=np.float32)
    f_dc_1 = np.asarray(vert["f_dc_1"], dtype=np.float32)
    f_dc_2 = np.asarray(vert["f_dc_2"], dtype=np.float32)
    opacity_raw = np.asarray(vert["opacity"], dtype=np.float32)

    # Sigmoid for opacity, SH DC -> sRGB for color
    opacity = 1.0 / (1.0 + np.exp(-np.clip(opacity_raw, -30.0, 30.0)))
    rgb = np.clip(0.5 + SH_C0 * np.stack([f_dc_0, f_dc_1, f_dc_2], axis=1), 0.0, 1.0)
    rgba = np.empty((n, 4), dtype=np.uint8)
    rgba[:, :3] = np.round(rgb * 255.0).astype(np.uint8)
    rgba[:, 3] = np.round(np.clip(opacity, 0.0, 1.0) * 255.0).astype(np.uint8)

    rot = np.stack(
        [
            np.asarray(vert["rot_0"], dtype=np.float32),
            np.asarray(vert["rot_1"], dtype=np.float32),
            np.asarray(vert["rot_2"], dtype=np.float32),
            np.asarray(vert["rot_3"], dtype=np.float32),
        ],
        axis=1,
    )
    rot_norm = np.linalg.norm(rot, axis=1, keepdims=True)
    rot_norm = np.where(rot_norm > 1e-8, rot_norm, 1.0)
    rot = rot / rot_norm
    rot_u8 = np.clip(np.round(rot * 128.0 + 128.0), 0, 255).astype(np.uint8)

    # Sort descending by importance: volume * opacity
    importance = scales[:, 0] * scales[:, 1] * scales[:, 2] * opacity
    order = np.argsort(-importance)

    out = np.empty(n, dtype=SPLAT_DTYPE)
    out["pos"] = np.stack([x, y, z], axis=1)[order]
    out["scale"] = scales[order]
    out["color"] = rgba[order]
    out["rot"] = rot_u8[order]

    splat_path.parent.mkdir(parents=True, exist_ok=True)
    out.tofile(str(splat_path))
    return n, splat_path.stat().st_size


def generate_synthetic_ply(ply_path: Path, num_points: int = 4000) -> int:
    """Generate a valid, colorful 3D torus-knot Gaussian Splat PLY for --mock-gpu mode & tests."""
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 2.0 * math.pi, num_points, endpoint=False, dtype=np.float32)

    # 3D torus knot (p=2, q=3) with slight Gaussian jitter
    r = 1.2 + 0.45 * np.cos(3.0 * t)
    x = r * np.cos(2.0 * t) + rng.normal(0, 0.06, num_points).astype(np.float32)
    y = 0.45 * np.sin(3.0 * t) + rng.normal(0, 0.06, num_points).astype(np.float32)
    z = r * np.sin(2.0 * t) + rng.normal(0, 0.06, num_points).astype(np.float32)

    # Rainbow colors encoded in SH DC space
    red = 0.5 + 0.45 * np.sin(t)
    green = 0.5 + 0.45 * np.sin(t + 2.094)
    blue = 0.5 + 0.45 * np.sin(t + 4.188)

    f_dc_0 = ((red - 0.5) / SH_C0).astype(np.float32)
    f_dc_1 = ((green - 0.5) / SH_C0).astype(np.float32)
    f_dc_2 = ((blue - 0.5) / SH_C0).astype(np.float32)

    vertex_dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("f_dc_0", "f4"),
        ("f_dc_1", "f4"),
        ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"),
        ("scale_1", "f4"),
        ("scale_2", "f4"),
        ("rot_0", "f4"),
        ("rot_1", "f4"),
        ("rot_2", "f4"),
        ("rot_3", "f4"),
    ]
    data = np.zeros(num_points, dtype=vertex_dtype)
    data["x"] = x
    data["y"] = y
    data["z"] = z
    data["f_dc_0"] = f_dc_0
    data["f_dc_1"] = f_dc_1
    data["f_dc_2"] = f_dc_2
    data["opacity"] = np.full(num_points, 2.2, dtype=np.float32)  # sigmoid(2.2) ~ 0.90
    data["scale_0"] = np.full(num_points, math.log(0.055), dtype=np.float32)
    data["scale_1"] = np.full(num_points, math.log(0.055), dtype=np.float32)
    data["scale_2"] = np.full(num_points, math.log(0.055), dtype=np.float32)
    data["rot_0"] = np.ones(num_points, dtype=np.float32)

    ply_path.parent.mkdir(parents=True, exist_ok=True)
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(ply_path))
    return num_points
