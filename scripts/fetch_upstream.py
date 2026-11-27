#!/usr/bin/env python3
"""Fetch & prune upstream components for GaussianSplat Local.

1. Shallow-clones nerfstudio-project/gsplat at a pinned tag and copies ONLY:
   - examples/simple_trainer.py
   - examples/utils.py
   - examples/datasets/colmap.py
   - examples/datasets/normalize.py
   into vendor/gsplat_trainer/, then deletes the temporary clone.
2. Installs a lightweight pycolmap.Reconstruction -> SceneManager adapter
   (vendor/gsplat_trainer/datasets/colmap_reader.py) so official `pycolmap`
   wheels work seamlessly with gsplat's colmap.py on Windows.
3. Downloads the offline gsplat.js ESM bundle to web/vendor/gsplat.min.js.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
VENDOR_TRAINER_DIR = ROOT_DIR / "vendor" / "gsplat_trainer"
WEB_VENDOR_DIR = ROOT_DIR / "web" / "vendor"

DEFAULT_GSPLAT_REPO = "https://github.com/nerfstudio-project/gsplat.git"
DEFAULT_GSPLAT_TAG = "v1.4.0"

GSPLAT_JS_URLS = [
    "https://cdn.jsdelivr.net/npm/gsplat@1.2.9/dist/index.es.js",
    "https://unpkg.com/gsplat@1.2.9/dist/index.es.js",
    "https://cdn.jsdelivr.net/npm/gsplat@latest/dist/index.es.js",
    "https://unpkg.com/gsplat@latest/dist/index.es.js",
]

FILES_TO_KEEP = [
    ("examples/simple_trainer.py", "simple_trainer.py"),
    ("examples/utils.py", "utils.py"),
    ("examples/datasets/colmap.py", "datasets/colmap.py"),
    ("examples/datasets/normalize.py", "datasets/normalize.py"),
]

COLMAP_READER_SHIM = '''"""Compatibility adapter exposing a SceneManager interface backed by official pycolmap.Reconstruction.

Avoids package-name collision between the official COLMAP Python bindings (`pycolmap`)
and the legacy third-party `pycolmap` binary reader expected by gsplat's colmap.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pycolmap


@dataclass
class _CameraAdapter:
    camera_type: int
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0


class _ImageAdapter:
    def __init__(self, img: "pycolmap.Image") -> None:
        self.name = img.name
        self.camera_id = img.camera_id
        cam_from_world = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        self._R = np.asarray(cam_from_world.rotation.matrix(), dtype=np.float64)
        self.tvec = np.asarray(cam_from_world.translation, dtype=np.float64).reshape(3)
        self.point3D_ids = np.array(
            [p.point3D_id for p in img.points2D if p.has_point3D()],
            dtype=np.int64,
        )

    def R(self) -> np.ndarray:
        return self._R


_MODEL_NAME_TO_TYPE = {
    "SIMPLE_PINHOLE": 0,
    "PINHOLE": 1,
    "SIMPLE_RADIAL": 2,
    "RADIAL": 3,
    "OPENCV": 4,
    "OPENCV_FISHEYE": 5,
}


def _adapt_camera(cam: "pycolmap.Camera") -> _CameraAdapter:
    model_name = str(cam.model.name if hasattr(cam.model, "name") else cam.model).upper()
    cam_type = _MODEL_NAME_TO_TYPE.get(model_name, 1)
    params = list(cam.params)

    fx = fy = cx = cy = 0.0
    k1 = k2 = p1 = p2 = k3 = k4 = 0.0

    if model_name == "SIMPLE_PINHOLE":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model_name == "PINHOLE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    elif model_name == "SIMPLE_RADIAL":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
        k1 = params[3]
    elif model_name == "RADIAL":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
        k1, k2 = params[3], params[4]
    elif model_name == "OPENCV":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        k1, k2, p1, p2 = params[4], params[5], params[6], params[7]
    elif model_name == "OPENCV_FISHEYE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        k1, k2, k3, k4 = params[4], params[5], params[6], params[7]
    else:
        fx = fy = params[0] if params else float(max(cam.width, cam.height))
        cx = cam.width / 2.0
        cy = cam.height / 2.0

    return _CameraAdapter(
        camera_type=cam_type,
        width=int(cam.width),
        height=int(cam.height),
        fx=float(fx),
        fy=float(fy),
        cx=float(cx),
        cy=float(cy),
        k1=float(k1),
        k2=float(k2),
        p1=float(p1),
        p2=float(p2),
        k3=float(k3),
        k4=float(k4),
    )


class SceneManager:
    """Drop-in subset of legacy pycolmap.SceneManager used by gsplat/examples/datasets/colmap.py."""

    def __init__(self, colmap_results_folder: str) -> None:
        self.folder = colmap_results_folder
        self._rec: pycolmap.Reconstruction | None = None
        self.cameras: Dict[int, _CameraAdapter] = {}
        self.images: Dict[int, _ImageAdapter] = {}
        self.points3D: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.point3D_colors: np.ndarray = np.zeros((0, 3), dtype=np.uint8)
        self.point3D_errors: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.point3D_id_to_point3D_idx: Dict[int, int] = {}

    def _ensure_loaded(self) -> pycolmap.Reconstruction:
        if self._rec is None:
            self._rec = pycolmap.Reconstruction(self.folder)
        return self._rec

    def load_cameras(self) -> None:
        rec = self._ensure_loaded()
        self.cameras = {cid: _adapt_camera(cam) for cid, cam in rec.cameras.items()}

    def load_images(self) -> None:
        rec = self._ensure_loaded()
        self.images = {iid: _ImageAdapter(img) for iid, img in rec.images.items()}

    def load_points3D(self) -> None:
        rec = self._ensure_loaded()
        n = len(rec.points3D)
        pts = np.zeros((n, 3), dtype=np.float64)
        cols = np.zeros((n, 3), dtype=np.uint8)
        errs = np.zeros((n,), dtype=np.float64)
        id_to_idx: Dict[int, int] = {}
        for idx, (pid, p3d) in enumerate(rec.points3D.items()):
            pts[idx] = p3d.xyz
            cols[idx] = p3d.color
            errs[idx] = p3d.error
            id_to_idx[int(pid)] = idx
        self.points3D = pts
        self.point3D_colors = cols
        self.point3D_errors = errs
        self.point3D_id_to_point3D_idx = id_to_idx
'''


def fetch_gsplat_trainer(repo: str, tag: str) -> None:
    print(f"[fetch] Cloning {repo} @ {tag} (shallow)...")
    with tempfile.TemporaryDirectory(prefix="gsplat_upstream_") as tmp:
        clone_dir = Path(tmp) / "gsplat"
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", tag, repo, str(clone_dir)],
            check=True,
        )

        if VENDOR_TRAINER_DIR.exists():
            shutil.rmtree(VENDOR_TRAINER_DIR)
        (VENDOR_TRAINER_DIR / "datasets").mkdir(parents=True, exist_ok=True)

        for src_rel, dst_rel in FILES_TO_KEEP:
            src = clone_dir / src_rel
            dst = VENDOR_TRAINER_DIR / dst_rel
            if not src.is_file():
                raise FileNotFoundError(f"Expected upstream file missing: {src_rel}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"[fetch] Kept {src_rel} -> vendor/gsplat_trainer/{dst_rel}")

    # Create package init and pycolmap compatibility shim
    (VENDOR_TRAINER_DIR / "datasets" / "__init__.py").write_text("", encoding="utf-8")
    shim_path = VENDOR_TRAINER_DIR / "datasets" / "colmap_reader.py"
    shim_path.write_text(COLMAP_READER_SHIM, encoding="utf-8")
    print("[fetch] Wrote pycolmap.Reconstruction adapter: vendor/gsplat_trainer/datasets/colmap_reader.py")

    # Patch colmap.py to import SceneManager from our adapter
    colmap_py = VENDOR_TRAINER_DIR / "datasets" / "colmap.py"
    text = colmap_py.read_text(encoding="utf-8")
    if "from pycolmap import SceneManager" in text:
        text = text.replace(
            "from pycolmap import SceneManager",
            "from .colmap_reader import SceneManager",
        )
        colmap_py.write_text(text, encoding="utf-8")
        print("[fetch] Patched vendor/gsplat_trainer/datasets/colmap.py to use colmap_reader.SceneManager")


def fetch_gsplat_js_viewer() -> None:
    WEB_VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    target = WEB_VENDOR_DIR / "gsplat.min.js"
    last_err: Exception | None = None
    for url in GSPLAT_JS_URLS:
        try:
            print(f"[fetch] Downloading gsplat.js viewer bundle from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "GaussianSplatLocal/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < 1024:
                raise RuntimeError(f"Downloaded bundle looks too small ({len(data)} bytes)")
            target.write_bytes(data)
            print(f"[fetch] Saved offline viewer bundle to web/vendor/gsplat.min.js ({len(data):,} bytes)")
            return
        except Exception as exc:
            last_err = exc
            print(f"[fetch] Failed {url}: {exc}")
    raise RuntimeError(f"Could not download gsplat.js viewer bundle: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & prune upstream gsplat trainer and viewer.")
    parser.add_argument("--repo", default=DEFAULT_GSPLAT_REPO, help="Upstream gsplat git URL")
    parser.add_argument("--tag", default=DEFAULT_GSPLAT_TAG, help="Pinned gsplat git tag")
    parser.add_argument("--skip-trainer", action="store_true", help="Skip cloning gsplat trainer")
    parser.add_argument("--skip-viewer", action="store_true", help="Skip downloading gsplat.js bundle")
    args = parser.parse_args()

    if not args.skip_trainer:
        fetch_gsplat_trainer(args.repo, args.tag)
    if not args.skip_viewer:
        fetch_gsplat_js_viewer()
    print("[fetch] Upstream setup complete.")


if __name__ == "__main__":
    main()
