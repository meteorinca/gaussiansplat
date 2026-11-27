"""Application paths, presets, and runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

# Root directory of the repository
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
JOBS_DIR = DATA_DIR / "jobs"
VENDOR_DIR = ROOT_DIR / "vendor"
GSPLAT_TRAINER_DIR = VENDOR_DIR / "gsplat_trainer"
GSPLAT_TRAINER_SCRIPT = GSPLAT_TRAINER_DIR / "simple_trainer.py"
WEB_DIR = ROOT_DIR / "web"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


@dataclass(frozen=True)
class PresetConfig:
    iterations: int
    max_frames: int
    max_resolution: int
    data_factor: int


PRESETS: Dict[str, PresetConfig] = {
    "fast": PresetConfig(
        iterations=7000,
        max_frames=80,
        max_resolution=1200,
        data_factor=2,
    ),
    "balanced": PresetConfig(
        iterations=15000,
        max_frames=120,
        max_resolution=1600,
        data_factor=1,
    ),
    "high": PresetConfig(
        iterations=30000,
        max_frames=180,
        max_resolution=2048,
        data_factor=1,
    ),
}

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def ensure_runtime_dirs(jobs_dir: Path | None = None) -> Path:
    """Ensure the runtime jobs directory exists and return it."""
    target = jobs_dir or JOBS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target
