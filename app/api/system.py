"""System environment & GPU readiness probe."""

from __future__ import annotations

import importlib.util
import platform
import subprocess
from fastapi import APIRouter, Request

from app.core.config import GSPLAT_TRAINER_SCRIPT, WEB_DIR
from app.core.models import PackageHealth, SystemInfo

router = APIRouter(prefix="/api", tags=["system"])


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _query_nvidia_smi() -> tuple[str, int, int]:
    """Fallback GPU query via nvidia-smi when torch CUDA is unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if not out:
            return "", 0, 0
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            return parts[0], int(float(parts[1])), int(float(parts[2]))
    except Exception:
        pass
    return "", 0, 0


def probe_system(mock_gpu: bool = False) -> SystemInfo:
    """Inspect local CUDA GPU, installed Python packages, and vendored assets."""
    warnings: list[str] = []
    pkg = PackageHealth(
        gsplat=_has_module("gsplat"),
        pycolmap=_has_module("pycolmap"),
        opencv=_has_module("cv2"),
        plyfile=_has_module("plyfile"),
        trainer_present=GSPLAT_TRAINER_SCRIPT.is_file(),
        viewer_present=(WEB_DIR / "vendor" / "gsplat.min.js").is_file(),
    )

    gpu_name = ""
    vram_total_mb = 0
    vram_free_mb = 0

    if _has_module("torch"):
        try:
            import torch

            pkg.torch = True
            pkg.torch_version = getattr(torch, "__version__", "")
            pkg.cuda_version = getattr(torch.version, "cuda", None) or ""
            pkg.cuda_available = bool(torch.cuda.is_available())
            if pkg.cuda_available:
                props = torch.cuda.get_device_properties(0)
                gpu_name = props.name
                vram_total_mb = int(props.total_memory // (1024 * 1024))
                try:
                    free_b, total_b = torch.cuda.mem_get_info(0)
                    vram_free_mb = int(free_b // (1024 * 1024))
                    vram_total_mb = int(total_b // (1024 * 1024))
                except Exception:
                    vram_free_mb = vram_total_mb
        except Exception as exc:
            warnings.append(f"PyTorch import error: {exc}")

    if not gpu_name:
        smi_name, smi_total, smi_free = _query_nvidia_smi()
        if smi_name:
            gpu_name = smi_name
            vram_total_mb = smi_total
            vram_free_mb = smi_free

    if mock_gpu:
        if not gpu_name:
            gpu_name = "Mock NVIDIA RTX GPU"
            vram_total_mb = 12288
            vram_free_mb = 11264
        warnings.append("Running in --mock-gpu mode (pipeline stages are simulated).")
        return SystemInfo(
            ready=True,
            mock_gpu=True,
            gpu_name=gpu_name,
            vram_total_mb=vram_total_mb,
            vram_free_mb=vram_free_mb,
            python_version=platform.python_version(),
            packages=pkg,
            warnings=warnings,
        )

    if not pkg.torch:
        warnings.append("PyTorch is not installed. Install PyTorch with CUDA 12.4 per README.md.")
    elif not pkg.cuda_available:
        warnings.append("CUDA is not available in PyTorch. Install the cu124 wheel of PyTorch.")

    if not pkg.gsplat:
        warnings.append("gsplat is not installed. Install the prebuilt Windows wheel per README.md.")
    if not pkg.pycolmap:
        warnings.append("pycolmap is not installed. Run: pip install -r requirements.txt")
    if not pkg.opencv:
        warnings.append("opencv-python-headless is not installed.")
    if not pkg.plyfile:
        warnings.append("plyfile is not installed.")
    if not pkg.trainer_present:
        warnings.append("Upstream trainer missing. Run: python scripts/fetch_upstream.py")
    if not pkg.viewer_present:
        warnings.append("Offline gsplat.js viewer bundle missing. Run: python scripts/fetch_upstream.py")

    ready = (
        pkg.torch
        and pkg.cuda_available
        and pkg.gsplat
        and pkg.pycolmap
        and pkg.opencv
        and pkg.plyfile
        and pkg.trainer_present
    )

    return SystemInfo(
        ready=ready,
        mock_gpu=False,
        gpu_name=gpu_name or "No NVIDIA GPU detected",
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        python_version=platform.python_version(),
        packages=pkg,
        warnings=warnings,
    )


@router.get("/system", response_model=SystemInfo)
async def get_system_info(request: Request) -> SystemInfo:
    mock_gpu = bool(getattr(request.app.state, "mock_gpu", False))
    return probe_system(mock_gpu=mock_gpu)
