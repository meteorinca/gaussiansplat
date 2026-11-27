"""Pydantic data models for jobs, metrics, and system diagnostics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field


JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
JobStage = Literal[
    "queued",
    "extract_frames",
    "sfm_colmap",
    "train_3dgs",
    "export_splat",
    "done",
]
InputType = Literal["video", "images"]
PresetName = Literal["fast", "balanced", "high"]
StrategyName = Literal["default", "mcmc"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class JobParams(BaseModel):
    iterations: int = Field(default=15000, ge=100, le=100000)
    max_frames: int = Field(default=120, ge=5, le=1000)
    max_resolution: int = Field(default=1600, ge=256, le=4096)
    data_factor: int = Field(default=1, ge=1, le=8)


class JobMetrics(BaseModel):
    step: int = 0
    total_steps: int = 0
    loss: Optional[float] = None
    num_gaussians: int = 0
    vram_mb: int = 0
    frames_extracted: int = 0
    registered_images: int = 0
    total_images: int = 0
    sparse_points: int = 0


class JobOutputs(BaseModel):
    ply_bytes: int = 0
    splat_bytes: int = 0


class Job(BaseModel):
    id: str
    name: str
    input_type: InputType
    preset: PresetName = "balanced"
    strategy: StrategyName = "default"
    params: JobParams
    status: JobStatus = "queued"
    stage: JobStage = "queued"
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    metrics: JobMetrics = Field(default_factory=JobMetrics)
    outputs: JobOutputs = Field(default_factory=JobOutputs)
    error: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class PackageHealth(BaseModel):
    torch: bool = False
    torch_version: str = ""
    cuda_available: bool = False
    cuda_version: str = ""
    gsplat: bool = False
    pycolmap: bool = False
    opencv: bool = False
    plyfile: bool = False
    trainer_present: bool = False
    viewer_present: bool = False


class SystemInfo(BaseModel):
    ready: bool
    mock_gpu: bool = False
    gpu_name: str = ""
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    python_version: str = ""
    packages: PackageHealth
    warnings: list[str] = Field(default_factory=list)
