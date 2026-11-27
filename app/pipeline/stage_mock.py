"""Simulated 4-stage pipeline for --mock-gpu UI/API/viewer testing."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Callable

from app.core.models import Job
from app.core.queue import JobCancelledError
from app.pipeline.stage_export import convert_ply_to_splat, generate_synthetic_ply


async def _sleep_cancellable(seconds: float, cancel_event: asyncio.Event) -> None:
    try:
        await asyncio.wait_for(cancel_event.wait(), timeout=seconds)
        raise JobCancelledError("Cancelled during mock pipeline")
    except asyncio.TimeoutError:
        return


async def run_mock_pipeline(
    *,
    job: Job,
    job_dir: Path,
    cancel_event: asyncio.Event,
    update_job: Callable[[Callable[[Job], None]], None],
    emit_log: Callable[[str], None],
) -> None:
    """Simulate all 4 stages with live SSE updates and generate a real viewable .splat."""
    total_steps = job.params.iterations
    target_frames = min(job.params.max_frames, 80)

    # Stage 1: Extract Frames
    def _s1_start(j: Job) -> None:
        j.status = "running"
        j.stage = "extract_frames"
        j.progress = 0.02

    update_job(_s1_start)
    emit_log(f"[mock] Stage 1/4: Extracting sharp frames (target={target_frames})...")
    for i in range(1, 5):
        await _sleep_cancellable(0.25, cancel_event)
        frames = int(target_frames * i / 4)

        def _s1_prog(j: Job, f=frames, frac=i / 4.0) -> None:
            j.progress = 0.02 + 0.08 * frac
            j.metrics.frames_extracted = f

        update_job(_s1_prog)
    emit_log(f"[mock] Extracted {target_frames} sharp frames.")

    # Stage 2: SfM
    def _s2_start(j: Job) -> None:
        j.stage = "sfm_colmap"
        j.progress = 0.12

    update_job(_s2_start)
    emit_log("[mock] Stage 2/4: Running simulated pycolmap sparse reconstruction...")
    for i, msg in enumerate(
        [
            "[mock] Extracting SIFT features...",
            "[mock] Matching image pairs...",
            "[mock] Incremental bundle adjustment...",
        ],
        start=1,
    ):
        emit_log(msg)
        await _sleep_cancellable(0.35, cancel_event)

        def _s2_prog(j: Job, idx=i) -> None:
            j.progress = 0.12 + 0.13 * (idx / 3.0)

        update_job(_s2_prog)

    def _s2_done(j: Job) -> None:
        j.metrics.registered_images = target_frames
        j.metrics.total_images = target_frames
        j.metrics.sparse_points = 12480
        j.progress = 0.25

    update_job(_s2_done)
    emit_log(f"[mock] Registered {target_frames}/{target_frames} cameras (12,480 sparse 3D points).")

    # Stage 3: 3DGS Training
    def _s3_start(j: Job) -> None:
        j.stage = "train_3dgs"
        j.progress = 0.26
        j.metrics.total_steps = total_steps

    update_job(_s3_start)
    emit_log(f"[mock] Stage 3/4: Training 3D Gaussian Splats ({job.strategy}, {total_steps} steps)...")

    ticks = 12
    for tick in range(1, ticks + 1):
        await _sleep_cancellable(0.25, cancel_event)
        frac = tick / float(ticks)
        step = int(total_steps * frac)
        loss = round(0.18 * math.exp(-2.6 * frac) + 0.008, 4)
        gs_count = int(4000 + 180000 * (1.0 - math.exp(-2.2 * frac)))
        vram = int(2800 + 1600 * frac)

        def _s3_prog(j: Job, s=step, l=loss, g=gs_count, v=vram, f=frac) -> None:
            j.progress = 0.25 + 0.65 * f
            j.metrics.step = s
            j.metrics.total_steps = total_steps
            j.metrics.loss = l
            j.metrics.num_gaussians = g
            j.metrics.vram_mb = v

        update_job(_s3_prog)
        if tick % 3 == 0 or tick == ticks:
            emit_log(f"[mock] step={step}/{total_steps} loss={loss:.4f} GS={gs_count:,} vram={vram}MB")

    # Stage 4: Export .ply -> .splat
    def _s4_start(j: Job) -> None:
        j.stage = "export_splat"
        j.progress = 0.92

    update_job(_s4_start)
    emit_log("[mock] Stage 4/4: Exporting scene.ply and converting to scene.splat...")
    await _sleep_cancellable(0.25, cancel_event)

    output_dir = job_dir / "output"
    ply_path = output_dir / "scene.ply"
    splat_path = output_dir / "scene.splat"

    num_pts = await asyncio.to_thread(generate_synthetic_ply, ply_path, 4000)
    num_gs, splat_bytes = await asyncio.to_thread(convert_ply_to_splat, ply_path, splat_path)
    ply_bytes = ply_path.stat().st_size

    def _done(j: Job) -> None:
        j.status = "completed"
        j.stage = "done"
        j.progress = 1.0
        j.metrics.step = total_steps
        j.metrics.num_gaussians = num_gs
        j.outputs.ply_bytes = ply_bytes
        j.outputs.splat_bytes = splat_bytes

    update_job(_done)
    emit_log(
        f"[mock] Completed! Generated {num_pts:,} Gaussians "
        f"(scene.ply={ply_bytes:,} B, scene.splat={splat_bytes:,} B)."
    )
