"""Pipeline orchestrator executing Stages 1..4 with SSE progress & log streaming."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Callable

from app.api.sse import SSEBroker
from app.core.models import Job
from app.core.queue import JobCancelledError
from app.core.store import JobStore
from app.pipeline.proc import run_subprocess_streaming
from app.pipeline.stage_export import convert_ply_to_splat
from app.pipeline.stage_frames import run_stage_frames
from app.pipeline.stage_mock import run_mock_pipeline
from app.pipeline.stage_train import TrainProgress, run_stage_train


class PipelineRunner:
    """Runs all 4 pipeline stages for a job, persisting state and broadcasting SSE."""

    def __init__(self, store: JobStore, broker: SSEBroker, mock_gpu: bool = False) -> None:
        self.store = store
        self.broker = broker
        self.mock_gpu = mock_gpu

    async def run_job(self, job_id: str, cancel_event: asyncio.Event) -> None:
        job = self.store.get(job_id)
        if job is None:
            return
        job_dir = self.store.job_dir(job_id)

        def emit_log(line: str) -> None:
            self.store.append_log(job_id, line)
            self.broker.publish(job_id, "log", {"line": line})

        def update_job(mutator: Callable[[Job], None], event_name: str = "progress") -> None:
            updated = self.store.update(job_id, mutator)
            if updated is not None:
                self.broker.publish(job_id, event_name, updated.model_dump())

        if self.mock_gpu:
            await run_mock_pipeline(
                job=job,
                job_dir=job_dir,
                cancel_event=cancel_event,
                update_job=lambda fn: update_job(fn, "progress"),
                emit_log=emit_log,
            )
            final_job = self.store.get(job_id)
            if final_job:
                self.broker.publish(job_id, "status", final_job.model_dump())
            return

        # Real 4-stage GPU pipeline
        # Stage 1: Extract sharp frames / resize images (0.00 -> 0.10)
        def _s1_start(j: Job) -> None:
            j.status = "running"
            j.stage = "extract_frames"
            j.progress = 0.01

        update_job(_s1_start, "status")
        emit_log(f"[pipeline] Starting job {job.id} ({job.name}) preset={job.preset} strategy={job.strategy}")

        def _s1_progress(frac: float, count: int) -> None:
            def _mut(j: Job) -> None:
                j.progress = round(0.01 + 0.09 * frac, 4)
                j.metrics.frames_extracted = count

            update_job(_mut, "progress")

        frames_count = await run_stage_frames(
            input_dir=job_dir / "input",
            images_dir=job_dir / "colmap" / "images",
            input_type=job.input_type,
            max_frames=job.params.max_frames,
            max_resolution=job.params.max_resolution,
            cancel_event=cancel_event,
            on_log=emit_log,
            on_progress=_s1_progress,
        )

        if cancel_event.is_set():
            raise JobCancelledError("Cancelled after frame extraction")

        # Stage 2: pycolmap sparse SfM in isolated child process (0.10 -> 0.25)
        def _s2_start(j: Job) -> None:
            j.stage = "sfm_colmap"
            j.progress = 0.10
            j.metrics.frames_extracted = frames_count

        update_job(_s2_start, "progress")

        def _sfm_line(line: str) -> None:
            if line.startswith("SFM_PROGRESS:"):
                try:
                    frac = float(line.split(":", 1)[1].strip())
                    update_job(lambda j: setattr(j, "progress", round(0.10 + 0.15 * frac, 4)))
                except ValueError:
                    pass
                return
            if line.startswith("SFM_SUMMARY:"):
                try:
                    summary = json.loads(line.split(":", 1)[1].strip())

                    def _apply_summary(j: Job) -> None:
                        j.metrics.registered_images = int(summary.get("registered_images", 0))
                        j.metrics.total_images = int(summary.get("total_images", 0))
                        j.metrics.sparse_points = int(summary.get("sparse_points", 0))

                    update_job(_apply_summary)
                except Exception:
                    pass
                return
            emit_log(line)

        sfm_rc = await run_subprocess_streaming(
            [sys.executable, "-m", "app.pipeline.stage_sfm", str(job_dir), job.input_type],
            cancel_event=cancel_event,
            on_line=_sfm_line,
        )
        if sfm_rc != 0:
            raise RuntimeError(f"Camera pose estimation (pycolmap) failed (exit code {sfm_rc}). See logs.")

        if cancel_event.is_set():
            raise JobCancelledError("Cancelled after SfM")

        # Stage 3: gsplat simple_trainer.py (0.25 -> 0.92)
        def _s3_start(j: Job) -> None:
            j.stage = "train_3dgs"
            j.progress = 0.25
            j.metrics.total_steps = j.params.iterations

        update_job(_s3_start, "progress")

        last_reported_step = -1

        def _train_progress(tp: TrainProgress) -> None:
            nonlocal last_reported_step
            # Throttle UI updates slightly if tqdm prints rapidly
            if tp.step is not None and tp.step == last_reported_step and tp.loss is None:
                return
            if tp.step is not None:
                last_reported_step = tp.step

            def _mut(j: Job) -> None:
                if tp.step is not None:
                    j.metrics.step = tp.step
                    total = tp.total_steps or j.params.iterations
                    j.metrics.total_steps = total
                    frac = min(1.0, max(0.0, tp.step / float(max(1, total))))
                    j.progress = round(0.25 + 0.67 * frac, 4)
                if tp.loss is not None:
                    j.metrics.loss = round(tp.loss, 5)
                if tp.num_gaussians is not None:
                    j.metrics.num_gaussians = tp.num_gaussians
                if tp.vram_mb is not None:
                    j.metrics.vram_mb = tp.vram_mb

            update_job(_mut, "progress")

        ply_path = await run_stage_train(
            job=job,
            job_dir=job_dir,
            cancel_event=cancel_event,
            on_log=emit_log,
            on_progress=_train_progress,
        )

        if cancel_event.is_set():
            raise JobCancelledError("Cancelled after training")

        # Stage 4: Vectorized NumPy .ply -> .splat export (0.92 -> 1.00)
        def _s4_start(j: Job) -> None:
            j.stage = "export_splat"
            j.progress = 0.93

        update_job(_s4_start, "progress")
        emit_log("[export] Converting scene.ply to compact browser scene.splat...")

        splat_path = job_dir / "output" / "scene.splat"
        num_gs, splat_bytes = await asyncio.to_thread(convert_ply_to_splat, ply_path, splat_path)
        ply_bytes = ply_path.stat().st_size

        def _done(j: Job) -> None:
            j.status = "completed"
            j.stage = "done"
            j.progress = 1.0
            j.metrics.step = j.params.iterations
            j.metrics.num_gaussians = num_gs
            j.outputs.ply_bytes = ply_bytes
            j.outputs.splat_bytes = splat_bytes

        update_job(_done, "status")
        emit_log(
            f"[export] Done! {num_gs:,} Gaussians "
            f"(scene.ply={ply_bytes:,} B, scene.splat={splat_bytes:,} B)."
        )
