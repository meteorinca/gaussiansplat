"""Job CRUD, streaming multipart upload, cancellation, SSE, and output serving."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

import aiofiles
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse

from app.api.sse import SSEBroker
from app.core.config import (
    IMAGE_EXTENSIONS,
    PRESETS,
    UPLOAD_CHUNK_BYTES,
    VIDEO_EXTENSIONS,
)
from app.core.models import InputType, Job, JobParams, PresetName, StrategyName
from app.core.queue import JobQueue
from app.core.store import JobStore

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(filename: str, fallback: str) -> str:
    base = Path(filename or fallback).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or fallback


def _get_store(request: Request) -> JobStore:
    return request.app.state.store


def _get_queue(request: Request) -> JobQueue:
    return request.app.state.queue


def _get_broker(request: Request) -> SSEBroker:
    return request.app.state.broker


@router.get("", response_model=list[Job])
async def list_jobs(request: Request) -> list[Job]:
    return _get_store(request).list_jobs()


@router.post("", response_model=Job, status_code=status.HTTP_201_CREATED)
async def create_job(
    request: Request,
    files: List[UploadFile] = File(...),
    name: str = Form(""),
    preset: PresetName = Form("balanced"),
    strategy: StrategyName = Form("default"),
    iterations: Optional[int] = Form(None),
    max_frames: Optional[int] = Form(None),
    max_resolution: Optional[int] = Form(None),
    data_factor: Optional[int] = Form(None),
) -> Job:
    if not files:
        raise HTTPException(status_code=400, detail="At least one video or image file is required.")

    exts = [Path(f.filename or "").suffix.lower() for f in files]
    is_all_video = all(ext in VIDEO_EXTENSIONS for ext in exts)
    is_all_images = all(ext in IMAGE_EXTENSIONS for ext in exts)

    if is_all_video:
        if len(files) != 1:
            raise HTTPException(status_code=400, detail="Please upload a single video file per job.")
        input_type: InputType = "video"
    elif is_all_images:
        if len(files) < 2 and not getattr(request.app.state, "mock_gpu", False):
            raise HTTPException(
                status_code=400,
                detail="Please upload at least 2 overlapping photos (or a single video).",
            )
        input_type = "images"
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported or mixed file types. Upload 1 video "
                f"({', '.join(sorted(VIDEO_EXTENSIONS))}) or a set of images "
                f"({', '.join(sorted(IMAGE_EXTENSIONS))})."
            ),
        )

    preset_cfg = PRESETS[preset]
    params = JobParams(
        iterations=iterations if iterations is not None else preset_cfg.iterations,
        max_frames=max_frames if max_frames is not None else preset_cfg.max_frames,
        max_resolution=max_resolution if max_resolution is not None else preset_cfg.max_resolution,
        data_factor=data_factor if data_factor is not None else preset_cfg.data_factor,
    )

    store = _get_store(request)
    queue = _get_queue(request)
    broker = _get_broker(request)

    job_id = store.new_job_id()
    jdir = store.ensure_job_dirs(job_id)
    input_dir = jdir / "input"

    try:
        for idx, upload in enumerate(files):
            fallback = f"file_{idx:04d}{Path(upload.filename or '').suffix.lower()}"
            safe_name = _sanitize_filename(upload.filename or fallback, fallback)
            # Avoid filename collisions when uploading multiple images
            dest = input_dir / safe_name
            if dest.exists():
                dest = input_dir / f"{idx:04d}_{safe_name}"
            async with aiofiles.open(dest, "wb") as out_fh:
                while True:
                    chunk = await upload.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    await out_fh.write(chunk)
            await upload.close()
    except Exception as exc:
        store.delete(job_id)
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}") from exc

    job_name = name.strip()
    if not job_name:
        first_stem = Path(files[0].filename or job_id).stem
        job_name = first_stem[:64] or job_id

    job = Job(
        id=job_id,
        name=job_name,
        input_type=input_type,
        preset=preset,
        strategy=strategy,
        params=params,
        status="queued",
        stage="queued",
        progress=0.0,
    )
    job.metrics.total_steps = params.iterations
    store.save(job)
    broker.publish(job_id, "status", job.model_dump())
    await queue.enqueue(job_id)
    return job


@router.get("/{job_id}", response_model=Job)
async def get_job(job_id: str, request: Request) -> Job:
    job = _get_store(request).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.post("/{job_id}/cancel", response_model=Job)
async def cancel_job(job_id: str, request: Request) -> Job:
    job = _get_queue(request).cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.delete("/{job_id}")
async def delete_job(job_id: str, request: Request) -> dict:
    store = _get_store(request)
    queue = _get_queue(request)
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status in ("queued", "running"):
        queue.cancel(job_id)
    deleted = store.delete(job_id)
    return {"deleted": deleted, "id": job_id}


@router.get("/{job_id}/events")
async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
    store = _get_store(request)
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    broker = _get_broker(request)
    return StreamingResponse(
        broker.subscribe(job_id, initial_snapshot=job.model_dump()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{job_id}/logs", response_class=PlainTextResponse)
async def get_job_logs(job_id: str, request: Request) -> PlainTextResponse:
    store = _get_store(request)
    if store.get(job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return PlainTextResponse(store.read_logs(job_id))


@router.get("/{job_id}/output/scene.splat")
async def get_scene_splat(job_id: str, request: Request) -> FileResponse:
    store = _get_store(request)
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    splat_path = store.job_dir(job_id) / "output" / "scene.splat"
    if not splat_path.is_file():
        raise HTTPException(status_code=404, detail="scene.splat not generated yet")
    return FileResponse(
        path=splat_path,
        media_type="application/octet-stream",
        filename=f"{_sanitize_filename(job.name, job.id)}.splat",
    )


@router.get("/{job_id}/output/scene.ply")
async def get_scene_ply(job_id: str, request: Request) -> FileResponse:
    store = _get_store(request)
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    ply_path = store.job_dir(job_id) / "output" / "scene.ply"
    if not ply_path.is_file():
        raise HTTPException(status_code=404, detail="scene.ply not generated yet")
    return FileResponse(
        path=ply_path,
        media_type="application/octet-stream",
        filename=f"{_sanitize_filename(job.name, job.id)}.ply",
        headers={
            "Content-Disposition": f'attachment; filename="{_sanitize_filename(job.name, job.id)}.ply"'
        },
    )
