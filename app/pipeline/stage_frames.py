"""Stage 1: OpenCV video frame extraction with blur rejection & image resizing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Callable, Optional

from app.core.config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from app.core.queue import JobCancelledError


def _resize_to_max(image, max_resolution: int):
    import cv2

    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_resolution:
        return image
    scale = max_resolution / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _laplacian_sharpness(frame) -> float:
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_frames_sync(
    *,
    input_dir: Path,
    images_dir: Path,
    input_type: str,
    max_frames: int,
    max_resolution: int,
    is_cancelled: Callable[[], bool],
    on_log: Callable[[str], None],
    on_progress: Callable[[float, int], None],
) -> int:
    """Extract sharp video frames or downscale uploaded images into colmap/images/."""
    import cv2

    images_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale frames
    for existing in images_dir.iterdir():
        if existing.is_file():
            existing.unlink()

    if input_type == "images":
        image_files = sorted(
            p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_files:
            raise RuntimeError("No valid image files found in job input directory.")

        # Uniformly subsample if user uploaded more than max_frames
        if len(image_files) > max_frames:
            step = len(image_files) / float(max_frames)
            image_files = [image_files[int(i * step)] for i in range(max_frames)]

        on_log(f"[frames] Processing {len(image_files)} uploaded image(s) (max_res={max_resolution}px)...")
        saved = 0
        total = len(image_files)
        for idx, src in enumerate(image_files, start=1):
            if is_cancelled():
                raise JobCancelledError("Cancelled during image preprocessing")
            img = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if img is None:
                on_log(f"[frames] Warning: skipping unreadable image {src.name}")
                continue
            resized = _resize_to_max(img, max_resolution)
            out_path = images_dir / f"frame_{saved + 1:04d}.jpg"
            cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            saved += 1
            on_progress(idx / float(total), saved)

        if saved < 2:
            raise RuntimeError("At least 2 readable images are required for SfM reconstruction.")
        on_log(f"[frames] Prepared {saved} image(s) in {images_dir}")
        return saved

    # Video extraction with sharp-frame selection per time window
    video_files = [
        p for p in sorted(input_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if not video_files:
        raise RuntimeError("No video file found in job input directory.")

    video_path = video_files[0]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path.name}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        on_log(
            f"[frames] Opened {video_path.name}: ~{total_frames} frames @ {fps:.1f} fps "
            f"(target={max_frames}, max_res={max_resolution}px)"
        )

        # Fallback if container doesn't report frame count
        if total_frames <= 0:
            frames_cache = []
            while True:
                if is_cancelled():
                    raise JobCancelledError("Cancelled during video decode")
                ok, frame = cap.read()
                if not ok:
                    break
                frames_cache.append(frame)
            total_frames = len(frames_cache)
            if total_frames < 2:
                raise RuntimeError("Video contains too few decodable frames.")
            target_count = min(max_frames, total_frames)
            window_size = total_frames / float(target_count)
            saved = 0
            for w_idx in range(target_count):
                if is_cancelled():
                    raise JobCancelledError("Cancelled during frame selection")
                start = int(w_idx * window_size)
                end = max(start + 1, int((w_idx + 1) * window_size))
                span = end - start
                samples = min(5, span)
                best_frame = None
                best_score = -1.0
                for s in range(samples):
                    f_idx = start + int(s * span / samples)
                    score = _laplacian_sharpness(frames_cache[f_idx])
                    if score > best_score:
                        best_score = score
                        best_frame = frames_cache[f_idx]
                if best_frame is not None:
                    resized = _resize_to_max(best_frame, max_resolution)
                    out_path = images_dir / f"frame_{saved + 1:04d}.jpg"
                    cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    saved += 1
                on_progress((w_idx + 1) / float(target_count), saved)
            on_log(f"[frames] Extracted {saved} sharp frame(s) from {video_path.name}")
            return saved

        target_count = min(max_frames, total_frames)
        window_size = total_frames / float(target_count)
        saved = 0

        for w_idx in range(target_count):
            if is_cancelled():
                raise JobCancelledError("Cancelled during frame extraction")
            start = int(w_idx * window_size)
            end = max(start + 1, int((w_idx + 1) * window_size))
            span = end - start
            samples = min(5, span)

            best_frame = None
            best_score = -1.0
            for s in range(samples):
                frame_idx = min(total_frames - 1, start + int(s * span / samples))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                score = _laplacian_sharpness(frame)
                if score > best_score:
                    best_score = score
                    best_frame = frame

            if best_frame is not None:
                resized = _resize_to_max(best_frame, max_resolution)
                out_path = images_dir / f"frame_{saved + 1:04d}.jpg"
                cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                saved += 1

            on_progress((w_idx + 1) / float(target_count), saved)

        if saved < 2:
            raise RuntimeError("Failed to extract enough sharp frames from video.")

        on_log(f"[frames] Extracted {saved} sharp frame(s) into {images_dir}")
        return saved
    finally:
        cap.release()


async def run_stage_frames(
    *,
    input_dir: Path,
    images_dir: Path,
    input_type: str,
    max_frames: int,
    max_resolution: int,
    cancel_event: asyncio.Event,
    on_log: Callable[[str], None],
    on_progress: Callable[[float, int], None],
) -> int:
    """Async wrapper running OpenCV frame extraction in a worker thread."""
    return await asyncio.to_thread(
        extract_frames_sync,
        input_dir=input_dir,
        images_dir=images_dir,
        input_type=input_type,
        max_frames=max_frames,
        max_resolution=max_resolution,
        is_cancelled=cancel_event.is_set,
        on_log=on_log,
        on_progress=on_progress,
    )
