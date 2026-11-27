"""Stage 3: Run vendored gsplat simple_trainer.py in a child process and parse progress."""

from __future__ import annotations

import asyncio
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from app.core.config import GSPLAT_TRAINER_DIR, GSPLAT_TRAINER_SCRIPT
from app.core.models import Job
from app.pipeline.proc import run_subprocess_streaming

# Matches gsplat simple_trainer.py tqdm output, e.g.:
#   loss=0.021 | sh degree=3 | :  48%|#### | 7200/15000 [01:12<01:18, 99.1it/s]
#   Step 7200: ... Num GS: 184520
_STEP_FRAC_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")
_LOSS_RE = re.compile(r"loss\s*[=:]\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)", re.IGNORECASE)
_GS_RE = re.compile(r"(?:num[\s_]*gs|gs|gaussians)\s*[=:]\s*(\d+)", re.IGNORECASE)
_MEM_RE = re.compile(r"(?:mem|vram)\s*[=:]\s*([0-9]*\.?[0-9]+)\s*(gb|mb)?", re.IGNORECASE)
_OOM_RE = re.compile(r"cuda out of memory|outofmemoryerror|cublas_status_alloc_failed", re.IGNORECASE)


@dataclass
class TrainProgress:
    step: Optional[int] = None
    total_steps: Optional[int] = None
    loss: Optional[float] = None
    num_gaussians: Optional[int] = None
    vram_mb: Optional[int] = None


def parse_trainer_line(line: str, expected_total_steps: int) -> Optional[TrainProgress]:
    """Extract training step, loss, Gaussian count, and VRAM from a trainer log line."""
    prog = TrainProgress()
    matched = False

    loss_m = _LOSS_RE.search(line)
    if loss_m:
        try:
            prog.loss = float(loss_m.group(1))
            matched = True
        except ValueError:
            pass

    gs_m = _GS_RE.search(line)
    if gs_m:
        try:
            prog.num_gaussians = int(gs_m.group(1))
            matched = True
        except ValueError:
            pass

    mem_m = _MEM_RE.search(line)
    if mem_m:
        try:
            val = float(mem_m.group(1))
            unit = (mem_m.group(2) or "gb").lower()
            prog.vram_mb = int(val * 1024) if unit == "gb" else int(val)
            matched = True
        except ValueError:
            pass

    # Look for step/total matching expected_total_steps
    for step_m in _STEP_FRAC_RE.finditer(line):
        cur = int(step_m.group(1))
        tot = int(step_m.group(2))
        if tot == expected_total_steps or (tot >= 100 and cur <= tot):
            prog.step = cur
            prog.total_steps = tot
            matched = True
            break

    return prog if matched else None


def find_exported_ply(train_out_dir: Path, iterations: int) -> Optional[Path]:
    """Locate the PLY exported by gsplat simple_trainer.py."""
    candidates = [
        train_out_dir / "ply" / f"point_cloud_{iterations - 1}.ply",
        train_out_dir / "ply" / f"point_cloud_{iterations}.ply",
    ]
    for c in candidates:
        if c.is_file():
            return c

    ply_dir = train_out_dir / "ply"
    if ply_dir.is_dir():
        plys = sorted(ply_dir.glob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
        if plys:
            return plys[0]

    any_plys = sorted(train_out_dir.rglob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    return any_plys[0] if any_plys else None


async def run_stage_train(
    *,
    job: Job,
    job_dir: Path,
    cancel_event: asyncio.Event,
    on_log: Callable[[str], None],
    on_progress: Callable[[TrainProgress], None],
) -> Path:
    """Run gsplat simple_trainer.py and copy resulting PLY to output/scene.ply."""
    if not GSPLAT_TRAINER_SCRIPT.is_file():
        raise RuntimeError(
            f"Vendored trainer not found at {GSPLAT_TRAINER_SCRIPT}. "
            "Run: python scripts/fetch_upstream.py"
        )

    colmap_dir = job_dir / "colmap"
    train_out_dir = job_dir / "train_out"
    output_dir = job_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    iterations = job.params.iterations
    cmd = [
        sys.executable,
        str(GSPLAT_TRAINER_SCRIPT),
        job.strategy,
        "--data_dir",
        str(colmap_dir),
        "--result_dir",
        str(train_out_dir),
        "--data_factor",
        str(job.params.data_factor),
        "--max_steps",
        str(iterations),
        "--save_ply",
        "--ply_steps",
        str(iterations),
        "--eval_steps",
        "-1",
        "--disable_viewer",
    ]

    on_log(f"[train] Launching gsplat trainer ({job.strategy}, {iterations} steps)...")
    oom_detected = False

    def _handle_line(line: str) -> None:
        nonlocal oom_detected
        on_log(line)
        if _OOM_RE.search(line):
            oom_detected = True
        parsed = parse_trainer_line(line, iterations)
        if parsed is not None:
            on_progress(parsed)

    rc = await run_subprocess_streaming(
        cmd,
        cwd=GSPLAT_TRAINER_DIR,
        cancel_event=cancel_event,
        on_line=_handle_line,
    )

    if rc != 0:
        if oom_detected:
            raise RuntimeError(
                "CUDA Out of Memory during 3DGS training. "
                "Switch to the 'Fast' preset, reduce max resolution, or close GPU-heavy apps."
            )
        raise RuntimeError(f"gsplat training exited with code {rc}. Check job logs for details.")

    ply_src = find_exported_ply(train_out_dir, iterations)
    if ply_src is None:
        raise RuntimeError(
            f"Training finished but no .ply file was found under {train_out_dir}."
        )

    ply_dst = output_dir / "scene.ply"
    shutil.copy2(ply_src, ply_dst)
    on_log(f"[train] Saved trained PLY to {ply_dst} ({ply_dst.stat().st_size:,} bytes)")
    return ply_dst
