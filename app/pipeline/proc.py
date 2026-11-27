"""Cross-platform async subprocess runner with clean process-tree cancellation."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

from app.core.queue import JobCancelledError


def kill_process_tree(pid: int) -> None:
    """Forcefully terminate a process and all of its children."""
    if pid <= 0:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except Exception:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass


async def run_subprocess_streaming(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    cancel_event: Optional[asyncio.Event] = None,
    on_line: Optional[Callable[[str], None]] = None,
) -> int:
    """Run a child process, streaming merged stdout/stderr lines and supporting instant cancel."""
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Cancelled before starting subprocess")

    merged_env = os.environ.copy()
    merged_env["PYTHONUNBUFFERED"] = "1"
    if env:
        merged_env.update(env)

    creationflags = 0
    start_new_session = False
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        start_new_session = True

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        creationflags=creationflags,
        start_new_session=start_new_session,
    )

    assert proc.stdout is not None

    async def _watch_cancel() -> None:
        if cancel_event is None:
            return
        await cancel_event.wait()
        if proc.returncode is None and proc.pid:
            kill_process_tree(proc.pid)

    cancel_task = asyncio.create_task(_watch_cancel()) if cancel_event is not None else None

    try:
        # Read chunks and split on both \n and \r so tqdm progress bars stream live
        buf = bytearray()
        while True:
            chunk = await proc.stdout.read(4096)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                idx_n = buf.find(b"\n")
                idx_r = buf.find(b"\r")
                candidates = [i for i in (idx_n, idx_r) if i != -1]
                if not candidates:
                    break
                cut = min(candidates)
                raw_line = bytes(buf[:cut])
                del buf[: cut + 1]
                text = raw_line.decode("utf-8", errors="replace").strip()
                if text and on_line is not None:
                    on_line(text)

        if buf:
            text = bytes(buf).decode("utf-8", errors="replace").strip()
            if text and on_line is not None:
                on_line(text)

        returncode = await proc.wait()
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled during subprocess execution")
        return returncode
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            try:
                await cancel_task
            except asyncio.CancelledError:
                pass
        if proc.returncode is None and proc.pid:
            kill_process_tree(proc.pid)
