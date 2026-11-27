"""Single-worker serialized GPU job queue with cancellation support."""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable, Optional, Set

from app.core.models import Job
from app.core.store import JobStore

logger = logging.getLogger(__name__)


class JobCancelledError(Exception):
    """Raised when an active job is cancelled by the user."""


class JobQueue:
    """Runs at most one GPU job at a time to prevent VRAM OOM crashes."""

    def __init__(
        self,
        store: JobStore,
        executor: Callable[[str, asyncio.Event], Awaitable[None]],
        on_event: Optional[Callable[[str, str, dict], None]] = None,
    ) -> None:
        self.store = store
        self.executor = executor
        self.on_event = on_event
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._active_job_id: Optional[str] = None
        self._active_cancel_event: Optional[asyncio.Event] = None
        self._cancelled_queued: Set[str] = set()

    @property
    def active_job_id(self) -> Optional[str]:
        return self._active_job_id

    def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="gpu-job-worker")

    async def stop(self) -> None:
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._worker_task = None

    async def enqueue(self, job_id: str) -> None:
        self._cancelled_queued.discard(job_id)
        await self._queue.put(job_id)

    def cancel(self, job_id: str) -> Optional[Job]:
        """Cancel a queued or currently running job."""
        job = self.store.get(job_id)
        if job is None:
            return None

        if job.status in ("completed", "failed", "cancelled"):
            return job

        if self._active_job_id == job_id and self._active_cancel_event is not None:
            self._active_cancel_event.set()
            updated = self.store.update(job_id, self._mark_cancelled)
            if updated and self.on_event:
                self.on_event(job_id, "status", updated.model_dump())
            return updated

        # Job is still waiting in queue
        self._cancelled_queued.add(job_id)
        updated = self.store.update(job_id, self._mark_cancelled)
        if updated and self.on_event:
            self.on_event(job_id, "status", updated.model_dump())
        return updated

    @staticmethod
    def _mark_cancelled(job: Job) -> None:
        job.status = "cancelled"
        if not job.error:
            job.error = "Cancelled by user"

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                if job_id in self._cancelled_queued:
                    self._cancelled_queued.discard(job_id)
                    continue

                job = self.store.get(job_id)
                if job is None or job.status == "cancelled":
                    continue

                cancel_event = asyncio.Event()
                self._active_job_id = job_id
                self._active_cancel_event = cancel_event

                try:
                    await self.executor(job_id, cancel_event)
                except JobCancelledError:
                    updated = self.store.update(job_id, self._mark_cancelled)
                    if updated and self.on_event:
                        self.on_event(job_id, "status", updated.model_dump())
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("Unhandled error while running job %s", job_id)

                    def _mark_failed(j: Job) -> None:
                        if j.status != "cancelled":
                            j.status = "failed"
                            j.error = str(exc) or exc.__class__.__name__

                    updated = self.store.update(job_id, _mark_failed)
                    if updated and self.on_event:
                        self.on_event(job_id, "status", updated.model_dump())
                finally:
                    self._active_job_id = None
                    self._active_cancel_event = None
            finally:
                self._queue.task_done()
