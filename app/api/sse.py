"""Per-job asyncio.Queue pub/sub hub for Server-Sent Events (SSE)."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from typing import AsyncIterator, Dict, Set


class SSEBroker:
    """In-memory event broadcaster keyed by job_id."""

    def __init__(self) -> None:
        self._subscribers: Dict[str, Set[asyncio.Queue[tuple[str, dict]]]] = defaultdict(set)

    def publish(self, job_id: str, event: str, data: dict) -> None:
        queues = list(self._subscribers.get(job_id, ()))
        for q in queues:
            try:
                q.put_nowait((event, data))
            except asyncio.QueueFull:
                # Drop oldest message so slow clients don't stall the pipeline
                try:
                    q.get_nowait()
                    q.put_nowait((event, data))
                except Exception:
                    pass

    async def subscribe(
        self,
        job_id: str,
        initial_snapshot: dict | None = None,
        keepalive_seconds: float = 15.0,
    ) -> AsyncIterator[str]:
        q: asyncio.Queue[tuple[str, dict]] = asyncio.Queue(maxsize=256)
        self._subscribers[job_id].add(q)
        try:
            if initial_snapshot is not None:
                yield format_sse("snapshot", initial_snapshot)

            while True:
                try:
                    event, data = await asyncio.wait_for(q.get(), timeout=keepalive_seconds)
                    yield format_sse(event, data)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            self._subscribers[job_id].discard(q)
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)


def format_sse(event: str, data: dict) -> str:
    payload = json.dumps(data, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"
