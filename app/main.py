"""FastAPI application factory, lifecycle management, and CLI entrypoint."""

from __future__ import annotations

import argparse
import logging
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.jobs import router as jobs_router
from app.api.sse import SSEBroker
from app.api.system import router as system_router
from app.core.config import DEFAULT_HOST, DEFAULT_PORT, JOBS_DIR, WEB_DIR
from app.core.queue import JobQueue
from app.core.store import JobStore
from app.pipeline.runner import PipelineRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    *,
    jobs_dir: Optional[Path] = None,
    mock_gpu: bool = False,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    store = JobStore(jobs_dir=jobs_dir or JOBS_DIR)
    broker = SSEBroker()
    runner = PipelineRunner(store=store, broker=broker, mock_gpu=mock_gpu)
    queue = JobQueue(
        store=store,
        executor=runner.run_job,
        on_event=broker.publish,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        recovered = store.recover_interrupted_jobs()
        if recovered:
            logger.warning("Recovered %d interrupted job(s) from previous run.", recovered)
        queue.start()
        yield
        await queue.stop()

    app = FastAPI(
        title="GaussianSplat Local",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.broker = broker
    app.state.queue = queue
    app.state.runner = runner
    app.state.mock_gpu = mock_gpu

    app.include_router(system_router)
    app.include_router(jobs_router)

    # Serve static frontend assets
    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    return app


def _open_browser_delayed(url: str, delay: float = 1.0) -> None:
    def _worker() -> None:
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GaussianSplat Local Web Server")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--mock-gpu",
        action="store_true",
        help="Simulate the 4-stage pipeline without requiring a CUDA GPU.",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the web UI in the default browser.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    if not args.no_open:
        _open_browser_delayed(url, delay=1.0)
    app = create_app(mock_gpu=args.mock_gpu)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
