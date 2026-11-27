"""Atomic JSON job persistence and startup recovery."""

from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from app.core.config import JOBS_DIR, ensure_runtime_dirs
from app.core.models import Job, utc_now_iso


class JobStore:
    """Thread-safe, atomic file-backed store for jobs under data/jobs/<id>/."""

    def __init__(self, jobs_dir: Path | None = None) -> None:
        self.jobs_dir = ensure_runtime_dirs(jobs_dir or JOBS_DIR)
        self._lock = threading.RLock()

    def new_job_id(self) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        suffix = uuid.uuid4().hex[:6]
        return f"j_{stamp}_{suffix}"

    def job_dir(self, job_id: str) -> Path:
        # Guard against path traversal
        if "/" in job_id or "\\" in job_id or ".." in job_id:
            raise ValueError(f"Invalid job id: {job_id}")
        return self.jobs_dir / job_id

    def job_json_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def job_log_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.log"

    def ensure_job_dirs(self, job_id: str) -> Path:
        jdir = self.job_dir(job_id)
        (jdir / "input").mkdir(parents=True, exist_ok=True)
        (jdir / "colmap" / "images").mkdir(parents=True, exist_ok=True)
        (jdir / "colmap" / "sparse").mkdir(parents=True, exist_ok=True)
        (jdir / "output").mkdir(parents=True, exist_ok=True)
        return jdir

    def save(self, job: Job) -> Job:
        with self._lock:
            jdir = self.job_dir(job.id)
            jdir.mkdir(parents=True, exist_ok=True)
            job.updated_at = utc_now_iso()
            target = self.job_json_path(job.id)
            tmp = target.with_suffix(".json.tmp")
            payload = job.model_dump_json(indent=2)
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
            return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            try:
                path = self.job_json_path(job_id)
            except ValueError:
                return None
            if not path.is_file():
                return None
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return Job.model_validate(data)
            except Exception:
                return None

    def update(self, job_id: str, mutator: Callable[[Job], None]) -> Optional[Job]:
        with self._lock:
            job = self.get(job_id)
            if job is None:
                return None
            mutator(job)
            return self.save(job)

    def list_jobs(self) -> list[Job]:
        with self._lock:
            jobs: list[Job] = []
            if not self.jobs_dir.exists():
                return jobs
            for entry in self.jobs_dir.iterdir():
                if not entry.is_dir():
                    continue
                jpath = entry / "job.json"
                if not jpath.is_file():
                    continue
                try:
                    data = json.loads(jpath.read_text(encoding="utf-8"))
                    jobs.append(Job.model_validate(data))
                except Exception:
                    continue
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return jobs

    def delete(self, job_id: str) -> bool:
        with self._lock:
            try:
                jdir = self.job_dir(job_id)
            except ValueError:
                return False
            if not jdir.exists():
                return False
            shutil.rmtree(jdir, ignore_errors=True)
            return True

    def append_log(self, job_id: str, line: str) -> None:
        with self._lock:
            jdir = self.job_dir(job_id)
            jdir.mkdir(parents=True, exist_ok=True)
            log_path = self.job_log_path(job_id)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line.rstrip("\r\n") + "\n")

    def read_logs(self, job_id: str) -> str:
        log_path = self.job_log_path(job_id)
        if not log_path.is_file():
            return ""
        return log_path.read_text(encoding="utf-8", errors="replace")

    def recover_interrupted_jobs(self) -> int:
        """Mark any jobs left in running or queued state on startup as failed."""
        recovered = 0
        with self._lock:
            for job in self.list_jobs():
                if job.status in ("running", "queued"):
                    job.status = "failed"
                    job.error = "Interrupted by server restart"
                    self.save(job)
                    recovered += 1
        return recovered
