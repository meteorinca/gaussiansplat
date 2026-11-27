"""Unit tests for atomic JobStore persistence and startup recovery."""

from pathlib import Path

from app.core.models import Job, JobParams
from app.core.store import JobStore


def test_store_save_get_list_delete(tmp_path: Path) -> None:
    store = JobStore(jobs_dir=tmp_path)
    job = Job(
        id=store.new_job_id(),
        name="desk_plant",
        input_type="video",
        preset="fast",
        strategy="default",
        params=JobParams(iterations=7000, max_frames=80, max_resolution=1200, data_factor=2),
    )
    store.save(job)

    loaded = store.get(job.id)
    assert loaded is not None
    assert loaded.name == "desk_plant"
    assert loaded.params.iterations == 7000

    listed = store.list_jobs()
    assert len(listed) == 1
    assert listed[0].id == job.id

    store.append_log(job.id, "line 1")
    store.append_log(job.id, "line 2")
    assert store.read_logs(job.id) == "line 1\nline 2\n"

    assert store.delete(job.id) is True
    assert store.get(job.id) is None


def test_store_recover_interrupted_jobs(tmp_path: Path) -> None:
    store = JobStore(jobs_dir=tmp_path)
    running_job = Job(
        id="j_running",
        name="in_flight",
        input_type="video",
        params=JobParams(),
        status="running",
        stage="train_3dgs",
    )
    completed_job = Job(
        id="j_done",
        name="finished",
        input_type="images",
        params=JobParams(),
        status="completed",
        stage="done",
        progress=1.0,
    )
    store.save(running_job)
    store.save(completed_job)

    recovered = store.recover_interrupted_jobs()
    assert recovered == 1

    r = store.get("j_running")
    c = store.get("j_done")
    assert r is not None and r.status == "failed"
    assert "restart" in r.error.lower()
    assert c is not None and c.status == "completed"
