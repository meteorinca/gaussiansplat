"""API integration tests using FastAPI TestClient in --mock-gpu mode."""

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def test_system_and_mock_job_lifecycle(tmp_path: Path) -> None:
    app = create_app(jobs_dir=tmp_path, mock_gpu=True)
    with TestClient(app) as client:
        # 1. System probe
        sys_res = client.get("/api/system")
        assert sys_res.status_code == 200
        sys_data = sys_res.json()
        assert sys_data["ready"] is True
        assert sys_data["mock_gpu"] is True

        # 2. Upload a mock video job
        resp = client.post(
            "/api/jobs",
            data={"name": "test_clip", "preset": "fast", "strategy": "default"},
            files=[("files", ("clip.mp4", b"fake-video-bytes", "video/mp4"))],
        )
        assert resp.status_code == 201
        job = resp.json()
        job_id = job["id"]
        assert job["name"] == "test_clip"
        assert job["input_type"] == "video"

        # 3. Wait for mock pipeline to complete (~5s)
        deadline = time.time() + 15.0
        final_job = job
        while time.time() < deadline:
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            final_job = r.json()
            if final_job["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.2)

        assert final_job["status"] == "completed", f"Unexpected job state: {final_job}"
        assert final_job["outputs"]["splat_bytes"] > 0
        assert final_job["outputs"]["ply_bytes"] > 0

        # 4. Download outputs and logs
        splat_res = client.get(f"/api/jobs/{job_id}/output/scene.splat")
        assert splat_res.status_code == 200
        assert len(splat_res.content) == final_job["outputs"]["splat_bytes"]

        ply_res = client.get(f"/api/jobs/{job_id}/output/scene.ply")
        assert ply_res.status_code == 200
        assert len(ply_res.content) == final_job["outputs"]["ply_bytes"]

        log_res = client.get(f"/api/jobs/{job_id}/logs")
        assert log_res.status_code == 200
        assert "[mock]" in log_res.text

        # 5. Delete job
        del_res = client.delete(f"/api/jobs/{job_id}")
        assert del_res.status_code == 200
        assert client.get(f"/api/jobs/{job_id}").status_code == 404
