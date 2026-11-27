# Implementation Plan — GaussianSplat Local (Python + FastAPI Edition)

This document defines the architecture, upstream repository audit (what we reuse vs. discard), API contracts, pipeline internals, and step-by-step build roadmap for **GaussianSplat Local**.

---

## 1. Core Design Decisions (Why We Pivoted From Go + Custom Trainer)

1. **Single Backend Language (Python + FastAPI)**
   - A local single-user GPU webapp does not benefit from splitting the backend across Go and Python.
   - FastAPI serves the static HTML/CSS/JS UI, streams multipart uploads to disk, runs a serialized single-GPU queue, and pushes real-time Server-Sent Events (SSE) in one language with one debugger.
   - One-click launch on Windows is achieved cleanly via `start.bat` (auto-activates `.venv`, boots Uvicorn, opens `http://127.0.0.1:8000`).
2. **Don't Reinvent 3DGS Math, SfM, or WebGL Shaders**
   - Writing a custom 3DGS training loop or WebGL splat rasterizer from scratch is the #1 source of bugs (coordinate-frame mismatches, unstable densification, OOMs, broken depth sorting).
   - Instead, we pull **only the minimal, proven components** from top open-source repositories and discard everything else.
3. **Minimal External Dependencies on Windows**
   - Prebuilt `gsplat` Windows wheels eliminate Visual Studio C++ / CUDA compilation.
   - `pycolmap` eliminates manual COLMAP installation and `PATH` configuration.
   - `opencv-python-headless` eliminates manual FFmpeg installation.

---

## 2. Upstream Repository Audit (What We Clone/Install vs. Discard)

### A. 3DGS Trainer: `nerfstudio-project/gsplat` (Apache-2.0)
- **Why chosen over alternatives**:
  - *vs. `graphdeco-inria/gaussian-splatting`*: INRIA's repo has a non-commercial license, requires compiling C++/CUDA extensions on Windows, and uses ~4× more VRAM.
  - *vs. full `nerfstudio` (`splatfacto`)*: Full Nerfstudio installs a heavy dependency tree (Viser, Tyro, TinyCUDANN, Nerfacc) that frequently breaks on Windows.
- **How we use it**:
  1. **Install the CUDA engine** via prebuilt Windows wheel (`pip install gsplat --index-url https://docs.gsplat.studio/whl/pt24cu124`).
  2. **Clone & prune** via `scripts/fetch_upstream.py` (pinned to a known-good release tag/commit) into `vendor/gsplat_trainer/`:

| Path in `nerfstudio-project/gsplat` | Action | Reason |
| :--- | :---: | :--- |
| `examples/simple_trainer.py` | **KEEP** | Battle-tested 3DGS trainer with `--save_ply`, `--ply_steps`, `--disable_viewer`, `default` & `mcmc` strategies |
| `examples/datasets/colmap.py` | **KEEP** | Proven COLMAP sparse dataset loader + camera normalization |
| `examples/datasets/normalize.py` | **KEEP** | Imported by `colmap.py` to normalize scene scale/orientation |
| `examples/utils.py` | **KEEP** | Small math/logging helpers imported by `simple_trainer.py` |
| `gsplat/cuda/`, `setup.py` | **DISCARD** | Using prebuilt wheel; never compile CUDA locally |
| `examples/benchmarks/`, `profiling/`, `tests/`, `docs/` | **DISCARD** | Benchmark & CI bloat |
| `examples/simple_viewer.py`, `simple_trainer_2dgs.py`, `datasets/traj.py` | **DISCARD** | Unused viewers/experimental trainers |

> **Windows `pycolmap` Compatibility Note**: `gsplat`'s `examples/datasets/colmap.py` expects a COLMAP binary reader (`pycolmap.SceneManager`). Because the official `pycolmap` SfM package uses `pycolmap.Reconstruction`, `scripts/fetch_upstream.py` applies a tiny, isolated adapter in `vendor/gsplat_trainer/datasets/colmap_reader.py` (~60 lines) using `pycolmap.Reconstruction` directly—avoiding package name collisions between `pycolmap` (official COLMAP bindings) and the older third-party `pycolmap` reader.

### B. Camera Pose Estimation (SfM): `pycolmap` (BSD-3-Clause)
- **Install**: `pip install pycolmap` (official prebuilt Windows wheel).
- **Used functions**:
  - `pycolmap.extract_features(...)`
  - `pycolmap.match_sequential(...)` (for ordered video frames) or `pycolmap.match_exhaustive(...)` (for unordered photos)
  - `pycolmap.incremental_mapping(...)`
- **Discarded**: Dense MVS (`patch_match_stereo`, `stereo_fusion`) and GUI—3DGS only needs sparse camera poses and the initial sparse point cloud (`sparse/0/`).

### C. Frame Extraction: `opencv-python-headless` (Apache-2.0)
- **Install**: `pip install opencv-python-headless`.
- **Why**: Reads `.mp4`/`.mov` frames directly in Python, resizes to `max_resolution`, and selects the sharpest frame per time window via Laplacian variance (`cv2.Laplacian(gray, cv2.CV_64F).var()`)—producing cleaner COLMAP reconstructions than naive fixed-interval FFmpeg extraction, with zero external `ffmpeg.exe` setup.

### D. Browser 3D Splat Viewer: `huggingface/gsplat.js` (MIT)
- **Why chosen over alternatives**:
  - Dedicated strictly to Gaussian Splatting (no heavy Three.js dependency required).
  - Supports `.splat` and `.ply` directly with smooth orbit controls and low memory overhead.
- **How we use it**: Vendor a single prebuilt ESM bundle (`web/vendor/gsplat.min.js`) so the webapp works **100% offline** with zero CDN calls and zero Node.js build steps.

---

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser (Vanilla HTML / CSS / JS)"]
        UI["Upload & Preset Form"]
        MON["SSE Live Monitor"]
        VIEW["gsplat.js WebGL Viewer"]
    end

    subgraph FastAPI["FastAPI App (Python)"]
        ROUTER["REST & SSE Routes"]
        PROBE["GPU / Env Probe"]
        QUEUE["Single-GPU asyncio Queue"]
        STORE["Atomic job.json Store"]
        RUNNER["Pipeline Orchestrator"]
    end

    subgraph Stages["Pipeline Stages"]
        S1["1. OpenCV Sharp Frames"]
        S2["2. pycolmap Sparse SfM"]
        S3["3. gsplat simple_trainer.py (CUDA)"]
        S4["4. NumPy .ply -> .splat"]
    end

    UI -->|POST /api/jobs| ROUTER
    MON -->|GET /api/jobs/:id/events| ROUTER
    VIEW -->|GET /api/jobs/:id/output/scene.splat| ROUTER
    ROUTER --> PROBE
    ROUTER --> QUEUE
    QUEUE --> STORE
    QUEUE --> RUNNER
    RUNNER --> S1 --> S2 --> S3 --> S4
    S4 --> STORE
```

---

## 4. Repository Layout

```text
gaussiansplat/
├── start.bat                         # One-click Windows launcher
├── requirements.txt                  # FastAPI, uvicorn, aiofiles, pycolmap, opencv, plyfile
├── scripts/
│   └── fetch_upstream.py             # Clones gsplat @ pinned tag, copies only needed files
├── app/
│   ├── __init__.py
│   ├── main.py                       # FastAPI app, CLI args (--port, --mock-gpu, --no-open)
│   ├── api/
│   │   ├── system.py                 # GET /api/system (GPU, VRAM, CUDA, package health)
│   │   ├── jobs.py                   # CRUD, chunked upload, cancel, output serving
│   │   └── sse.py                    # Per-job asyncio.Queue pub/sub for SSE
│   ├── core/
│   │   ├── config.py                 # Paths, presets, default hyperparameters
│   │   ├── models.py                 # Pydantic models (Job, JobParams, Metrics, SystemInfo)
│   │   ├── store.py                  # Atomic job.json read/write & startup recovery
│   │   └── queue.py                  # Single-worker serialized GPU job queue
│   └── pipeline/
│       ├── runner.py                 # Executes stages 1..4, updates state, handles cancel
│       ├── proc.py                   # Cross-platform subprocess runner + Windows taskkill /T /F
│       ├── stage_frames.py           # OpenCV video frame extraction + blur rejection + resize
│       ├── stage_sfm.py              # pycolmap sparse reconstruction (runs in child process)
│       ├── stage_train.py            # Runs vendor/gsplat_trainer/simple_trainer.py + parses logs
│       ├── stage_export.py           # Vectorized NumPy .ply -> .splat converter
│       └── stage_mock.py             # Simulated pipeline for --mock-gpu testing
├── vendor/
│   └── gsplat_trainer/               # Populated by scripts/fetch_upstream.py (gitignored or pinned)
│       ├── simple_trainer.py
│       ├── utils.py
│       └── datasets/
│           ├── colmap.py
│           └── normalize.py
├── web/
│   ├── index.html                    # Single-page dark-mode layout
│   ├── styles.css                    # Minimalistic responsive CSS
│   ├── js/
│   │   ├── app.js                    # Upload, presets, job list, state management
│   │   ├── sse.js                    # EventSource client with auto-reconnect
│   │   └── viewer.js                 # Wrapper around gsplat.js (orbit, reset, download)
│   └── vendor/
│       └── gsplat.min.js             # Offline-ready vendored gsplat.js bundle
└── data/                             # Created at runtime (gitignored)
    └── jobs/
        └── <job-id>/
            ├── job.json              # Authoritative job metadata & metrics
            ├── job.log               # Full combined stage logs
            ├── input/                # Raw uploaded video or images
            ├── colmap/
            │   ├── images/           # Extracted/resized training images (gsplat layout)
            │   ├── database.db       # pycolmap SQLite DB
            │   └── sparse/0/         # cameras.bin, images.bin, points3D.bin
            └── output/
                ├── scene.ply         # Standard 3DGS PLY from gsplat
                └── scene.splat       # Compact 32B/splat file for browser viewer
```

> **Notice the directory layout**: `data/jobs/<id>/colmap/` directly contains `images/` and `sparse/0/`. That matches `gsplat`'s `simple_trainer.py --data_dir` format out of the box—zero file copying between Stage 2 and Stage 3.

---

## 5. Data Models & Persistence

No database server or ORM is needed. Each job is stored as an atomic JSON file at `data/jobs/<job-id>/job.json` (write to `job.json.tmp`, then `os.replace`). On server startup, any job left in `running` state is marked `failed` (`"Interrupted by server restart"`).

### `job.json` Schema
```json
{
  "id": "j_20261125_a1b2c3",
  "name": "desk_plant",
  "input_type": "video",
  "preset": "balanced",
  "strategy": "default",
  "params": {
    "iterations": 15000,
    "max_frames": 120,
    "max_resolution": 1600,
    "data_factor": 1
  },
  "status": "running",
  "stage": "train_3dgs",
  "progress": 0.48,
  "metrics": {
    "step": 7200,
    "total_steps": 15000,
    "loss": 0.0194,
    "num_gaussians": 184520,
    "vram_mb": 4310
  },
  "outputs": {
    "ply_bytes": 0,
    "splat_bytes": 0
  },
  "error": "",
  "created_at": "2026-11-25T12:00:00Z",
  "updated_at": "2026-11-25T12:04:12Z"
}
```

### Job States & Stages
- **States**: `queued` → `running` → (`completed` | `failed` | `cancelled`)
- **Stages**: `extract_frames` → `sfm_colmap` → `train_3dgs` → `export_splat`

---

## 6. HTTP API & SSE Specification

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/system` | Checks `torch.cuda.is_available()`, GPU name, total/free VRAM, `gsplat` import, `pycolmap` import, and whether `vendor/gsplat_trainer/simple_trainer.py` is present. |
| `GET` | `/api/jobs` | Lists all jobs sorted newest-first. |
| `POST` | `/api/jobs` | `multipart/form-data`: `name`, `preset` (`fast`\|`balanced`\|`high`), `strategy` (`default`\|`mcmc`), optional overrides, and `files` (1 video or N images). Streams directly to disk via `aiofiles` in 1 MB chunks. Returns `201 Created`. |
| `GET` | `/api/jobs/{id}` | Returns full `Job` JSON. |
| `DELETE` | `/api/jobs/{id}` | Cancels if active and removes `data/jobs/{id}` from disk. |
| `POST` | `/api/jobs/{id}/cancel` | Cancels a queued or running job and terminates its subprocess tree. |
| `GET` | `/api/jobs/{id}/events` | **SSE stream** (`text/event-stream`). Sends current job snapshot immediately, then live `progress`, `log`, and `status` events. |
| `GET` | `/api/jobs/{id}/logs` | Returns raw `job.log` as `text/plain`. |
| `GET` | `/api/jobs/{id}/output/scene.splat` | Streams `scene.splat` (`FileResponse` with range support for fast browser loading). |
| `GET` | `/api/jobs/{id}/output/scene.ply` | Downloads `scene.ply` (`Content-Disposition: attachment`). |

---

## 7. Pipeline Internals (Subprocess Isolation & Progress Parsing)

### Why Run Stages 2 & 3 as Child Subprocesses?
Even though everything is Python, running `pycolmap` and `gsplat` training in **isolated child processes** (`sys.executable ...`) via `app/pipeline/proc.py` solves three huge problems:
1. **Guaranteed VRAM Release**: When training finishes or crashes, the OS reclaims 100% of GPU memory when the child process exits.
2. **Instant Cancellation**: Cancelling a job kills the child process tree immediately (`taskkill /F /T /PID <pid>` on Windows, `os.killpg` on Linux/macOS) without leaving zombie threads inside FastAPI.
3. **Zero Blocking**: FastAPI's async event loop stays 100% responsive for UI requests and SSE streaming.

### Stage Details

1. **Stage 1 — `stage_frames.py` (OpenCV)**
   - **Video input**: Splits total frame count into `max_frames` uniform windows. Within each window, samples up to 5 frames, computes sharpness (`cv2.Laplacian(gray, cv2.CV_64F).var()`), and saves the sharpest frame resized so `max(w, h) <= max_resolution` as `colmap/images/frame_0001.jpg`.
   - **Image input**: Copies and downscales any image exceeding `max_resolution` into `colmap/images/`.

2. **Stage 2 — `stage_sfm.py` (`pycolmap`)**
   - Runs as a child script (`python -m app.pipeline.stage_sfm <job_dir> <input_type>`):
     - `pycolmap.extract_features(db, images_dir, camera_mode=SINGLE if video else AUTO)`
     - `pycolmap.match_sequential(db)` for video, or `pycolmap.match_exhaustive(db)` for unordered photos.
     - `maps = pycolmap.incremental_mapping(db, images_dir, sparse_dir)`
     - Picks the largest registered model, writes it to `colmap/sparse/0/`, and fails with a clear user message if fewer than 50% of frames registered.

3. **Stage 3 — `stage_train.py` (`gsplat` `simple_trainer.py`)**
   - Invokes the vendored upstream trainer directly:
     ```text
     <venv-python> vendor/gsplat_trainer/simple_trainer.py <default|mcmc> \
       --data_dir <job>/colmap \
       --result_dir <job>/train_out \
       --data_factor <factor> \
       --max_steps <iterations> \
       --save_ply \
       --ply_steps <iterations> \
       --eval_steps -1 \
       --disable_viewer
     ```
   - Streams `stdout`/`stderr` line-by-line, appends to `job.log`, and parses `simple_trainer.py`'s tqdm/progress output (step, loss, `GS` count) with a lightweight regex to emit structured SSE `progress` events.
   - Moves the generated `train_out/ply/point_cloud_<iter>.ply` to `output/scene.ply`.

4. **Stage 4 — `stage_export.py` (NumPy `.ply` → `.splat`)**
   - Uses `plyfile` + vectorized `numpy` (~45 lines) to convert `output/scene.ply` into `output/scene.splat` (32 bytes per Gaussian, sorted descending by volume × opacity):
     - `x, y, z`: `3 × float32` (12 bytes)
     - `exp(scale_0..2)`: `3 × float32` (12 bytes)
     - `rgba`: `4 × uint8` via `clamp(0.5 + 0.28209479 * f_dc, 0, 1) * 255` and `sigmoid(opacity) * 255` (4 bytes)
     - `quat`: `4 × uint8` normalized `rot_0..3` mapped `[-1, 1] → [0, 255]` (4 bytes)
   - Converts 500,000 splats in ~0.3 seconds.

---

## 8. One-Click Windows Launcher (`start.bat`)

```bat
@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup steps in README.md first.
    pause
    exit /b 1
)
echo Starting GaussianSplat Local...
".venv\Scripts\python.exe" -m app.main %*
```

Inside `app/main.py`, a tiny background timer waits 1 second after Uvicorn binds `127.0.0.1:8000` and calls `webbrowser.open("http://127.0.0.1:8000")` (unless `--no-open` is passed).

---

## 9. Minimalistic Frontend (`web/`)

- **Zero build tools**: Plain `index.html`, `styles.css`, and ES-module JS served by FastAPI's `StaticFiles`.
- **Layout**:
  1. **Header**: App name + live GPU readiness badge (`RTX 4070 • 12 GB VRAM • Ready` or actionable setup warning).
  2. **Left Sidebar (~320px)**:
     - **New Splat Card**: Drag-and-drop video/images, job name, preset pills (`Fast` / `Balanced` / `High`), optional `default` vs `mcmc` toggle, `Generate` button.
     - **Jobs List**: Status badge, job name, splat count, cancel/delete controls.
  3. **Main Canvas**:
     - **Running Job**: 4-stage stepper, live progress bar, metric tiles (`Step`, `Loss`, `Gaussians`, `VRAM`), and collapsible live log tail.
     - **Completed Job**: Full-bleed `gsplat.js` WebGL canvas with floating toolbar (`Reset View`, `Download .splat`, `Download .ply`).

---

## 10. Phased Implementation Roadmap

### Milestone 1 — Project Skeleton, One-Click Launch & System Probe
- Create `requirements.txt`, `start.bat`, `app/main.py`, and `app/api/system.py`.
- Serve a basic `web/index.html` showing detected GPU, VRAM, CUDA status, and installed package health.
- **Verify**: Double-click `start.bat` → browser opens automatically and displays green checkmarks for GPU & libraries.

### Milestone 2 — Upstream Fetcher (`scripts/fetch_upstream.py`)
- Implement `scripts/fetch_upstream.py` to shallow-clone `nerfstudio-project/gsplat` at a pinned tag, copy only `simple_trainer.py`, `utils.py`, `datasets/colmap.py`, `datasets/normalize.py` into `vendor/gsplat_trainer/`, delete the temp clone, and apply the `pycolmap` reader compatibility shim.
- **Verify**: Run `python vendor/gsplat_trainer/simple_trainer.py --help` cleanly with zero missing imports.

### Milestone 3 — Job Store, Chunked Uploads & SSE Pipeline (Mock Mode)
- Implement `app/core/{models,store,queue}.py`, `app/api/{jobs,sse}.py`, and `app/pipeline/stage_mock.py`.
- Build the complete vanilla HTML/CSS/JS upload form, job list, and live SSE progress/log UI.
- **Verify**: Run `start.bat --mock-gpu`, upload a test file, watch all 4 stages stream live, and test job cancellation.

### Milestone 4 — Stages 1 & 2 (OpenCV Frame Extraction + `pycolmap` SfM)
- Implement `app/pipeline/proc.py`, `stage_frames.py`, and `stage_sfm.py`.
- **Verify**: Upload a 15-second phone video and verify `colmap/images/` contains sharp frames and `colmap/sparse/0/` contains registered cameras & 3D points.

### Milestone 5 — Stages 3 & 4 (`gsplat` Training + `.ply` → `.splat` Export)
- Implement `stage_train.py` (subprocess wrapper + progress regex parser) and `stage_export.py` (NumPy `.splat` converter).
- **Verify**: Run an end-to-end `Fast` job (7k steps) on local GPU and verify both `scene.ply` and `scene.splat` are generated.

### Milestone 6 — Embedded `gsplat.js` Viewer & Hardening
- Vendor `web/vendor/gsplat.min.js` and wire `web/js/viewer.js`.
- Add VRAM OOM error detection, startup recovery for interrupted jobs, and unit tests (`pytest`) for `store.py`, `stage_export.py`, and API routes.
- **Verify**: Completed splats render smoothly inside the browser offline with orbit/zoom/reset and `.ply`/`.splat` downloads.
