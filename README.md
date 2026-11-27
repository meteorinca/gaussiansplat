# GaussianSplat Local

A minimalistic, one-click local web application for generating and viewing **3D Gaussian Splats** on your local NVIDIA GPU.

Built with **Python + FastAPI** (single backend language), **Vanilla HTML / CSS / JS** (zero Node.js build step), and battle-tested open-source 3DGS components cloned and pruned to only what is needed—so you don't reinvent the wheel.

---

## Why This Stack?

- **One Backend Language (Python + FastAPI)**: Handles the web server, file uploads, single-GPU job queue, live SSE progress, preprocessing, and training orchestration in one place.
- **One-Click Windows Launch (`start.bat`)**: Double-click `start.bat` to activate the environment, start the local server, and auto-open the web UI in your browser—no terminal commands needed after setup.
- **Zero Reinvention**: Uses proven open-source projects under the hood instead of writing 3DGS math or WebGL shaders from scratch:
  - **Training**: [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) (Apache-2.0, prebuilt Windows CUDA wheels, up to 4× lower VRAM than original INRIA code) + its pruned `simple_trainer.py`.
  - **Camera Poses (SfM)**: [`colmap/colmap` via `pycolmap`](https://github.com/colmap/colmap) (`pip install pycolmap`—no manual COLMAP install or `PATH` wrangling required).
  - **Frame Extraction**: `opencv-python-headless` (with automatic blur rejection—no manual FFmpeg install required).
  - **3D Browser Viewer**: [`huggingface/gsplat.js`](https://github.com/huggingface/gsplat.js) (lightweight, offline-ready WebGL splat renderer).
- **Minimalistic Frontend**: Plain HTML, CSS, and ES-module JavaScript served directly by FastAPI.

---

## Features

- **Drag-and-Drop Ingest**: Upload a short video (`.mp4`, `.mov`) or a batch of overlapping photos (`.jpg`, `.png`).
- **Automated 4-Stage Local Pipeline**:
  1. **Frame Extraction & Blur Filtering** (`OpenCV`): Extracts sharp frames and resizes to target resolution.
  2. **Camera Pose Estimation** (`pycolmap`): Computes camera intrinsics, extrinsics, and sparse 3D point cloud.
  3. **3D Gaussian Splatting Training** (`gsplat` `simple_trainer.py`): Trains Gaussians on your local NVIDIA CUDA GPU (`default` or `mcmc` strategy).
  4. **Fast Browser Export** (`NumPy`): Exports standard `.ply` and converts it to a compact `.splat` file (5–8× smaller) for instant browser viewing.
- **Live Job Monitor**: Real-time stage progress, training iteration/loss/splat-count metrics, and live log streaming via Server-Sent Events (SSE).
- **Interactive 3D Viewer**: Orbit, pan, zoom, reset camera, and download `.ply` or `.splat` directly from the browser.
- **Safe GPU Queue**: Runs one GPU training job at a time to prevent VRAM out-of-memory crashes, with clean Windows process-tree cancellation.

---

## Architecture Overview

```text
+-------------------------------------------------------------------+
|                 start.bat -> FastAPI (Python)                     |
|  - Serves Vanilla HTML / CSS / JS UI (http://127.0.0.1:8000)      |
|  - REST API + SSE Live Progress & Log Streaming                   |
|  - Single-GPU Serialized Job Queue & Process-Tree Cancellation    |
|  - Atomic job.json Persistence (No Database Needed)               |
+------------------+--------------------------------+---------------+
                   | HTTP / SSE                     | Pipeline Stages
                   v                                v
+----------------------------------+  +-----------------------------+
|        Browser Frontend          |  |     Local GPU Pipeline      |
|  - Upload & Preset Controls      |  |  1. OpenCV (sharp frames)   |
|  - Live Metrics & Log Tail       |  |  2. pycolmap (SfM poses)    |
|  - gsplat.js WebGL 3D Viewer     |  |  3. gsplat simple_trainer   |
|                                  |  |  4. NumPy (.ply -> .splat)  |
+----------------------------------+  +-----------------------------+
```

---

## Requirements

### Hardware
- **OS**: Windows 10 / 11 (64-bit) *(Linux also supported)*
- **GPU**: NVIDIA GPU with CUDA Compute Capability 7.0+ (RTX 20-series or newer recommended)
- **VRAM**: 8 GB minimum (12 GB+ recommended for High preset)

### Software Prerequisites
- **Python** `3.10` (64-bit) *(required for `gsplat`'s prebuilt `cp310` Windows wheels)*
- **NVIDIA GPU Driver** supporting CUDA 12.x (check with `nvidia-smi`)
- **Git** (for cloning upstream `gsplat` trainer scripts during setup)

> **No Visual Studio C++ compiler needed** when using `gsplat`'s prebuilt Windows wheels. No Node.js, Docker, FFmpeg, or external COLMAP installation required.

---

## Quick Start (Windows)

### 1. Clone This Repository
```powershell
git clone https://github.com/your-org/gaussiansplat.git
cd gaussiansplat
```

### 2. Run One-Time Setup

#### Option A: Automatic Setup & Repair Script (Recommended)
Run the included PowerShell script—it checks your Python 3.10 install, `.venv`, PyTorch CUDA `2.4.1+cu124`, prebuilt `gsplat` wheel, app dependencies, and upstream trainer/viewer files, and fixes or installs anything missing:

```powershell
.\setup.ps1
```

*(Use `.\setup.ps1 -CheckOnly` to inspect your environment without installing anything, or `.\setup.ps1 -ForceRecreateVenv` to rebuild `.venv` from scratch.)*

#### Option B: Manual Setup
Create the virtual environment with Python 3.10 and install PyTorch (CUDA), prebuilt `gsplat`, `pycolmap`, and FastAPI:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Install PyTorch with CUDA 12.4 (must match the gsplat wheel below)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

# 2. Install gsplat from its official prebuilt Windows wheel index (no C++ build needed)
pip install ninja "numpy>=1.26.0,<2.0" jaxtyping rich
pip install gsplat --index-url https://docs.gsplat.studio/whl/pt24cu124

# 3. Install app + pipeline dependencies (FastAPI, pycolmap, OpenCV, plyfile)
pip install -r requirements.txt

# 4. Fetch & prune ONLY the needed upstream trainer files from nerfstudio-project/gsplat
python scripts/fetch_upstream.py
```

### 3. One-Click Launch
Double-click **`start.bat`** (or run `.\start.bat` in PowerShell).

It automatically starts FastAPI on `http://127.0.0.1:8000` and opens your default browser.

> **Testing without a GPU?** Run `.\start.bat --mock-gpu` to test the full web UI, upload flow, SSE progress stream, and 3D viewer using a simulated pipeline.

---

## Quality Presets

| Preset | Training Steps | Image Scale (`data_factor`) | Target Frames | Typical Time (RTX 4070) |
| :--- | :---: | :---: | :---: | :---: |
| **Fast** | `7,000` | `2` (~1000 px) | `80` | ~2–4 min |
| **Balanced** | `15,000` | `1` (cap 1600 px) | `120` | ~5–10 min |
| **High** | `30,000` | `1` (cap 2048 px) | `180` | ~12–25 min |

### Capture Tips for Clean Splats
- Walk slowly around your subject with steady lighting and minimal motion blur.
- Aim for **60–150 overlapping views** from multiple heights and angles.
- Avoid mirrors, glass, moving people/pets, and auto-exposure shifts.

---

## Project Layout

```text
gaussiansplat/
├── setup.ps1                  # Environment checker + automatic setup/repair script
├── start.bat                  # One-click Windows launcher (opens browser)
├── requirements.txt           # FastAPI, pycolmap, OpenCV, plyfile, etc.
├── scripts/
│   └── fetch_upstream.py      # Clones gsplat & keeps ONLY the trainer files needed
├── app/
│   ├── main.py                # FastAPI entrypoint, static UI mount, browser open
│   ├── api/                   # REST endpoints, chunked uploads, SSE stream
│   ├── core/                  # GPU/CUDA check, job models, JSON store, GPU queue
│   └── pipeline/              # Frame extract, pycolmap SfM, gsplat runner, .splat export
├── vendor/
│   └── gsplat_trainer/        # Pruned files from nerfstudio-project/gsplat/examples
├── web/                       # Vanilla HTML / CSS / JS frontend + vendored gsplat.js
├── data/                      # Runtime job uploads, COLMAP workspaces, outputs (gitignored)
├── IMPLEMENTATION.md          # Deep technical plan, upstream audit & build roadmap
└── README.md
```

---

## Troubleshooting

- **"CUDA not available" in UI**: Verify `nvidia-smi` works and confirm you installed the CUDA build of PyTorch (`cu124`), not the default CPU-only PyTorch wheel.
- **`gsplat` wheel install fails**: Ensure your Python version (`3.10`), PyTorch version (`2.4.x`), and wheel index (`pt24cu124`) match exactly, or run `.\setup.ps1` to fix automatically. See [IMPLEMENTATION.md](./IMPLEMENTATION.md) for the compatibility matrix.
- **Out of VRAM during training**: Switch to **Fast**, reduce max resolution, or close GPU-heavy apps (games, local LLMs, Chrome hardware acceleration).
- **Camera pose estimation (`pycolmap`) fails**: Ensure your capture has enough overlap, sharp focus, and textured surfaces.

---

## Documentation

See [IMPLEMENTATION.md](./IMPLEMENTATION.md) for the full upstream repo audit (what we clone vs. discard), API & SSE schemas, pipeline internals, and phased build roadmap.

## License

MIT *(Upstream vendored components retain their respective Apache-2.0 / MIT / BSD licenses.)*
