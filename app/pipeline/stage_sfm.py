"""Stage 2: Sparse Structure-from-Motion (SfM) using pycolmap in a child process.

Invoked as:
    python -m app.pipeline.stage_sfm <job_dir> <input_type>
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def run_sfm_cli(job_dir: Path, input_type: str) -> int:
    import pycolmap

    colmap_dir = job_dir / "colmap"
    images_dir = colmap_dir / "images"
    db_path = colmap_dir / "database.db"
    sparse_dir = colmap_dir / "sparse"

    if not images_dir.is_dir():
        print(f"[sfm] ERROR: images directory not found: {images_dir}", flush=True)
        return 1

    image_files = [p for p in images_dir.iterdir() if p.is_file()]
    total_images = len(image_files)
    if total_images < 2:
        print(f"[sfm] ERROR: need at least 2 images, found {total_images}", flush=True)
        return 1

    # Reset stale COLMAP outputs
    if db_path.exists():
        db_path.unlink()
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir, ignore_errors=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    print(f"[sfm] Starting pycolmap SfM on {total_images} images (input_type={input_type})", flush=True)
    print("SFM_PROGRESS:0.10", flush=True)

    camera_mode = (
        pycolmap.CameraMode.SINGLE if input_type == "video" else pycolmap.CameraMode.AUTO
    )
    print(f"[sfm] Extracting SIFT features (camera_mode={camera_mode})...", flush=True)
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(images_dir),
        camera_mode=camera_mode,
    )
    print("SFM_PROGRESS:0.40", flush=True)

    if input_type == "video":
        print("[sfm] Running sequential feature matching...", flush=True)
        pycolmap.match_sequential(database_path=str(db_path))
    else:
        print("[sfm] Running exhaustive feature matching...", flush=True)
        pycolmap.match_exhaustive(database_path=str(db_path))
    print("SFM_PROGRESS:0.65", flush=True)

    print("[sfm] Running incremental sparse mapping...", flush=True)
    reconstructions = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(images_dir),
        output_path=str(sparse_dir),
    )

    if not reconstructions:
        print(
            "[sfm] ERROR: COLMAP could not reconstruct any camera poses. "
            "Try capturing slower movement with sharper focus and more overlap.",
            flush=True,
        )
        return 2

    # Select the reconstruction with the most registered images
    best_id, best_rec = max(
        reconstructions.items(),
        key=lambda item: item[1].num_reg_images(),
    )
    reg_images = int(best_rec.num_reg_images())
    num_points = int(best_rec.num_points3D())

    # Write chosen reconstruction cleanly to colmap/sparse/0/
    target_dir = sparse_dir / "0"
    if best_id != 0 or not target_dir.is_dir():
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        best_rec.write(str(target_dir))

    reg_ratio = reg_images / float(total_images)
    print(
        f"[sfm] Registered {reg_images}/{total_images} images ({reg_ratio * 100:.1f}%) "
        f"with {num_points:,} sparse 3D points.",
        flush=True,
    )

    summary = {
        "registered_images": reg_images,
        "total_images": total_images,
        "sparse_points": num_points,
    }
    print(f"SFM_SUMMARY:{json.dumps(summary)}", flush=True)

    if reg_ratio < 0.50:
        print(
            f"[sfm] ERROR: Only {reg_images}/{total_images} frames ({reg_ratio * 100:.0f}%) "
            "registered (minimum 50% required). Please recapture with more overlap and less blur.",
            flush=True,
        )
        return 3

    print("SFM_PROGRESS:1.00", flush=True)
    return 0


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python -m app.pipeline.stage_sfm <job_dir> <input_type>", file=sys.stderr)
        sys.exit(1)
    job_dir = Path(sys.argv[1])
    input_type = sys.argv[2]
    sys.exit(run_sfm_cli(job_dir, input_type))


if __name__ == "__main__":
    main()
