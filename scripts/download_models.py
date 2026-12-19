"""Utility script to pre-download Ultralytics YOLO detection and pose models into models/."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import vault_monitor  # noqa: F401, E402  # Ensures safe YOLO_CONFIG_DIR before importing ultralytics
from ultralytics import YOLO  # noqa: E402


def download_models(model_names: list[str], target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in model_names:
        dest = target_dir / Path(name).name
        if dest.is_file():
            print(f"[OK] Already exists: {dest}")
            continue
        print(f"[Downloading] {name} -> {dest}")
        model = YOLO(name)
        src = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else Path(name)
        if src.is_file() and src.resolve() != dest.resolve():
            shutil.move(str(src), str(dest))
        print(f"[OK] Saved: {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download pre-trained YOLO models locally")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolo11n.pt", "yolo11n-pose.pt"],
        help="Model filenames to download (e.g. yolo11n.pt yolo11n-pose.pt yolov8n.pt yolov8n-pose.pt)",
    )
    args = parser.parse_args()
    models_root = Path(__file__).resolve().parent.parent / "models"
    download_models(args.models, models_root)
