"""Module 8: Snapshot Capture Manager — raw frame preservation, date-wise storage, and deduplication."""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from vault_monitor.config import SnapshotConfig
from vault_monitor.models.schemas import EventStatus, EventType

logger = logging.getLogger(__name__)


class SnapshotCaptureManager:
    """Captures and organizes untouched original camera frames for confirmed events."""

    def __init__(self, snapshots_root: Path, config: SnapshotConfig | None = None) -> None:
        self.snapshots_root = snapshots_root
        self.config = config or SnapshotConfig()
        self.snapshots_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._captured_keys: set[str] = set()

    def set_snapshots_root(self, new_root: Path) -> None:
        with self._lock:
            self.snapshots_root = Path(new_root)
            self.snapshots_root.mkdir(parents=True, exist_ok=True)

    def update_config(self, config: SnapshotConfig) -> None:
        with self._lock:
            self.config = config

    def capture_confirmed_snapshot(
        self,
        frame: np.ndarray | None,
        camera_id: int,
        camera_name: str,
        track_id: int,
        event_type: EventType,
        event_status: EventStatus,
        timestamp: datetime,
        dedup_key: str,
        rfid_tag_id: str | None = None,
        snapshot_time: datetime | None = None,
    ) -> str | None:
        """Save the original camera frame for a confirmed crossing event; skip uncertain/duplicate events."""
        if event_status != EventStatus.CONFIRMED:
            return None
        if frame is None or frame.size == 0:
            return None
        if (
            event_type in (EventType.OUTSIDE_ARRIVAL, EventType.ENTRY_ATTEMPT, EventType.OUTSIDE_ENTRY, EventType.OUTSIDE_EXIT)
            and not self.config.capture_outside_arrival
        ):
            return None
        if event_type == EventType.VAULT_ENTRY and not self.config.capture_vault_entry:
            return None
        if event_type == EventType.VAULT_EXIT and not self.config.capture_vault_exit:
            return None

        with self._lock:
            if dedup_key in self._captured_keys:
                return None
            self._captured_keys.add(dedup_key)
            if len(self._captured_keys) > 2000:
                self._captured_keys = set(list(self._captured_keys)[-1000:])

        date_folder = timestamp.strftime("%Y-%m-%d")
        cam_folder = self.snapshots_root / date_folder / f"cam_{camera_id}"
        cam_folder.mkdir(parents=True, exist_ok=True)

        ts_slug = timestamp.strftime("%H%M%S_%f")[:-3]
        safe_event = event_type.value.lower().replace(" ", "_")
        filename = f"{ts_slug}_track{track_id}_{safe_event}.png"
        out_path = cam_folder / filename

        # Convert BGR -> RGB and save lossless PNG with embedded metadata while keeping original pixel content
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Timestamp", timestamp.isoformat())
        meta.add_text("FrameTimestamp", (snapshot_time or timestamp).isoformat())
        meta.add_text("CameraID", str(camera_id))
        meta.add_text("CameraName", camera_name)
        meta.add_text("TrackID", str(track_id))
        meta.add_text("EventType", event_type.value)
        if rfid_tag_id:
            meta.add_text("RFIDTagID", rfid_tag_id)
        pil_img.save(out_path, format="PNG", pnginfo=meta, compress_level=1)
        logger.info("Captured snapshot %s", out_path)
        return str(out_path)

    def save_person_reference(
        self,
        crop_bgr: np.ndarray | None,
        camera_id: int,
        person_number: int,
        timestamp: datetime,
        run_id: int | None = None,
    ) -> str | None:
        """Save cropped reference image for a tracked person identity card (kept separate from event snapshots)."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        refs_dir = self.snapshots_root / "person_refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        run_slug = f"run{run_id}" if run_id is not None else "cont"
        ts_slug = timestamp.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = refs_dir / f"{run_slug}_cam{camera_id}_person{person_number:02d}_{ts_slug}.png"
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(out_path, format="PNG", compress_level=1)
        return str(out_path)

    def read_snapshot_metadata(self, path_str: str) -> dict[str, Any]:
        p = Path(path_str)
        if not p.is_file():
            return {}
        try:
            with Image.open(p) as im:
                return dict(im.info)
        except Exception:
            return {}

    def list_snapshot_files(
        self,
        date_str: str | None = None,
        camera_id: int | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not self.snapshots_root.exists():
            return results
        date_dirs = sorted(
            [
                d
                for d in self.snapshots_root.iterdir()
                if d.is_dir() and d.name not in ("person_refs", "identity_assets") and (not date_str or d.name == date_str)
            ],
            reverse=True,
        )
        for d_dir in date_dirs:
            cam_dirs = sorted(d_dir.iterdir())
            for c_dir in cam_dirs:
                if not c_dir.is_dir():
                    continue
                if camera_id is not None and c_dir.name != f"cam_{camera_id}":
                    continue
                for img_file in sorted(c_dir.glob("*.png"), reverse=True):
                    meta = self.read_snapshot_metadata(str(img_file))
                    results.append(
                        {
                            "path": str(img_file),
                            "filename": img_file.name,
                            "date": d_dir.name,
                            "camera_folder": c_dir.name,
                            "metadata": meta,
                        }
                    )
        return results

    def save_identity_assets(
        self,
        event_id: int,
        timestamp: datetime,
        isolated_image: np.ndarray | None,
        mask_crop: np.ndarray | None = None,
        best_frame: np.ndarray | None = None,
        suffix: str = "",
        prefix: str | None = None,
    ) -> dict[str, str | None]:
        """Store isolated person crop, binary mask, and optional best frame outside snapshot gallery folders."""
        date_str = timestamp.strftime("%Y-%m-%d")
        out_dir = self.snapshots_root / "identity_assets" / date_str
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{prefix}{suffix}" if prefix else f"evt_{event_id}{suffix}"

        isolated_path: str | None = None
        mask_path: str | None = None
        best_path: str | None = None

        if isolated_image is not None and isolated_image.size > 0:
            iso_file = out_dir / f"{tag}_isolated.png"
            if cv2.imwrite(str(iso_file), isolated_image):
                isolated_path = str(iso_file)

        if mask_crop is not None and mask_crop.size > 0:
            mask_file = out_dir / f"{tag}_mask.png"
            if cv2.imwrite(str(mask_file), mask_crop):
                mask_path = str(mask_file)

        if best_frame is not None and best_frame.size > 0:
            best_file = out_dir / f"{tag}_best.png"
            if cv2.imwrite(str(best_file), best_frame):
                best_path = str(best_file)

        return {
            "isolated_image_path": isolated_path,
            "mask_path": mask_path,
            "best_snapshot_path": best_path,
        }
