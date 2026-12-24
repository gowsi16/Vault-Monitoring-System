"""Module 8: Snapshot Capture Manager — raw frame preservation, date-wise storage, and deduplication."""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from vault_monitor.config import SnapshotConfig
from vault_monitor.models.schemas import EventStatus, EventType

logger = logging.getLogger(__name__)


class SnapshotCaptureManager:
    """Captures and organizes untouched original camera frames for confirmed events."""

    def __init__(
        self,
        snapshots_root: Path,
        config: SnapshotConfig | None = None,
        is_capture_enabled: Callable[[], bool] | None = None,
    ) -> None:
        self.snapshots_root = snapshots_root
        self.config = config or SnapshotConfig()
        self.is_capture_enabled = is_capture_enabled
        self.snapshots_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._captured_keys: dict[str, None] = {}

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
        global_person_id: int | None = None,
        detection_confidence: float | None = None,
        session_id: int | str | None = None,
    ) -> str | None:
        """Save the original camera frame for a confirmed crossing event; skip uncertain/duplicate events."""
        if self.is_capture_enabled is not None and not self.is_capture_enabled():
            return None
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

        # Person-scoped session layout prevents tracker-ID collisions and makes
        # entry/exit evidence belong to the same global identity.
        if global_person_id is not None and event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT,
                                                            EventType.OUTSIDE_ENTRY, EventType.OUTSIDE_EXIT):
            session_slug = f"Session_{session_id}" if session_id is not None else f"Session_{timestamp.strftime('%Y%m%d_%H%M%S')}"
            cam_folder = (self.snapshots_root / session_slug / f"Person_{int(global_person_id)}"
                          / ("Entry" if event_type in (EventType.VAULT_ENTRY, EventType.OUTSIDE_ENTRY) else "Exit"))
        else:
            date_folder = timestamp.strftime("%Y-%m-%d")
            cam_folder = self.snapshots_root / date_folder / f"cam_{camera_id}"
        cam_folder.mkdir(parents=True, exist_ok=True)

        ts_slug = timestamp.strftime("%H%M%S_%f")[:-3]
        safe_event = event_type.value.lower().replace(" ", "_")
        filename = f"{ts_slug}_track{track_id}_{safe_event}.png"
        out_path = cam_folder / filename

        # Convert BGR -> RGB and save lossless PNG with embedded metadata while keeping original pixel content
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        except cv2.error as exc:
            raise ValueError("Invalid BGR snapshot frame") from exc
        pil_img = Image.fromarray(rgb)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Timestamp", timestamp.isoformat())
        meta.add_text("FrameTimestamp", (snapshot_time or timestamp).isoformat())
        meta.add_text("CameraID", str(camera_id))
        meta.add_text("CameraName", camera_name)
        meta.add_text("TrackID", str(track_id))
        meta.add_text("EventType", event_type.value)
        if global_person_id is not None:
            meta.add_text("GlobalPersonID", str(int(global_person_id)))
        if detection_confidence is not None:
            meta.add_text("DetectionConfidence", f"{float(detection_confidence):.4f}")
        if rfid_tag_id:
            meta.add_text("RFIDTagID", rfid_tag_id)
        # Publish only a complete PNG. Reserve the key only after the rename succeeds,
        # so storage failures can be retried without suppressing the event.
        temp_path = None
        try:
            with NamedTemporaryFile(dir=cam_folder, suffix=".tmp", delete=False) as pending:
                temp_path = Path(pending.name)
                pil_img.save(pending, format="PNG", pnginfo=meta, compress_level=1)
            with self._lock:
                if dedup_key in self._captured_keys:
                    return None
                temp_path.replace(out_path)
                temp_path = None
                self._captured_keys[dedup_key] = None
                if len(self._captured_keys) > 2000:
                    self._captured_keys = dict.fromkeys(list(self._captured_keys)[-1000:])
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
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
        if self.is_capture_enabled is not None and not self.is_capture_enabled():
            return None
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        refs_dir = self.snapshots_root / "person_refs"
        run_slug = f"run{run_id}" if run_id is not None else "cont"
        ts_slug = timestamp.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = refs_dir / f"{run_slug}_cam{camera_id}_person{person_number:02d}_{ts_slug}.png"
        try:
            refs_dir.mkdir(parents=True, exist_ok=True)
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            Image.fromarray(rgb).save(out_path, format="PNG", compress_level=1)
        except (OSError, ValueError, cv2.error):
            logger.exception("Cannot write person reference %s", out_path)
            return None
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
                # Session/Person/Entry|Exit layout used by global-ID events.
                if c_dir.name.startswith("Person_"):
                    event_dirs = [p for p in c_dir.iterdir() if p.is_dir()]
                    for event_dir in event_dirs:
                        for img_file in sorted(event_dir.glob("*.png"), reverse=True):
                            meta = self.read_snapshot_metadata(str(img_file))
                            if camera_id is not None and meta.get("CameraID") != str(camera_id):
                                continue
                            results.append({"path": str(img_file), "filename": img_file.name,
                                            "date": d_dir.name, "camera_folder": event_dir.name,
                                            "metadata": meta})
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
        if self.is_capture_enabled is not None and not self.is_capture_enabled():
            return {"isolated_image_path": None, "mask_path": None, "best_snapshot_path": None}
        date_str = timestamp.strftime("%Y-%m-%d")
        out_dir = self.snapshots_root / "identity_assets" / date_str
        tag = f"{prefix}{suffix}" if prefix else f"evt_{event_id}{suffix}"
        paths: dict[str, str | None] = {"isolated_image_path": None, "mask_path": None, "best_snapshot_path": None}
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.exception("Cannot create identity assets directory %s", out_dir)
            return paths
        for key, name, image in (
            ("isolated_image_path", "isolated", isolated_image),
            ("mask_path", "mask", mask_crop),
            ("best_snapshot_path", "best", best_frame),
        ):
            if image is None or image.size == 0:
                continue
            path = str(out_dir / f"{tag}_{name}.png")
            try:
                if cv2.imwrite(path, image):
                    paths[key] = path
                else:
                    logger.error("Cannot write identity asset %s", path)
            except (OSError, ValueError, cv2.error):
                logger.exception("Cannot write identity asset %s", path)
        return paths
