"""Confirmed evidence must survive failed or missing appearance observations."""

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from test_occupancy_and_alerts import _make_coord
from vault_monitor.ai.segmentation import build_isolated_from_mask
from vault_monitor.events.snapshot_manager import SnapshotCaptureManager
from vault_monitor.models.schemas import (
    CrossingDirection, CrossingResult, CrossingState, EventStatus, EventType, TrackedPerson,
)


def test_raw_snapshot_write_failure_is_retryable(tmp_path, monkeypatch):
    manager = SnapshotCaptureManager(tmp_path)
    frame = np.full((70, 80, 3), (6, 123, 214), np.uint8)
    args = (frame, 2, "Vault", 4, EventType.VAULT_EXIT, EventStatus.CONFIRMED,
            datetime(2026, 12, 22), "crossing")

    def fail_save(self, fp, **kwargs):
        fp.write(b"partial PNG")
        raise OSError("storage full")

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", fail_save)
        with pytest.raises(OSError, match="storage full"):
            manager.capture_confirmed_snapshot(*args)
    assert not any(p.is_file() for p in tmp_path.rglob("*"))
    saved = manager.capture_confirmed_snapshot(*args)
    assert np.array_equal(cv2.imread(saved), frame)
    assert manager.capture_confirmed_snapshot(*args) is None


def test_asset_failure_preserves_other_files(tmp_path, monkeypatch):
    manager = SnapshotCaptureManager(tmp_path)
    image = np.full((60, 80, 3), 137, np.uint8)
    write = cv2.imwrite

    def fail_mask(path, pixels):
        if path.endswith("_mask.png"):
            raise cv2.error("mask encoder failed")
        return write(path, pixels)

    monkeypatch.setattr(cv2, "imwrite", fail_mask)
    assets = manager.save_identity_assets(12, datetime(2026, 12, 22), image, image[:, :, 0], image)
    assert assets["mask_path"] is None
    assert Path(assets["isolated_image_path"]).is_file()
    assert Path(assets["best_snapshot_path"]).is_file()


@pytest.mark.parametrize("kind", [EventType.VAULT_ENTRY, EventType.VAULT_EXIT])
@pytest.mark.parametrize("visible", [True, False])
def test_missing_passage_frame_and_failed_identity(tmp_path, monkeypatch, kind, visible):
    coord = _make_coord(tmp_path)
    coord.enable_cross_camera_identity()
    worker = coord.workers[2]
    service = coord.person_reid
    time = datetime(2026, 12, 22, 15, 0, 0)
    person = TrackedPerson(2, 13 if visible else 98, (10, 20, 80, 160), .94)
    entering = kind == EventType.VAULT_ENTRY
    event = CrossingResult(
        2, 13, kind, EventStatus.CONFIRMED,
        CrossingDirection.ENTRY if entering else CrossingDirection.EXIT,
        .94, True, "confirmed", CrossingState.INSIDE if entering else CrossingState.OUTSIDE,
        time, (11, 10, 85, 159), snapshot_time=time - timedelta(seconds=1),
    )
    worker.detector = SimpleNamespace(detect=lambda frame: [])
    monkeypatch.setattr(worker.tracker_engine, "update", lambda *args: [person])
    monkeypatch.setattr(worker.inside_line_engine, "process_frame", lambda **kwargs: ([person], [event]))

    def fail_observation(*args, **kwargs):
        person.identity_label, person.identity_score = "Person 3", .99
        service.verified_samples[2] = {13: (3, .99, None)}
        service._track_person_map[(2, 13)] = 3, "Person 3", .99, 1.
        raise RuntimeError("identity unavailable")

    monkeypatch.setattr(service, "observe_frame", fail_observation)
    monkeypatch.setattr(service.segmentation_engine, "segment_person",
                        lambda image, box, **kwargs: build_isolated_from_mask(image, box, None))
    service.encoder = lambda crop: None
    # Optional media storage is unavailable. The raw event folder remains writable.
    (coord.snapshot_manager.snapshots_root / "identity_assets").touch()
    frame = np.full((180, 130, 3), (4, 58, 190), np.uint8)
    try:
        worker.process_single_frame(frame, "Vault", time, 10.)
        assert person.identity_label == "Unknown" and person.identity_score is None
        assert service.get_person_for_track(2, 13) is None
        saved, = coord.db.list_events()
        assert saved.event_type == kind
        if visible:
            assert event.snapshot_bbox == person.bbox
            assert np.array_equal(cv2.imread(saved.snapshot_path), frame)
            metadata = coord.snapshot_manager.read_snapshot_metadata(saved.snapshot_path)
            assert metadata["FrameTimestamp"] == time.isoformat()
        else:
            assert saved.snapshot_path is None
            assert not coord.db.list_snapshots()
    finally:
        service.cross_camera.db.close()
