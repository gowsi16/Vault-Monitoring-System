"""Tests for automatic date-wise raw snapshot capture and modular RFID integration."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from vault_monitor.database.manager import DatabaseManager
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.events.rfid_manager import RFIDIntegrationManager
from vault_monitor.events.snapshot_manager import SnapshotCaptureManager
from vault_monitor.models.schemas import (
    AlertCategory,
    EventStatus,
    EventType,
    RFIDCardIn,
    RFIDScanIn,
    RFIDVerificationStatus,
)
from vault_monitor.security import CredentialCipher


def test_snapshot_capture_raw_frame_metadata_and_dedup(tmp_path) -> None:
    snap_mgr = SnapshotCaptureManager(tmp_path / "snapshots")
    raw_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    ts = datetime(2026, 12, 18, 11, 45, 0)

    # Uncertain events must never save a snapshot
    assert (
        snap_mgr.capture_confirmed_snapshot(
            frame=raw_frame,
            camera_id=2,
            camera_name="Vault Cam",
            track_id=5,
            event_type=EventType.UNCERTAIN_CROSSING,
            event_status=EventStatus.UNCERTAIN,
            timestamp=ts,
            dedup_key="uncertain_1",
        )
        is None
    )

    saved_path = snap_mgr.capture_confirmed_snapshot(
        frame=raw_frame,
        camera_id=2,
        camera_name="Inside Vault Room",
        track_id=5,
        event_type=EventType.VAULT_ENTRY,
        event_status=EventStatus.CONFIRMED,
        timestamp=ts,
        dedup_key="c2_t5_entry_1",
        rfid_tag_id="RFID-1001",
    )
    assert saved_path is not None
    p = Path(saved_path)
    assert p.is_file()
    assert "2026-12-18" in str(p)
    assert "cam_2" in str(p)

    meta = snap_mgr.read_snapshot_metadata(saved_path)
    assert meta["CameraName"] == "Inside Vault Room"
    assert meta["TrackID"] == "5"
    assert meta["EventType"] == "VAULT ENTRY"

    # Duplicate key returns None
    dup = snap_mgr.capture_confirmed_snapshot(
        frame=raw_frame,
        camera_id=2,
        camera_name="Inside Vault Room",
        track_id=5,
        event_type=EventType.VAULT_ENTRY,
        event_status=EventStatus.CONFIRMED,
        timestamp=ts,
        dedup_key="c2_t5_entry_1",
    )
    assert dup is None


def test_rfid_verification_missing_mismatch_and_unauthorized(tmp_path) -> None:
    cipher = CredentialCipher(key_path=tmp_path / ".key")
    db = DatabaseManager(db_path=tmp_path / "vault.db", cipher=cipher)
    alerts = AlertManager(db)
    rfid = RFIDIntegrationManager(db, alerts, mode="demo", match_window_seconds=10)
    rfid.upsert_card(
        RFIDCardIn(tag_id="TAG-AUTH", employee_id="E10", employee_name="Priya", authorized=True)
    )

    # 1. RFID tapped first, camera entry occurs 2s later -> VERIFIED
    t0 = datetime.utcnow()
    rfid.register_rfid_scan(RFIDScanIn(tag_id="TAG-AUTH", direction="ENTRY", timestamp=t0))
    ev1 = db.create_event(
        camera_id=2,
        camera_name="Vault Cam",
        track_id=1,
        event_type=EventType.VAULT_ENTRY,
        event_status=EventStatus.CONFIRMED,
        timestamp=t0,
        detection_confidence=0.95,
        full_body_validated=True,
    )
    assert ev1 is not None
    status1 = rfid.correlate_camera_event(ev1)
    assert status1 == RFIDVerificationStatus.VERIFIED

    # 2. Camera entry occurs with NO RFID -> timeout triggers MISSING_RFID alert
    ev2 = db.create_event(
        camera_id=2,
        camera_name="Vault Cam",
        track_id=2,
        event_type=EventType.VAULT_ENTRY,
        event_status=EventStatus.CONFIRMED,
        timestamp=t0,
        detection_confidence=0.90,
        full_body_validated=True,
    )
    assert ev2 is not None
    assert rfid.correlate_camera_event(ev2) == RFIDVerificationStatus.PENDING
    flagged = rfid.check_pending_timeouts(now_mono=1e12)  # far future monotonic time
    assert ev2.id in flagged
    assert db.get_event(ev2.id).rfid_verification_status == RFIDVerificationStatus.MISSING_RFID
    assert any(a.category == AlertCategory.MISSING_RFID for a in alerts.list_alerts())

    # 3. Direction mismatch: camera sees VAULT_ENTRY while RFID scans EXIT
    rfid.register_rfid_scan(RFIDScanIn(tag_id="TAG-AUTH", direction="EXIT", timestamp=t0))
    ev3 = db.create_event(
        camera_id=2,
        camera_name="Vault Cam",
        track_id=3,
        event_type=EventType.VAULT_ENTRY,
        event_status=EventStatus.CONFIRMED,
        timestamp=t0,
        detection_confidence=0.90,
        full_body_validated=True,
    )
    assert ev3 is not None
    assert rfid.correlate_camera_event(ev3) == RFIDVerificationStatus.MISMATCH
    assert any(a.category == AlertCategory.RFID_MISMATCH for a in alerts.list_alerts())

    # 4. Unknown / unauthorized tag
    rfid.register_rfid_scan(RFIDScanIn(tag_id="TAG-ROGUE", direction="ENTRY", timestamp=t0))
    assert any(a.category == AlertCategory.UNAUTHORIZED_ACCESS for a in alerts.list_alerts())
