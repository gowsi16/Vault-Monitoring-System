"""Tests for multi-person vault sessions, stay duration, incomplete flagging, and independent camera controls."""

from __future__ import annotations

import time
from datetime import datetime, timedelta

import numpy as np

from vault_monitor.ai.tracker import PersonTrackingEngine
from vault_monitor.config import AlertThresholds, RuntimeConfig
from vault_monitor.models.schemas import (
    AlertCategory,
    CameraConfigIn,
    CameraRole,
    ConnectionStatus,
    CrossingDirection,
    CrossingResult,
    CrossingState,
    EventStatus,
    EventType,
    PersonDetection,
    SessionStatus,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator


def _make_coord(tmp_path) -> VaultSystemCoordinator:
    cfg = RuntimeConfig()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.alerts = AlertThresholds(
        extended_stay_seconds=30,
        tracking_interruption_seconds=2.0,
        multi_person_window_seconds=3.0,
    )
    return VaultSystemCoordinator(config=cfg)


def test_per_camera_tracking_ids_are_isolated_for_bytetrack_and_botsort() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for t_type in ("bytetrack", "botsort"):
        engine = PersonTrackingEngine(tracker_type=t_type, frame_rate=15, track_buffer=40)
        det1 = [PersonDetection(bbox=(100, 100, 180, 340), confidence=0.9)]
        det2 = [PersonDetection(bbox=(300, 120, 380, 360), confidence=0.9)]
        t_cam1 = engine.update(1, det1, frame)
        t_cam2 = engine.update(2, det2, frame)
        assert len(t_cam1) == 1 and len(t_cam2) == 1
        assert t_cam1[0].camera_id == 1 and t_cam2[0].camera_id == 2
        assert engine.get_tracker(1) is not engine.get_tracker(2)


def test_multi_person_sessions_stay_duration_and_extended_stay(tmp_path) -> None:
    coord = _make_coord(tmp_path)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    t0 = datetime.utcnow() - timedelta(seconds=120)

    # Person A (track 10) & Person B (track 11) enter simultaneously
    for tid, dt_entry in ((10, t0), (11, datetime.utcnow())):
        coord.event_manager.handle_crossing(
            "Inside Vault",
            CrossingResult(
                camera_id=2,
                track_id=tid,
                event_type=EventType.VAULT_ENTRY,
                event_status=EventStatus.CONFIRMED,
                direction=CrossingDirection.ENTRY,
                confidence=0.95,
                full_body_validated=True,
                validation_reason="entry_line",
                state=CrossingState.EVENT_REGISTERED,
                timestamp=dt_entry,
                bbox=(400, 150, 500, 500),
                frame_snapshot=frame,
            ),
        )
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 2
    assert any(a.category == AlertCategory.MULTIPLE_ENTRY for a in coord.alert_manager.list_alerts())

    # Extended stay check flags track 10 (>30s)
    coord.occupancy_engine.check_periodic_rules(now_dt=datetime.utcnow(), now_mono=10.0)
    assert any(a.category == AlertCategory.EXTENDED_STAY for a in coord.alert_manager.list_alerts())

    # Person A (track 10) exits at t0 + 90s while Person B (track 11) remains inside
    coord.event_manager.handle_crossing(
        "Inside Vault",
        CrossingResult(
            camera_id=2,
            track_id=10,
            event_type=EventType.VAULT_EXIT,
            event_status=EventStatus.CONFIRMED,
            direction=CrossingDirection.EXIT,
            confidence=0.94,
            full_body_validated=True,
            validation_reason="exit_line",
            state=CrossingState.EXIT_EVENT_REGISTERED,
            timestamp=t0 + timedelta(seconds=90),
            bbox=(400, 150, 500, 500),
            frame_snapshot=frame,
        ),
    )
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 1
    exited = coord.db.list_sessions(status=SessionStatus.EXITED.value)
    still_inside = coord.db.list_sessions(status=SessionStatus.INSIDE.value)
    assert len(exited) == 1 and exited[0].track_id == 10 and exited[0].duration_seconds == 90.0
    assert len(still_inside) == 1 and still_inside[0].track_id == 11


def test_incomplete_session_when_person_vanishes_and_independent_connect_disconnect(tmp_path) -> None:
    coord = _make_coord(tmp_path)

    # Independent camera connect/disconnect: Cam 1 fails while Cam 2 streams, then Cam 2 disconnects cleanly
    coord.camera_manager.save_and_apply_camera(
        CameraConfigIn(
            id=1,
            name="Cam 1 Broken",
            role=CameraRole.OUTSIDE_ROOM,
            rtsp_url="rtsp://127.0.0.1:59999/nope",
            connection_timeout_sec=1.0,
        )
    )
    coord.camera_manager.save_and_apply_camera(
        CameraConfigIn(
            id=2,
            name="Cam 2 Live",
            role=CameraRole.VAULT_ROOM,
            rtsp_url="sim://vault",
            fps=10,
        )
    )
    deadline = time.monotonic() + 4.0
    pkt2 = None
    while time.monotonic() < deadline:
        pkt2 = coord.camera_manager.get_latest_frame(2)
        if pkt2 is not None:
            break
        time.sleep(0.1)
    assert pkt2 is not None

    st2 = coord.camera_manager.disconnect_camera(2)
    assert st2 is not None and st2.connection_status == ConnectionStatus.DISCONNECTED
    coord.camera_manager.stop_all()

    # Person enters vault (track 22), then disappears from Camera 2 without crossing EXIT LINE -> INCOMPLETE!
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    ev = coord.event_manager.handle_crossing(
        "Inside Vault",
        CrossingResult(
            camera_id=2,
            track_id=22,
            event_type=EventType.VAULT_ENTRY,
            event_status=EventStatus.CONFIRMED,
            direction=CrossingDirection.ENTRY,
            confidence=0.95,
            full_body_validated=True,
            validation_reason="entry_line",
            state=CrossingState.EVENT_REGISTERED,
            timestamp=datetime.utcnow(),
            bbox=(400, 150, 500, 500),
            frame_snapshot=frame,
        ),
    )
    assert ev is not None
    now_m = time.monotonic()
    coord.occupancy_engine.update_live_tracks(2, [], now_mono=now_m)
    coord.occupancy_engine.check_periodic_rules(now_dt=datetime.utcnow(), now_mono=now_m + 10.0)

    # Inside count must NOT silently reset; session is flagged INCOMPLETE
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 1
    incomp = coord.db.list_sessions(status=SessionStatus.INCOMPLETE.value)
    assert len(incomp) == 1
    assert any(a.category == AlertCategory.INCOMPLETE_SESSION for a in coord.alert_manager.list_alerts())


def test_separate_start_stop_monitoring_sessions_never_merge(tmp_path) -> None:
    from vault_monitor.models.schemas import PersonDetection, PolygonPoint, ROIConfigSchema, VirtualLineSchema
    from vault_monitor.pipeline.coordinator import VaultSystemCoordinator

    cfg = RuntimeConfig()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.require_manual_session = True
    cfg.crossing.line_deadband_px = 8.0
    cfg.crossing.duplicate_prevention_seconds = 0.5

    class _Det:
        def __init__(self, seq):
            self.seq = seq
            self.idx = 0

        def detect(self, _f):
            bxs = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            return [PersonDetection(bbox=b, confidence=0.95) for b in bxs]

    # Detector is only invoked while recording is active (Run 1 = indices 0..6, Run 2 = indices 7..26)
    _ys_run1 = [120, 140, 185, 240, 300, 365, 385]
    _ys_run2 = [120, 140, 185, 240, 300, 365, 385, 390, 390, 375, 355, 332, 308, 280, 250, 215, 180, 150, 128, 110]
    seq = [[(280, max(0, y - 130), 360, y)] for y in (_ys_run1 + _ys_run2)]
    det_stub = _Det(seq)
    coord = VaultSystemCoordinator(config=cfg, detector_override=det_stub)
    coord.polygon_manager.save_full_roi_config(
        ROIConfigSchema(
            camera_id=2,
            roi_type="COMBINED",
            polygon_points=[
                PolygonPoint(x=0.25, y=0.30),
                PolygonPoint(x=0.75, y=0.30),
                PolygonPoint(x=0.75, y=0.75),
                PolygonPoint(x=0.25, y=0.75),
            ],
            outer_line=VirtualLineSchema(name="OUTER_LINE", x1=0.2, y1=0.35, x2=0.8, y2=0.35, direction_dx=0.0, direction_dy=1.0),
            inner_line=VirtualLineSchema(name="INNER_LINE", x1=0.2, y1=0.70, x2=0.8, y2=0.70, direction_dx=0.0, direction_dy=1.0),
        )
    )
    frame = np.tile(np.arange(640, dtype=np.uint8)[None, :, None], (480, 1, 3))  # repeatable texture for OSNet
    t0 = datetime.utcnow()

    # 1. Before clicking Start Session: nothing recorded & detector not run
    assert coord.get_session_run_status()["running"] is False
    for i in range(3):
        coord.workers[2].process_single_frame(frame, "Vault", t0 + timedelta(seconds=i * 0.2), now_mono=float(i) * 0.2)
    assert det_stub.idx == 0
    assert coord.db.list_events() == []
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 0

    # 2. Start Session #1 -> record 1 VAULT ENTRY (stays INSIDE)
    run1 = coord.start_monitoring_session()
    assert run1.id == 1 and run1.status == "RUNNING"
    for i in range(7):
        coord.workers[2].process_single_frame(frame, "Vault", t0 + timedelta(seconds=2.0 + i * 0.4), now_mono=2.0 + float(i) * 0.4)
    s1 = coord.occupancy_engine.get_summary()
    assert s1["vault_entries_today"] == 1
    assert s1["people_currently_inside"] == 1

    # 3. Stop Session #1 -> stops cleanly, freezes Run 1 totals, ignores frames while stopped
    stopped1 = coord.stop_monitoring_session()
    assert stopped1 is not None and stopped1.status == "STOPPED"
    assert stopped1.vault_entries_count == 1
    idx_at_stop = det_stub.idx
    for i in range(2):
        coord.workers[2].process_single_frame(frame, "Vault", t0 + timedelta(seconds=5.0 + i * 0.2), now_mono=5.0 + float(i) * 0.2)
    assert det_stub.idx == idx_at_stop
    assert len(coord.db.list_events(run_id=run1.id)) == 1

    # 4. Start Session #2 -> fresh counters at 0 (not merged with Run 1!), then entry + exit in Run 2
    run2 = coord.start_monitoring_session()
    assert run2.id == 2 and run2.status == "RUNNING"
    fresh = coord.occupancy_engine.get_summary()
    assert fresh["people_currently_inside"] == 0
    assert fresh["vault_entries_today"] == 0
    assert fresh["vault_exits_today"] == 0

    for i in range(20):
        coord.workers[2].process_single_frame(frame, "Vault", t0 + timedelta(seconds=10.0 + i * 0.25), now_mono=10.0 + float(i) * 0.25)

    s2 = coord.occupancy_engine.get_summary()
    assert s2["vault_entries_today"] == 1
    assert s2["vault_exits_today"] == 1
    assert s2["people_currently_inside"] == 0
    stopped2 = coord.stop_monitoring_session()
    assert stopped2 is not None and stopped2.vault_entries_count == 1 and stopped2.vault_exits_count == 1

    # Verify DB keeps Run 1 and Run 2 events & person sessions completely separate
    r1_evs = coord.db.list_events(run_id=run1.id)
    r2_evs = coord.db.list_events(run_id=run2.id)
    assert len(r1_evs) == 1 and r1_evs[0].event_type == EventType.VAULT_ENTRY
    assert {e.event_type for e in r2_evs} == {EventType.VAULT_ENTRY, EventType.VAULT_EXIT}
    assert len(coord.db.list_sessions(run_id=run1.id)) == 1
    assert len(coord.db.list_sessions(run_id=run2.id)) == 1
    assert len(coord.db.list_monitoring_runs()) == 2
