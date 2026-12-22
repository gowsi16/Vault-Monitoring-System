"""Comprehensive Section 21 & 22 tests: Session Management Lifecycle, Recovery, Verification & Reports/Analytics/Exports."""

from __future__ import annotations

import io
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from vault_monitor.config import RuntimeConfig
from vault_monitor.events.analytics_service import ReportFilter, ReportsAnalyticsService
from vault_monitor.events.tamper_detector import CameraTamperDetector
from vault_monitor.models.schemas import (
    ConnectionStatus,
    EventStatus,
    EventType,
    SessionStatus,
    TamperingStatus,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator


class _NoopDetector:
    def detect(self, _frame):
        return []


def _make_coord(tmp_path: Path, manual: bool = True) -> VaultSystemCoordinator:
    cfg = RuntimeConfig(require_manual_session=manual)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    coord = VaultSystemCoordinator(config=cfg, detector_override=_NoopDetector())
    coord.enable_cross_camera_identity()
    return coord


def test_session_start_6_steps_counters_end_carry_forward_and_interrupted_recovery(tmp_path: Path) -> None:
    coord = _make_coord(tmp_path, manual=True)
    snap_img = np.full((240, 320, 3), 80, dtype=np.uint8)
    snap_path = coord.config.paths.snapshots_dir / "p1_entry.png"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap_path), snap_img)

    # Register Permanent Person 1
    p1 = coord.person_db.register_new_person(
        timestamp=datetime.utcnow() - timedelta(hours=1),
        vault_status="OUTSIDE",
        quality_score=0.95,
        original_snapshot_path=str(snap_path),
        best_snapshot_path=str(snap_path),
        mask_path=None,
        isolated_image_path=None,
        embedding=[0.25] * 16,
        appearance_features={"summary": "Blue shirt"},
    )
    pid1 = int(p1["person_id"])

    # Step 1-6: Start Session #1 -> Active
    run1 = coord.start_monitoring_session()
    assert run1.id == 1
    assert run1.session_code == "SESS-0001"
    assert run1.status == "RUNNING"
    assert run1.display_status == "Active"
    assert run1.vault_entries_count == 0
    assert run1.vault_exits_count == 0
    assert len(run1.camera_init_summary) >= 2
    assert run1.pipeline_init_summary.get("total_stages") == 9

    # Record entry event & bind Person 1 inside Vault during Session #1 (no exit before Session #1 ends)
    t1 = datetime.utcnow() - timedelta(minutes=25)
    ev1 = coord.db.create_event(
        camera_id=2,
        camera_name="Camera 02 - Inside Vault Room",
        track_id=101,
        event_type=EventType.VAULT_ENTRY,
        event_status=EventStatus.CONFIRMED,
        timestamp=t1,
        detection_confidence=0.94,
        snapshot_path=str(snap_path),
        run_id=run1.id,
    )
    assert ev1 is not None
    v1 = coord.occupancy_engine.register_vault_entry(
        camera_id=2,
        track_id=101,
        entry_time=t1,
        entry_event_id=ev1.id,
        snapshot_path=str(snap_path),
        run_id=run1.id,
    )
    coord.db.bind_person(v1.id, 101, "Person 1", permanent_id=pid1)

    # End Session #1 -> Completed, preserves unfinished visit without fabricating fake exit
    stopped1 = coord.stop_monitoring_session(note="Operator ended shift")
    assert stopped1 is not None
    assert stopped1.status == "STOPPED"
    assert stopped1.display_status == "Completed"
    assert stopped1.vault_entries_count == 1
    assert stopped1.vault_exits_count == 0
    assert stopped1.final_occupancy_count == 1
    assert len(coord.db.list_events(run_id=run1.id)) == 1  # No fabricated VAULT EXIT

    # Start Session #2 while Person 1 was never exited -> fresh counters, Verification Required
    run2 = coord.start_monitoring_session()
    assert run2.id == 2
    assert run2.session_code == "SESS-0002"
    assert run2.vault_entries_count == 0
    assert run2.vault_exits_count == 0
    assert run2.occupancy_verification_status == "Verification Required"

    unresolved = coord.db.list_unfinished_prior_visits(exclude_run_id=run2.id)
    assert len(unresolved) == 1 and unresolved[0].id == v1.id

    # Operator verifies Person 1 is still inside -> carry forward preserving original entry timestamp & permanent ID
    ver_run2 = coord.verify_occupancy_operator(run2.id, [v1.id], [])
    assert ver_run2 is not None
    assert ver_run2.occupancy_verification_status == "Verified (1 Inside)"
    assert ver_run2.initial_occupancy_count == 1
    # Crucial: NO false VAULT ENTRY event created in Session #2
    assert coord.db.list_events(run_id=run2.id) == []
    r2_visits = coord.db.list_sessions(run_id=run2.id)
    assert len(r2_visits) == 1
    assert r2_visits[0].permanent_person_id == pid1
    assert r2_visits[0].entry_time == t1
    assert r2_visits[0].carried_over_from_visit_id == v1.id
    # Read-only Session #1 stays completely preserved
    assert coord.db.get_monitoring_run(run1.id).vault_entries_count == 1

    # Simulate unexpected crash while Session #2 is active -> restart coordinator
    cfg = coord.config
    coord2 = VaultSystemCoordinator(config=cfg)
    assert len(coord2.interrupted_sessions_on_startup) == 1
    int_run = coord2.interrupted_sessions_on_startup[0]
    assert int_run.id == run2.id
    assert int_run.display_status == "Interrupted"
    assert coord2.db.list_events(run_id=run1.id)[0].id == ev1.id
    assert coord2.person_db.get_person(pid1)["person_label"] == "Person 1"

    # Authorized closure of interrupted session
    closed_int = coord2.db.resolve_interrupted_run(run2.id, close_as_completed=True)
    assert closed_int is not None and closed_int.display_status == "Completed"


def test_session_init_failure_on_broken_critical_model(tmp_path: Path) -> None:
    coord = _make_coord(tmp_path, manual=True)
    coord.pipeline_controller._stages["person_detection"]["last_error"] = "Corrupt detection weights"
    failed = coord.start_monitoring_session()
    assert failed.display_status == "Initialization Failed"
    assert coord.get_session_run_status()["running"] is False


def test_tamper_detector_types_and_db_health_vs_tampering(tmp_path: Path) -> None:
    coord = _make_coord(tmp_path, manual=True)
    run = coord.start_monitoring_session()

    # Log actual camera disconnect & reconnect -> Camera Health without creating tampering events!
    t0 = datetime.utcnow() - timedelta(minutes=10)
    coord.db.log_camera_connection(
        1, "Camera 01 - Outside Room", "RECONNECTING", "RECONNECTING",
        run_id=run.id, timestamp=t0, detail="RTSP timeout",
    )
    coord.db.log_camera_connection(
        1, "Camera 01 - Outside Room", "CONNECTED", "CONNECTED",
        run_id=run.id, timestamp=t0 + timedelta(seconds=30), detail="Restored",
    )
    assert coord.db.list_tampering_events(run_id=run.id) == []

    # Test real OpenCV tampering detection: baseline clear scene -> camera blackout + frozen frame
    det = CameraTamperDetector(suspect_frames=1, confirm_frames=2, recover_frames=2, freeze_confirm_frames=4)
    rng = np.random.default_rng(7)
    sharp_frame = rng.integers(30, 220, size=(180, 320, 3), dtype=np.uint8)
    for k in range(3):
        f_k = sharp_frame.copy()
        f_k[:, :40] = (k * 30) % 255  # changing region so not frozen during warm-up
        assert det.evaluate_frame(1, f_k, ConnectionStatus.CONNECTED).status == TamperingStatus.NORMAL

    blackout = np.zeros((180, 320, 3), dtype=np.uint8)
    st1 = det.evaluate_frame(1, blackout, ConnectionStatus.CONNECTED)
    assert st1.status == TamperingStatus.SUSPECTED
    st2 = det.evaluate_frame(1, blackout, ConnectionStatus.CONNECTED)
    assert st2.status == TamperingStatus.CONFIRMED
    assert st2.tampering_type == "Camera Blackout"

    # Also test Worker persistence of Tampering Event + Recovery + Evidence Snapshot
    td = CameraTamperDetector(suspect_frames=1, confirm_frames=2, recover_frames=2)
    coord.tamper_detector = td
    coord.workers[1].tamper_detector = td
    coord.workers[1].process_single_frame(sharp_frame, "Camera 01", now_dt=t0 + timedelta(seconds=40))
    coord.workers[1].process_single_frame(blackout, "Camera 01", now_dt=t0 + timedelta(seconds=45))
    coord.workers[1].process_single_frame(blackout, "Camera 01", now_dt=t0 + timedelta(seconds=50))
    t_evs = coord.db.list_tampering_events(run_id=run.id)
    assert len(t_evs) == 1
    assert t_evs[0].tampering_type == "Camera Blackout"
    assert t_evs[0].event_status == "Confirmed"
    assert t_evs[0].evidence_snapshot_path and Path(t_evs[0].evidence_snapshot_path).is_file()

    # Recover camera view -> event closes with recovery time & duration
    coord.workers[1].process_single_frame(sharp_frame, "Camera 01", now_dt=t0 + timedelta(seconds=60))
    coord.workers[1].process_single_frame(sharp_frame, "Camera 01", now_dt=t0 + timedelta(seconds=65))
    t_evs_after = coord.db.list_tampering_events(run_id=run.id)
    assert t_evs_after[0].event_status == "Recovered"
    assert t_evs_after[0].duration_seconds >= 15.0


def test_reports_analytics_filters_charts_exports_empty_and_large_dataset(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from PySide6.QtWidgets import QApplication

    from vault_monitor.api.app import create_app
    from vault_monitor.ui.main_window import VaultMainWindow
    from vault_monitor.ui.views.reports_view import SessionDetailDialog

    qt_app = QApplication.instance() or QApplication([])
    coord = _make_coord(tmp_path, manual=True)
    svc = ReportsAnalyticsService(coord)

    # 1. Empty dataset handling first
    empty_flt = ReportFilter(date_preset="All Dates")
    empty_kpis = svc.get_summary_kpis(empty_flt)
    assert empty_kpis["total_entries"] == 0
    assert empty_kpis["average_dwell_hms"] == "--"
    assert svc.get_session_history_rows(empty_flt) == []
    assert svc.get_camera_tampering_report(empty_flt) == []
    assert svc.get_suspicious_activity_report(empty_flt) == []

    # 2. Populate realistic multi-session data + Rule Engine + Camera Health + Tampering
    snap = coord.config.paths.snapshots_dir / "demo_snap.png"
    snap.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap), np.full((120, 90, 3), 120, dtype=np.uint8))

    p1 = coord.person_db.register_new_person(
        timestamp=datetime.utcnow() - timedelta(days=2),
        vault_status="OUTSIDE",
        quality_score=0.9,
        original_snapshot_path=str(snap),
        best_snapshot_path=str(snap),
        mask_path=None,
        isolated_image_path=None,
        embedding=[0.2] * 16,
        appearance_features={"summary": "Navy jacket"},
    )
    pid1 = int(p1["person_id"])

    # Session 1 (with 1 complete visit + 1 tampering + 1 Rule Engine event)
    r1 = coord.start_monitoring_session(name="Morning Shift")
    t1 = datetime.utcnow() - timedelta(hours=3)
    e_in = coord.db.create_event(2, "Camera 02 - Inside Vault Room", 11, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, t1, 0.92, snapshot_path=str(snap), run_id=r1.id)
    v1 = coord.occupancy_engine.register_vault_entry(2, 11, t1, e_in.id, str(snap), run_id=r1.id)
    coord.db.bind_person(v1.id, 11, "Person 1", permanent_id=pid1)
    e_out = coord.db.create_event(2, "Camera 02 - Inside Vault Room", 11, EventType.VAULT_EXIT, EventStatus.CONFIRMED, t1 + timedelta(minutes=10), 0.91, snapshot_path=str(snap), run_id=r1.id)
    coord.occupancy_engine.register_vault_exit(2, 11, t1 + timedelta(minutes=10), e_out.id, str(snap), run_id=r1.id, identity_session=v1.id)
    coord.rule_engine.save({"maximum_occupancy": 2})
    coord.rule_engine.record_policy_event(
        "Excessive Dwell Time", "Person 1 exceeded threshold",
        run_id=r1.id, person_id=pid1, person_label="Person 1", camera_id=2, evidence_path=str(snap),
    )
    coord.db.record_tampering_event(
        1, "Camera 01 - Outside Room", "Lens Obstruction",
        run_id=r1.id, severity="CRITICAL", event_status="Confirmed", evidence_snapshot_path=str(snap),
    )
    coord.stop_monitoring_session()

    # Session 2 (clean empty shift)
    r2 = coord.start_monitoring_session(name="Afternoon Shift")
    coord.stop_monitoring_session()

    # Verify KPIs & Session Isolation
    flt_all = ReportFilter(date_preset="All Dates")
    kpis_all = svc.get_summary_kpis(flt_all)
    assert kpis_all["total_sessions"] == 2
    assert kpis_all["total_entries"] == 1
    assert kpis_all["total_exits"] == 1
    assert kpis_all["average_dwell_hms"] == "00:10:00"
    assert kpis_all["total_tampering_events"] == 1
    assert kpis_all["total_suspicious_events"] == 1

    flt_r2 = ReportFilter(date_preset="All Dates", session_scope="Specific Session", run_id=r2.id)
    kpis_r2 = svc.get_summary_kpis(flt_r2)
    assert kpis_r2["total_entries"] == 0
    assert kpis_r2["total_tampering_events"] == 0
    assert kpis_r2["total_suspicious_events"] == 0

    # Verify Person Activity, Camera Health, Occupancy & 10 Chart Datasets
    occ_rep = svc.get_occupancy_report(flt_all)
    assert occ_rep["maximum_occupancy"] == 1
    pers_rep = svc.get_person_activity_report(flt_all)
    assert len(pers_rep["persons"]) == 1 and pers_rep["persons"][0]["Total Visits"] == 1
    charts = svc.get_all_chart_datasets(flt_all)
    assert len(charts) == 10

    # Test UI MainWindow + 6 Sidebar Pages + ReportsView all 9 tabs + Exports (CSV, .xlsx, .pdf)
    win = VaultMainWindow(coord)
    try:
        assert win.stack.count() == 6
        win._switch_page(4)  # Rule Engine
        win._switch_page(5)  # Reports & Analytics
        rv = win.reports_view
        rv.refresh_data()
        assert rv.runs_table.rowCount() == 2
        assert rv.sessions_table.rowCount() == 1
        assert rv.person_summary_table.rowCount() == 1
        assert rv.tampering_table.rowCount() == 1
        assert rv.suspicious_table.rowCount() == 1
        assert len(rv._chart_panels) == 10

        detail = svc.get_session_detail(r1.id)
        dlg = SessionDetailDialog(detail, parent=rv)
        dlg.close()

        # Verify CSV, real OOXML .xlsx, and real .pdf exports
        csv_out = tmp_path / "out.csv"
        xlsx_out = tmp_path / "out.xlsx"
        pdf_out = tmp_path / "out.pdf"
        rv.export_report_to_file(csv_out, "csv")
        rv.export_report_to_file(xlsx_out, "xlsx")
        rv.export_report_to_file(pdf_out, "pdf")

        assert "Morning Shift" in csv_out.read_text(encoding="utf-8") or "SESS-0001" in csv_out.read_text(encoding="utf-8")
        with zipfile.ZipFile(xlsx_out, "r") as zf:
            names = set(zf.namelist())
            assert "xl/workbook.xml" in names
            wb_xml = zf.read("xl/workbook.xml").decode("utf-8")
            assert "Session_History" in wb_xml
            assert "Suspicious_Activity" in wb_xml
        pdf_bytes = pdf_out.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 2000

        # Verify FastAPI analytics & export endpoints
        api = create_app(coord, auto_start_workers=False)
        with TestClient(api) as client:
            res_a = client.get("/api/reports/analytics")
            assert res_a.status_code == 200
            assert res_a.json()["kpis"]["total_entries"] == 1
            assert client.get("/api/reports/export?kind=analytics&fmt=xlsx").content[:2] == b"PK"
            assert client.get("/api/reports/export?kind=analytics&fmt=pdf").content.startswith(b"%PDF-")
            assert client.get(f"/api/monitoring-runs/{r1.id}/detail").status_code == 200
    finally:
        win.close()
        qt_app.processEvents()

    # 3. Large dataset performance sanity check (350 visits across 15 runs < 3.0s)
    t_perf_start = time.perf_counter()
    for s_idx in range(15):
        rr = coord.start_monitoring_session(name=f"Perf Run {s_idx}")
        base_t = datetime.utcnow() - timedelta(days=s_idx)
        for v_idx in range(20):
            tid = 1000 + v_idx
            ev_i = coord.db.create_event(2, "Cam 2", tid, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, base_t + timedelta(seconds=v_idx * 5), 0.9, run_id=rr.id)
            vv = coord.occupancy_engine.register_vault_entry(2, tid, base_t + timedelta(seconds=v_idx * 5), ev_i.id, run_id=rr.id)
            coord.db.bind_person(vv.id, tid, "Person 1", permanent_id=pid1)
            ev_o = coord.db.create_event(2, "Cam 2", tid, EventType.VAULT_EXIT, EventStatus.CONFIRMED, base_t + timedelta(seconds=v_idx * 5 + 30), 0.9, run_id=rr.id)
            coord.occupancy_engine.register_vault_exit(2, tid, base_t + timedelta(seconds=v_idx * 5 + 30), ev_o.id, run_id=rr.id, identity_session=vv.id)
        coord.stop_monitoring_session()

    t_agg0 = time.perf_counter()
    perf_kpis = svc.get_summary_kpis(ReportFilter(date_preset="All Dates"))
    perf_charts = svc.get_all_chart_datasets(ReportFilter(date_preset="All Dates"))
    agg_elapsed = time.perf_counter() - t_agg0
    assert perf_kpis["total_entries"] >= 300
    assert len(perf_charts) == 10
    assert agg_elapsed < 3.0, f"Analytics aggregation took {agg_elapsed:.2f}s (setup {time.perf_counter() - t_perf_start:.2f}s)"


def test_session_end_and_occupancy_verification_dialogs_ui(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from vault_monitor.ui.main_window import VaultMainWindow
    from vault_monitor.ui.views.dashboard_view import EndSessionConfirmDialog, OccupancyVerificationDialog

    qt_app = QApplication.instance() or QApplication([])
    coord = _make_coord(tmp_path, manual=True)
    win = VaultMainWindow(coord)
    try:
        r1 = coord.start_monitoring_session()
        ev1 = coord.db.create_event(2, "Cam 2", 44, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, datetime.utcnow(), 0.9, run_id=r1.id)
        v1 = coord.occupancy_engine.register_vault_entry(2, 44, datetime.utcnow(), ev1.id, run_id=r1.id)

        dlg = EndSessionConfirmDialog(r1, remaining_inside=1, parent=win)
        dlg.reject()
        assert coord.get_session_run_status()["running"] is True
        dlg.accept()
        coord.stop_monitoring_session()

        r2 = coord.start_monitoring_session()
        assert r2.occupancy_verification_status == "Verification Required"
        unresolved = coord.db.list_unfinished_prior_visits(exclude_run_id=r2.id)
        vdlg = OccupancyVerificationDialog(coord, r2.id, unresolved, parent=win)
        vdlg._apply()
        assert coord.db.get_monitoring_run(r2.id).occupancy_verification_status == "Verified (1 Inside)"
        assert vdlg.tbl.rowCount() == 1
        assert len(coord.db.list_sessions(run_id=r2.id)) == 1
    finally:
        win.close()
        qt_app.processEvents()


def test_person_monitoring_table_starts_fresh_on_start_session(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from vault_monitor.ui.views.dashboard_view import DashboardView

    qt_app = QApplication.instance() or QApplication([])
    coord = _make_coord(tmp_path, manual=True)
    dash = DashboardView(coord)
    try:
        # Before session starts: table is fresh/empty
        dash.person_monitoring_table.refresh()
        assert dash.person_monitoring_table.table.rowCount() == 0

        # Session #1 observes Person 1 entering & exiting
        r1 = coord.start_monitoring_session()
        p1 = coord.person_db.register_new_person(
            datetime.utcnow() - timedelta(minutes=10), "OUTSIDE", 0.9, None, None, None, None, [0.1] * 16, {}
        )
        t1 = datetime.utcnow() - timedelta(minutes=5)
        ev_in = coord.db.create_event(2, "Cam 2", 5, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, t1, 0.9, run_id=r1.id)
        v1 = coord.occupancy_engine.register_vault_entry(2, 5, t1, ev_in.id, run_id=r1.id)
        coord.db.bind_person(v1.id, 5, "Person 1", permanent_id=p1["person_id"])
        ev_out = coord.db.create_event(2, "Cam 2", 5, EventType.VAULT_EXIT, EventStatus.CONFIRMED, t1 + timedelta(minutes=1), 0.9, run_id=r1.id)
        coord.occupancy_engine.register_vault_exit(2, 5, t1 + timedelta(minutes=1), ev_out.id, run_id=r1.id, identity_session=v1.id)

        dash.person_monitoring_table._last_sig = None
        dash.person_monitoring_table.refresh()
        assert dash.person_monitoring_table.table.rowCount() == 1

        # End Session #1 and click Start New Session -> Person Monitoring Table MUST start freshly (0 rows)
        coord.stop_monitoring_session()
        dash._on_start_session()
        assert dash.person_monitoring_table.table.rowCount() == 0
        # Prior session visits & permanent persons are still preserved in DB
        assert len(coord.db.list_sessions(run_id=r1.id)) == 1
        assert len(coord.person_db.list_persons()) == 1
    finally:
        dash.close()
        qt_app.processEvents()


def test_three_to_five_cameras_detect_live_person_count_each(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from vault_monitor.models.schemas import PersonDetection
    from vault_monitor.ui.views.dashboard_view import DashboardView

    class _MultiDet:
        def detect(self, frame):
            # Encode box count cleanly via blue channel value for deterministic per-camera assertions
            n = max(0, min(5, int(frame[0, 0, 0])))
            return [PersonDetection(bbox=(40 + i * 70, 50, 100 + i * 70, 260), confidence=0.95) for i in range(n)]

    qt_app = QApplication.instance() or QApplication([])
    cfg = RuntimeConfig(require_manual_session=True)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"

    coord = VaultSystemCoordinator(config=cfg, detector_override=_MultiDet())
    coord.sync_camera_workers(4)
    assert sorted(coord.workers.keys()) == [1, 2, 3, 4]

    coord.start_monitoring_session()
    expected = {1: 2, 2: 1, 3: 3, 4: 2}
    now = datetime.utcnow()
    for cid, cnt in expected.items():
        frame = np.full((360, 640, 3), 0, dtype=np.uint8)
        frame[:, :, 0] = cnt
        view = coord.workers[cid].process_single_frame(frame, f"Camera {cid:02d}", now_dt=now)
        assert len(view.tracked_persons) == cnt

    occ = coord.occupancy_engine.get_summary()
    for cid, cnt in expected.items():
        assert occ["camera_counts"][cid] == cnt

    dash = DashboardView(coord)
    try:
        dash.refresh_video_frames()
        dash.refresh_data()
        assert set(dash.camera_cards.keys()) == {1, 2, 3, 4}
        assert "3" in dash.camera_cards[3].count_lbl.text()
        assert "2" in dash.camera_cards[4].count_lbl.text()
    finally:
        dash.close()
        qt_app.processEvents()
