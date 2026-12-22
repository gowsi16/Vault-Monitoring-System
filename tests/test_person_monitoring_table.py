"""Comprehensive tests for clean camera previews and the live Person Monitoring Table."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from test_occupancy_and_alerts import _make_coord
from vault_monitor.models.schemas import ActivityStatus, CrossingState, EventStatus, EventType, TrackedPerson


@pytest.fixture
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def _table_rows_text(table) -> list[list[str]]:
    out = []
    for r in range(table.rowCount()):
        out.append([table.item(r, c).text() for c in range(table.columnCount())])
    return out


def test_dashboard_layout_and_exact_table_columns(tmp_path, qt_app) -> None:
    from vault_monitor.ui.views.dashboard_view import DashboardView
    from vault_monitor.ui.widgets.person_monitoring_table import PERSON_TABLE_COLUMNS

    coord = _make_coord(tmp_path)
    dash = DashboardView(coord)
    try:
        tbl = dash.person_monitoring_table.table
        headers = [tbl.horizontalHeaderItem(i).text() for i in range(tbl.columnCount())]
        assert tuple(headers) == PERSON_TABLE_COLUMNS
        assert headers == [
            "S.No",
            "Person ID",
            "Reference Snap",
            "Status",
            "Entry Time",
            "Exit Time",
            "Dwell Time",
            "Matching",
        ]
        assert dash.bottom_tabs.currentWidget() is dash.person_monitoring_table
        assert dash.cam1_canvas._detailed_overlay is False
        assert dash.cam2_canvas._detailed_overlay is False
    finally:
        dash.close()


def test_person_monitoring_table_example_rows_from_real_db_and_live_tracks(tmp_path, qt_app) -> None:
    """Verify Person 1 Inside, Person 2 Inside, Person 3 Exited, and Unknown Approaching Matching..."""
    from vault_monitor.ui.views.dashboard_view import DashboardView

    coord = _make_coord(tmp_path)
    now = datetime(2026, 12, 22, 9, 57, 35)

    ref1 = str(tmp_path / "p1_ref.png")
    ref2 = str(tmp_path / "p2_ref.png")
    ref3 = str(tmp_path / "p3_ref.png")
    for p, col in ((ref1, (50, 180, 60)), (ref2, (200, 120, 40)), (ref3, (80, 80, 210))):
        assert cv2.imwrite(p, np.full((120, 80, 3), col, np.uint8))

    # Register Person 1, Person 2, Person 3
    p1 = coord.person_db.register_new_person(
        now - timedelta(minutes=42, seconds=15), "INSIDE", 0.91, ref1, ref1, None, ref1, [1.0, 0.0], {}
    )
    p2 = coord.person_db.register_new_person(
        now - timedelta(minutes=25, seconds=25), "INSIDE", 0.90, ref2, ref2, None, ref2, [0.0, 1.0], {}
    )
    p3 = coord.person_db.register_new_person(
        now - timedelta(minutes=72), "OUTSIDE", 0.93, ref3, ref3, None, ref3, [0.5, 0.5], {}
    )

    # Person 1: Inside (Entry 09:15:20, Exit --, Dwell 00:42:15)
    t_en1 = datetime(2026, 12, 22, 9, 15, 20)
    ev1 = coord.db.create_event(2, "Inside Vault", 11, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, t_en1, 0.95)
    s1 = coord.db.create_session(2, 11, t_en1, ev1.id, ref1)
    coord.db.bind_person(s1.id, 11, "Person 1", permanent_id=p1["person_id"])
    coord.person_db.create_identity_report(
        event_id=ev1.id, run_id=None, timestamp=t_en1, camera_id=2, camera_name="Inside Vault",
        event_type="VAULT ENTRY", permanent_person_id=1, person_label="Person 1", track_id=11,
        snapshot_path=ref1, mask_path=None, isolated_image_path=ref1, segmentation_status="SEGMENTED",
        appearance_similarity=0.92, identity_verification_status="MATCHED_EXISTING",
        previous_vault_status="OUTSIDE", updated_vault_status="INSIDE", quality_score=0.91,
        quality_warning="", appearance_summary="", appearance_features={},
    )

    # Person 2: Inside (Entry 09:32:10, Exit --, Dwell 00:25:25)
    t_en2 = datetime(2026, 12, 22, 9, 32, 10)
    ev2 = coord.db.create_event(2, "Inside Vault", 12, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, t_en2, 0.94)
    s2 = coord.db.create_session(2, 12, t_en2, ev2.id, ref2)
    coord.db.bind_person(s2.id, 12, "Person 2", permanent_id=p2["person_id"])

    # Person 3: Exited (Entry 08:45:00, Exit 09:20:30, Dwell 00:35:30)
    t_en3 = datetime(2026, 12, 22, 8, 45, 0)
    t_ex3 = datetime(2026, 12, 22, 9, 20, 30)
    ev3_in = coord.db.create_event(2, "Inside Vault", 13, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, t_en3, 0.93)
    s3 = coord.db.create_session(2, 13, t_en3, ev3_in.id, ref3)
    coord.db.bind_person(s3.id, 13, "Person 3", permanent_id=p3["person_id"])
    ev3_out = coord.db.create_event(2, "Inside Vault", 13, EventType.VAULT_EXIT, EventStatus.CONFIRMED, t_ex3, 0.93)
    coord.db.complete_session(s3.id, t_ex3, ev3_out.id, ref3)

    # Live Unknown person approaching on Camera 1 (temporary Track ID 4)
    frame1 = np.full((240, 320, 3), 90, np.uint8)
    unknown_track = TrackedPerson(
        camera_id=1,
        track_id=4,
        bbox=(40.0, 20.0, 140.0, 220.0),
        confidence=0.91,
        crossing_state=CrossingState.APPROACHING_ENTRY,
        activity_status=ActivityStatus.APPROACHING_VAULT.value,
        identity_label="Unknown",
    )
    with coord.workers[1]._lock:
        coord.workers[1]._latest_view.raw_frame = frame1
        coord.workers[1]._latest_view.tracked_persons = [unknown_track]

    dash = DashboardView(coord)
    try:
        dash.person_monitoring_table.refresh(now_dt=now)
        rows = _table_rows_text(dash.person_monitoring_table.table)
        assert len(rows) == 4
        # Active rows first (Inside before Approaching), Exited afterward
        assert rows[0][0] == "1"
        assert rows[0][1] == "Person 2"
        assert rows[0][3] == "Inside"
        assert rows[0][4] == "09:32:10"
        assert rows[0][5] == "--"
        assert rows[0][6] == "00:25:25"
        assert rows[0][7] == "Matched"

        assert rows[1][0] == "2"
        assert rows[1][1] == "Person 1"
        assert rows[1][3] == "Inside"
        assert rows[1][4] == "09:15:20"
        assert rows[1][5] == "--"
        assert rows[1][6] == "00:42:15"
        assert rows[1][7] == "Matched (92%)"

        assert rows[2][0] == "3"
        assert rows[2][1] == "Unknown"
        assert rows[2][3] == "Approaching"
        assert rows[2][4] == "--"
        assert rows[2][5] == "--"
        assert rows[2][6] == "--"
        assert rows[2][7] == "Matching..."

        assert rows[3][0] == "4"
        assert rows[3][1] == "Person 3"
        assert rows[3][3] == "Exited"
        assert rows[3][4] == "08:45:00"
        assert rows[3][5] == "09:20:30"
        assert rows[3][6] == "00:35:30"
        assert rows[3][7] == "Matched"

        # Live elapsed dwell updates automatically without duplicating rows
        dash.person_monitoring_table.refresh(now_dt=now + timedelta(seconds=10))
        rows_later = _table_rows_text(dash.person_monitoring_table.table)
        assert len(rows_later) == 4
        assert rows_later[0][6] == "00:25:35"  # Person 2 ticked +10s
        assert rows_later[1][6] == "00:42:25"  # Person 1 ticked +10s
        assert rows_later[3][6] == "00:35:30"  # Person 3 frozen after exit!

        # Filtering by Person ID
        dash.person_monitoring_table.person_filter_edit.setText("Person 1")
        assert len(_table_rows_text(dash.person_monitoring_table.table)) == 1
        assert _table_rows_text(dash.person_monitoring_table.table)[0][1] == "Person 1"
        dash.person_monitoring_table.person_filter_edit.clear()

        # Filtering by Status
        idx_exited = dash.person_monitoring_table.status_filter_combo.findData("Exited")
        dash.person_monitoring_table.status_filter_combo.setCurrentIndex(idx_exited)
        exited_rows = _table_rows_text(dash.person_monitoring_table.table)
        assert len(exited_rows) == 1 and exited_rows[0][1] == "Person 3"
        dash.person_monitoring_table.status_filter_combo.setCurrentIndex(0)

        # Sorting by Entry Time (Oldest First)
        idx_entry_asc = dash.person_monitoring_table.sort_combo.findData("entry_asc")
        dash.person_monitoring_table.sort_combo.setCurrentIndex(idx_entry_asc)
        sorted_entry = _table_rows_text(dash.person_monitoring_table.table)
        assert [r[1] for r in sorted_entry] == ["Person 3", "Person 1", "Person 2", "Unknown"]
        assert [r[0] for r in sorted_entry] == ["1", "2", "3", "4"]

        # Sorting by Dwell Time (Longest First)
        idx_dwell_desc = dash.person_monitoring_table.sort_combo.findData("dwell_desc")
        dash.person_monitoring_table.sort_combo.setCurrentIndex(idx_dwell_desc)
        sorted_dwell = _table_rows_text(dash.person_monitoring_table.table)
        assert [r[1] for r in sorted_dwell] == ["Person 1", "Person 3", "Person 2", "Unknown"]
    finally:
        dash.close()


def test_cross_camera_dedup_reentry_history_and_matching_states(tmp_path, qt_app, monkeypatch) -> None:
    """Verify no duplicate rows across cameras/frames, new row on re-entry, and truthful Matching states."""
    from vault_monitor.ui.views.dashboard_view import DashboardView, SnapshotPreviewDialog

    coord = _make_coord(tmp_path)
    coord.enable_cross_camera_identity()
    try:
        t0 = datetime(2026, 12, 22, 10, 0, 0)
        ref1 = str(tmp_path / "p1_ref.png")
        assert cv2.imwrite(ref1, np.full((120, 80, 3), (40, 200, 70), np.uint8))
        coord.person_db.register_new_person(t0, "OUTSIDE", 0.92, ref1, ref1, None, ref1, [1.0, 0.0], {})

        # Person 1 seen simultaneously on Cam 1 (Track 4) and Cam 2 (Track 2) -> ONE row only!
        p_cam1 = TrackedPerson(
            1, 4, (10, 20, 90, 200), 0.95,
            crossing_state=CrossingState.INSIDE_ZONE,
            activity_status=ActivityStatus.NEAR_ENTRANCE.value,
            identity_label="Person 1", identity_score=0.91,
        )
        p_cam2 = TrackedPerson(
            2, 2, (20, 20, 100, 210), 0.96,
            crossing_state=CrossingState.ENTERING_DOORWAY,
            activity_status=ActivityStatus.ENTERING_VAULT.value,
            identity_label="Person 1", identity_score=0.94,
        )
        coord.person_reid.verified_samples[1] = {4: (1, 0.91, None)}
        coord.person_reid.verified_samples[2] = {2: (1, 0.94, None)}
        with coord.workers[1]._lock:
            coord.workers[1]._latest_view.tracked_persons = [p_cam1]
        with coord.workers[2]._lock:
            coord.workers[2]._latest_view.tracked_persons = [p_cam2]

        dash = DashboardView(coord)
        try:
            dash.person_monitoring_table.refresh(now_dt=t0 + timedelta(seconds=2))
            rows = _table_rows_text(dash.person_monitoring_table.table)
            assert len(rows) == 1
            assert rows[0][1] == "Person 1"
            assert rows[0][3] == "Entering"
            assert rows[0][4] == "--"  # Do NOT record entry time while approaching/entering!
            assert rows[0][6] == "--"

            # Visit 1: Entry + Exit
            ev_in1 = coord.db.create_event(2, "Vault", 2, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, t0 + timedelta(seconds=10), 0.95)
            sess1 = coord.db.create_session(2, 2, t0 + timedelta(seconds=10), ev_in1.id, ref1)
            coord.db.bind_person(sess1.id, 2, "Person 1", permanent_id=1)
            ev_out1 = coord.db.create_event(2, "Vault", 2, EventType.VAULT_EXIT, EventStatus.CONFIRMED, t0 + timedelta(seconds=70), 0.95)
            coord.db.complete_session(sess1.id, t0 + timedelta(seconds=70), ev_out1.id, ref1)

            # Later, Person 1 re-enters with new Track ID 9 -> preserves Visit 1 AND creates Visit 2!
            t_re = t0 + timedelta(minutes=5)
            ev_in2 = coord.db.create_event(2, "Vault", 9, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, t_re, 0.96)
            sess2 = coord.db.create_session(2, 9, t_re, ev_in2.id, ref1)
            coord.db.bind_person(sess2.id, 9, "Person 1", permanent_id=1)
            coord.person_reid.verified_samples[2] = {9: (1, 0.95, None)}
            p_re = TrackedPerson(2, 9, (20, 20, 100, 210), 0.96, crossing_state=CrossingState.INSIDE, identity_label="Person 1")
            with coord.workers[1]._lock:
                coord.workers[1]._latest_view.tracked_persons = []
            with coord.workers[2]._lock:
                coord.workers[2]._latest_view.tracked_persons = [p_re]

            # Also add Low Confidence track & Incomplete manual-review session
            p_low = TrackedPerson(1, 15, (150, 20, 230, 210), 0.88, crossing_state=CrossingState.APPROACHING_ENTRY, identity_label="Unknown")
            coord.person_reid.verified_samples[1] = {15: (None, 0.62, None)}
            with coord.workers[1]._lock:
                coord.workers[1]._latest_view.tracked_persons = [p_low]

            ev_inc = coord.db.create_event(2, "Vault", 25, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, t0 + timedelta(minutes=2), 0.90)
            s_inc = coord.db.create_session(2, 25, t0 + timedelta(minutes=2), ev_inc.id, ref1)
            coord.db.flag_session_incomplete(s_inc.id, "Track lost without exit")

            dash.person_monitoring_table.refresh(now_dt=t_re + timedelta(seconds=30))
            rows2 = _table_rows_text(dash.person_monitoring_table.table)
            p1_rows = [r for r in rows2 if r[1] == "Person 1"]
            assert len(p1_rows) == 2
            assert {r[3] for r in p1_rows} == {"Inside", "Exited"}
            assert any(r[7] == "Low Confidence (62%)" and r[1] == "Unknown" for r in rows2)
            assert any(r[7] == "Manual Review Required" and r[1] == "Unknown" for r in rows2)

            # Clicking Reference Snap column opens SnapshotPreviewDialog
            opened = []
            monkeypatch.setattr(SnapshotPreviewDialog, "exec", lambda self: opened.append(self) or 0)
            dash.person_monitoring_table._on_cell_clicked(0, 2)
            assert len(opened) == 1
        finally:
            dash.close()
    finally:
        coord.person_reid.cross_camera.db.close()


def test_consistent_identity_colors_across_cameras(tmp_path, qt_app) -> None:
    from vault_monitor.ui.widgets.video_canvas import identity_box_color, parse_person_number

    assert parse_person_number("Person 1") == 1
    assert parse_person_number("PERSON 02 | Shirt Blue") == 2
    assert parse_person_number("Unknown") is None
    assert identity_box_color(1) != identity_box_color(2)
    assert identity_box_color(2) != identity_box_color(3)
    assert identity_box_color(1) == identity_box_color(1)
    assert identity_box_color(None) != identity_box_color(1)
