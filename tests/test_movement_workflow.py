"""End-to-end tests for full Vault Entry & Exit Movement Workflow (Section 9 scenarios)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
from fastapi.testclient import TestClient

from vault_monitor.ai.segmentation import SegmentationResult, build_isolated_from_mask
from vault_monitor.api.app import create_app
from vault_monitor.config import CrossingThresholds, RuntimeConfig
from vault_monitor.models.schemas import (
    ActivityStatus,
    Camera2LinesSchema,
    CrossingState,
    EventType,
    LocationStatus,
    ROIConfigSchema,
    TrackedPerson,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.roi.line_crossing import InsideLineCrossingEngine


class _FullMaskSegmenter:
    """Offline mock segmenter producing a full head-to-feet mask matching bbox."""

    def segment_person(self, frame_bgr: np.ndarray, target_bbox, conf: float = 0.25) -> SegmentationResult:
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = [int(v) for v in target_bbox]
        mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 255
        return build_isolated_from_mask(frame_bgr, target_bbox, mask)


class _UpperHalfPartialSegmenter:
    """Offline mock segmenter where ONLY top 35% of body (upper head/torso) crosses into inside."""

    def segment_person(self, frame_bgr: np.ndarray, target_bbox, conf: float = 0.25) -> SegmentationResult:
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = [int(v) for v in target_bbox]
        # Occupies only upper strip (~20% of bbox height), simulating partial occlusion / torso-only lean
        mask[max(0, y1) : min(h, y1 + max(12, int(0.22 * (y2 - y1)))), max(0, x1) : min(w, x2)] = 255
        return build_isolated_from_mask(frame_bgr, target_bbox, mask)


class _ColorEncoder:
    """Deterministic feature encoder mapped linearly to BGR chest pixels for distinct people."""

    def __call__(self, crop_bgr: np.ndarray) -> np.ndarray:
        h, w = crop_bgr.shape[:2]
        patch = crop_bgr[int(h * 0.25) : int(h * 0.45), int(w * 0.30) : int(w * 0.70)]
        b, g, r = np.mean(patch, axis=(0, 1)) if patch.size else (50.0, 50.0, 50.0)
        vec = np.asarray([b + 10.0, g + 10.0, r + 10.0, 20.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)
        vec /= np.linalg.norm(vec)
        return np.expand_dims(vec, axis=0)


def _doorway_roi() -> ROIConfigSchema:
    return ROIConfigSchema(
        camera_id=2,
        roi_type="COMBINED",
        polygon_points=[
            {"x": 0.30, "y": 0.32},
            {"x": 0.70, "y": 0.32},
            {"x": 0.70, "y": 0.68},
            {"x": 0.30, "y": 0.68},
        ],
        outside_region=[
            {"x": 0.05, "y": 0.02},
            {"x": 0.95, "y": 0.02},
            {"x": 0.95, "y": 0.34},
            {"x": 0.05, "y": 0.34},
        ],
        inside_region=[
            {"x": 0.05, "y": 0.66},
            {"x": 0.95, "y": 0.66},
            {"x": 0.95, "y": 0.98},
            {"x": 0.05, "y": 0.98},
        ],
        outer_line={"name": "OUTER_LINE", "x1": 0.30, "y1": 0.35, "x2": 0.70, "y2": 0.35, "direction_dx": 0.0, "direction_dy": 1.0},
        inner_line={"name": "INNER_LINE", "x1": 0.30, "y1": 0.65, "x2": 0.70, "y2": 0.65, "direction_dx": 0.0, "direction_dy": 1.0},
    )


def _make_person_frame(shirt_bgr=(210, 45, 30), pant_bgr=(25, 25, 25), bbox=(260, 80, 380, 380)) -> np.ndarray:
    img = np.full((480, 640, 3), 18, dtype=np.uint8)
    x1, y1, x2, y2 = bbox
    bh = max(40, y2 - y1)
    hy = y1 + int(bh * 0.16)
    sy = y1 + int(bh * 0.56)
    img[y1:hy, x1 + 10 : x2 - 10] = (90, 110, 140)
    img[hy:sy, x1:x2] = shirt_bgr
    img[sy : y2 - 15, x1 + 4 : x2 - 4] = pant_bgr
    img[y2 - 15 : y2, x1 + 4 : x2 - 4] = (35, 35, 40)
    img[hy + 8 : hy + 18, x1 + 12 : x2 - 12] = tuple(min(255, c + 12) for c in shirt_bgr)
    return img


def _make_coord(tmp_path, seg=None, thresholds: CrossingThresholds | None = None) -> VaultSystemCoordinator:
    cfg = RuntimeConfig(require_manual_session=True)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.ai.detect_snap_min_frames = 2
    cfg.ai.recheck_interval_seconds = 10.0
    if thresholds is not None:
        cfg.crossing = thresholds

    coord = VaultSystemCoordinator(config=cfg)
    coord.person_reid.segmentation_engine = seg or _FullMaskSegmenter()
    coord.person_reid.encoder = _ColorEncoder()
    coord.polygon_manager.save_full_roi_config(_doorway_roi())
    coord.workers[2].inside_line_engine.segmentation_engine = coord.person_reid.segmentation_engine
    coord.workers[2].detector = type("D", (), {"detect": lambda self, _f: []})()
    coord.start_monitoring_session(name="Workflow Test")
    return coord


def _feed_foot_sequence(coord, steps: list[tuple[int, float, float]], shirt_bgr=(210, 45, 30), pant_bgr=(25, 25, 25), start_dt=None, start_mono=0.0, dt_step=0.25):
    t0 = start_dt or datetime(2026, 12, 19, 14, 0, 0)
    views = []
    for idx, (tid, fx, fy) in enumerate(steps):
        cx = fx * 640.0
        y2 = fy * 480.0
        y1 = max(8.0, y2 - 220.0)
        bbox = (cx - 50.0, y1, cx + 50.0, y2)
        frm = _make_person_frame(
            shirt_bgr=shirt_bgr,
            pant_bgr=pant_bgr,
            bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
        )
        ppl = [TrackedPerson(camera_id=2, track_id=tid, bbox=bbox, confidence=0.95)]
        coord.workers[2].tracker_engine.update = lambda _c, _d, _f, _p=ppl: _p
        view = coord.workers[2].process_single_frame(
            frm,
            "Inside Vault",
            t0 + timedelta(seconds=idx * dt_step),
            now_mono=start_mono + idx * dt_step,
        )
        views.append(view)
    return views


def test_scenario_1_and_4_full_entry_then_full_exit_stages_and_timeline(tmp_path) -> None:
    """Scenario 1 & 4: Full entry workflow stages -> 1 ENTRY; then full exit workflow stages -> 1 EXIT."""
    coord = _make_coord(tmp_path)
    # 1. Outside -> approaching -> doorway -> inside (ENTRY)
    entry_steps = [
        (1, 0.50, 0.22),  # Outside (detect & settle)
        (1, 0.50, 0.27),  # Approaching entrance
        (1, 0.50, 0.31),  # Near entrance
        (1, 0.50, 0.42),  # Entering doorway (past outer_line 0.35)
        (1, 0.50, 0.55),  # Inside doorway
        (1, 0.50, 0.72),  # Crossed inner_line 0.65 (confirm frame 1)
        (1, 0.50, 0.76),  # Inside confirm frame 2 -> ENTERED_VAULT
        (1, 0.50, 0.85),  # Settled INSIDE_VAULT
    ]
    views_in = _feed_foot_sequence(coord, entry_steps, start_mono=0.0)
    stages_in = [v.tracked_persons[0].activity_status for v in views_in if v.tracked_persons]
    assert ActivityStatus.APPROACHING_VAULT.value in stages_in or ActivityStatus.NEAR_ENTRANCE.value in stages_in
    assert ActivityStatus.ENTERING_VAULT.value in stages_in
    assert ActivityStatus.ENTERED_VAULT.value in stages_in
    assert stages_in[-1] == ActivityStatus.INSIDE_VAULT.value
    assert views_in[-1].tracked_persons[0].location_status == LocationStatus.INSIDE.value

    occ = coord.occupancy_engine.get_summary()
    assert occ["vault_entries_today"] == 1
    assert occ["vault_exits_today"] == 0
    assert occ["people_currently_inside"] == 1

    # 4. Inside -> approaching exit -> exiting -> outside (EXIT)
    exit_steps = [
        (1, 0.50, 0.82),  # Approaching exit? Start well inside after cooldown (>5s)
        (1, 0.50, 0.74),  # Approaching exit / near exit
        (1, 0.50, 0.58),  # Crossed inner_line -> EXITING_VAULT
        (1, 0.50, 0.44),  # Exiting doorway
        (1, 0.50, 0.28),  # Crossed outer_line (confirm 1)
        (1, 0.50, 0.22),  # Confirm 2 -> EXITED_VAULT
        (1, 0.50, 0.16),  # Settled OUTSIDE_VAULT
    ]
    views_out = _feed_foot_sequence(
        coord,
        exit_steps,
        start_dt=datetime(2026, 12, 19, 14, 1, 0),
        start_mono=10.0,
    )
    stages_out = [v.tracked_persons[0].activity_status for v in views_out if v.tracked_persons]
    assert ActivityStatus.EXITING_VAULT.value in stages_out
    assert ActivityStatus.EXITED_VAULT.value in stages_out
    assert stages_out[-1] == ActivityStatus.OUTSIDE_VAULT.value
    assert views_out[-1].tracked_persons[0].location_status == LocationStatus.OUTSIDE.value

    occ2 = coord.occupancy_engine.get_summary()
    assert occ2["vault_entries_today"] == 1
    assert occ2["vault_exits_today"] == 1
    assert occ2["people_currently_inside"] == 0

    acts = coord.person_db.list_person_activities(person_id=1, limit=50)
    act_codes = {a["activity_status"] for a in acts}
    assert ActivityStatus.ENTERED_VAULT.value in act_codes
    assert ActivityStatus.EXITED_VAULT.value in act_codes


def test_scenario_2_approach_entrance_and_turn_back_no_entry(tmp_path) -> None:
    """Scenario 2: Person approaches entrance, enters doorway partially, turns back outside -> 0 ENTRY."""
    coord = _make_coord(tmp_path)
    steps = [
        (2, 0.50, 0.20),
        (2, 0.50, 0.30),  # Approach
        (2, 0.50, 0.44),  # Into doorway (past outer_line 0.35)
        (2, 0.50, 0.28),  # Turns back across outer_line
        (2, 0.50, 0.18),  # Remains outside
    ]
    views = _feed_foot_sequence(coord, steps)
    occ = coord.occupancy_engine.get_summary()
    assert occ["vault_entries_today"] == 0
    assert views[-1].tracked_persons[0].location_status == LocationStatus.OUTSIDE.value


def test_scenario_3_partial_segmentation_mask_blocks_entry_and_marks_pending(tmp_path) -> None:
    """Scenario 3: Partial-body segmentation mask crosses inner boundary -> no false ENTRY, marks PENDING_VERIFICATION."""
    th = CrossingThresholds(doorway_pending_timeout_sec=1.5, duplicate_prevention_seconds=0.5)
    coord = _make_coord(tmp_path, seg=_UpperHalfPartialSegmenter(), thresholds=th)
    steps = [
        (3, 0.50, 0.22),
        (3, 0.50, 0.42),  # Past outer_line
        (3, 0.50, 0.72),  # Foot past inner_line frame 1
        (3, 0.50, 0.75),  # Foot past inner_line frame 2 -> partial mask rejects confirmed entry!
        (3, 0.50, 0.76),  # Still partial -> remains PENDING_VERIFICATION
    ]
    views = _feed_foot_sequence(coord, steps, dt_step=0.25)
    assert coord.occupancy_engine.get_summary()["vault_entries_today"] == 0
    assert views[-1].tracked_persons[0].activity_status == ActivityStatus.PENDING_VERIFICATION.value
    assert views[-1].tracked_persons[0].location_status == LocationStatus.UNKNOWN.value

    # Exceed pending timeout -> emits UNCERTAIN alert, returns outside without creating any ENTRY
    _feed_foot_sequence(
        coord,
        [(3, 0.50, 0.76)],
        start_dt=datetime(2026, 12, 19, 14, 0, 5),
        start_mono=3.0,
    )
    assert coord.occupancy_engine.get_summary()["vault_entries_today"] == 0
    alerts = coord.alert_manager.list_alerts(limit=20)
    assert any(a.category.value == "UNCERTAIN_CROSSING" for a in alerts)


def test_scenario_5_approach_exit_and_return_inside_no_exit(tmp_path) -> None:
    """Scenario 5: Person starts inside, approaches/enters exit doorway, turns back inside -> 0 EXIT."""
    coord = _make_coord(tmp_path)
    steps = [
        (4, 0.50, 0.85),  # Spawn INSIDE
        (4, 0.50, 0.74),  # Approach exit
        (4, 0.50, 0.56),  # Cross inner_line into doorway
        (4, 0.50, 0.72),  # Return back across inner_line
        (4, 0.50, 0.84),  # Back inside vault
    ]
    views = _feed_foot_sequence(coord, steps)
    occ = coord.occupancy_engine.get_summary()
    assert occ["vault_exits_today"] == 0
    assert views[-1].tracked_persons[0].location_status == LocationStatus.INSIDE.value


def test_scenario_6_temporary_disappearance_no_false_exit(tmp_path) -> None:
    """Scenario 6: Person disappears inside vault without crossing doorway -> no automatic EXIT."""
    coord = _make_coord(tmp_path)
    # Enter cleanly first
    _feed_foot_sequence(coord, [(5, 0.50, 0.22), (5, 0.50, 0.45), (5, 0.50, 0.72), (5, 0.50, 0.78)])
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 1

    # Occluded for 2.5 seconds (empty frames)
    for k in range(4):
        frm = np.full((480, 640, 3), 18, dtype=np.uint8)
        coord.workers[2].tracker_engine.update = lambda _c, _d, _f: []
        coord.workers[2].process_single_frame(
            frm, "Inside Vault", datetime(2026, 12, 19, 14, 0, 5 + k), now_mono=5.0 + k * 0.8
        )
    assert coord.occupancy_engine.get_summary()["vault_exits_today"] == 0
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 1


def test_scenario_7_two_people_simultaneous_independent_tracking_and_identity(tmp_path) -> None:
    """Scenario 7: Two distinct people cross close together -> 2 independent entries & distinct Person 1 / Person 2."""
    coord = _make_coord(tmp_path)
    # Different colors for Track 10 (Blue-ish) and Track 20 (Green-ish)
    t0 = datetime(2026, 12, 19, 14, 0, 0)
    y_vals = [0.22, 0.44, 0.72, 0.78]
    for i, fy in enumerate(y_vals):
        # Composite frame with Person A on left (cx=220) and Person B on right (cx=420)
        y2 = fy * 480.0
        y1 = max(8.0, y2 - 220.0)
        frm = np.full((480, 640, 3), 18, dtype=np.uint8)
        b1 = (170, int(y1), 270, int(y2))
        b2 = (370, int(y1), 470, int(y2))
        bh = int(y2 - y1)
        # Paint A (Blue shirt)
        frm[b1[1] + int(bh * 0.16) : b1[1] + int(bh * 0.56), b1[0] : b1[2]] = (220, 40, 30)
        frm[b1[1] + int(bh * 0.56) : b1[3], b1[0] + 4 : b1[2] - 4] = (20, 20, 20)
        # Paint B (Bright Green shirt)
        frm[b2[1] + int(bh * 0.16) : b2[1] + int(bh * 0.56), b2[0] : b2[2]] = (30, 210, 40)
        frm[b2[1] + int(bh * 0.56) : b2[3], b2[0] + 4 : b2[2] - 4] = (170, 170, 175)

        ppl = [
            TrackedPerson(camera_id=2, track_id=10, bbox=tuple(float(v) for v in b1), confidence=0.95),
            TrackedPerson(camera_id=2, track_id=20, bbox=tuple(float(v) for v in b2), confidence=0.94),
        ]
        coord.workers[2].tracker_engine.update = lambda _c, _d, _f, _p=ppl: _p
        coord.workers[2].process_single_frame(frm, "Inside Vault", t0 + timedelta(seconds=i * 0.3), now_mono=i * 0.3)

    occ = coord.occupancy_engine.get_summary()
    assert occ["vault_entries_today"] == 2
    assert occ["people_currently_inside"] == 2
    persons = coord.person_db.list_persons()
    assert len(persons) == 2
    assert {p["person_label"] for p in persons} == {"Person 1", "Person 2"}
    # Person 2 leaves under a fresh local track. Require gallery-based visit closure.
    coord.event_manager.registries[2].encode = lambda crop: None
    _feed_foot_sequence(coord, [(88, .65, y) for y in (.82, .55, .26, .20)],
                        shirt_bgr=(30, 210, 40), pant_bgr=(170, 170, 175),
                        start_dt=t0 + timedelta(seconds=10), start_mono=10)
    visits = coord.db.list_sessions()
    assert len(visits) == 2
    closed = next(v for v in visits if v.status == "EXITED")
    assert closed.track_id == 20 and closed.entry_snapshot_path and closed.exit_snapshot_path
    assert coord.db.get_active_sessions()[0].track_id == 10
    assert coord.person_reid.get_person_label_for_session(closed.id)["person_label"] == "Person 2"


def test_scenario_8_reentry_reuses_same_permanent_person_id(tmp_path) -> None:
    """Scenario 8: Person 1 enters, exits, and re-enters with new Track ID -> reuses Person 1 (no duplicate ID)."""
    coord = _make_coord(tmp_path)
    # Enter as track 1
    _feed_foot_sequence(coord, [(1, 0.50, 0.22), (1, 0.50, 0.45), (1, 0.50, 0.72), (1, 0.50, 0.78)], start_mono=0.0)
    # Exit as track 1
    _feed_foot_sequence(
        coord,
        [(1, 0.50, 0.56), (1, 0.50, 0.26), (1, 0.50, 0.20)],
        start_dt=datetime(2026, 12, 19, 14, 0, 10),
        start_mono=10.0,
    )
    # Re-enter later with different track 99
    _feed_foot_sequence(
        coord,
        [(99, 0.50, 0.22), (99, 0.50, 0.45), (99, 0.50, 0.72), (99, 0.50, 0.78)],
        start_dt=datetime(2026, 12, 19, 14, 0, 20),
        start_mono=20.0,
    )
    persons = coord.person_db.list_persons()
    assert len(persons) == 1
    assert persons[0]["person_label"] == "Person 1"
    assert persons[0]["entry_count"] == 2
    assert persons[0]["exit_count"] == 1
    assert persons[0]["location_status"] == "INSIDE"


def test_scenario_9_ambiguous_identity_remains_pending_verification(tmp_path) -> None:
    """Scenario 9: Closely ambiguous similarity/margin -> UNKNOWN / IDENTITY PENDING, no forced Person ID."""
    coord = _make_coord(tmp_path)
    coord.config.ai.reid_match_threshold = 0.78
    coord.config.ai.reid_uncertain_threshold = 0.60
    coord.config.ai.reid_margin_threshold = 0.08
    coord.person_reid.update_config(coord.config.ai, coord.config.snapshots)

    # Register Person 1 (Red-ish blue shirt A) and Person 2 (slightly close blue-red shirt B)
    f1 = _make_person_frame(shirt_bgr=(200, 40, 20), pant_bgr=(25, 25, 25), bbox=(260, 120, 380, 400))
    f2 = _make_person_frame(shirt_bgr=(170, 55, 85), pant_bgr=(25, 25, 25), bbox=(260, 120, 380, 400))
    coord.person_db.register_new_person(
        datetime(2026, 12, 19, 13, 0, 0), "OUTSIDE", 0.9, None, None, None, None,
        [float(x) for x in _ColorEncoder()(f1[120:400, 260:380])[0].tolist()],
        {"upper_body": {"shirt_colour": "Blue"}, "lower_body": {"pant_colour": "Black"}},
    )
    coord.person_db.register_new_person(
        datetime(2026, 12, 19, 13, 5, 0), "OUTSIDE", 0.9, None, None, None, None,
        [float(x) for x in _ColorEncoder()(f2[120:400, 260:380])[0].tolist()],
        {"upper_body": {"shirt_colour": "Blue"}, "lower_body": {"pant_colour": "Black"}},
    )

    # Blend mid-way shirt (185, 48, 52) -> within small margin of both Person 1 and Person 2
    views = _feed_foot_sequence(
        coord,
        [(77, 0.50, 0.22), (77, 0.50, 0.45), (77, 0.50, 0.72), (77, 0.50, 0.78)],
        shirt_bgr=(185, 48, 52),
        pant_bgr=(25, 25, 25),
    )
    # Must NOT create a third forced Person or falsely assign Person 1/2
    assert len(coord.person_db.list_persons()) == 2
    assert "UNCERTAIN" in views[-1].tracked_persons[0].activity_message


def test_scenario_10_stationary_near_boundary_no_duplicate_events(tmp_path) -> None:
    """Scenario 10: Stationary person near boundary -> 0 false crossings & no duplicate activity spam."""
    coord = _make_coord(tmp_path)
    stationary = [(88, 0.50, 0.31) for _ in range(12)]
    _feed_foot_sequence(coord, stationary, dt_step=0.2)
    occ = coord.occupancy_engine.get_summary()
    assert occ["vault_entries_today"] == 0
    assert occ["vault_exits_today"] == 0
    acts = coord.person_db.list_person_activities(person_id=1, limit=50)
    # Deduplicated: at most 1 row for NEAR_ENTRANCE
    assert len([a for a in acts if a["activity_status"] == ActivityStatus.NEAR_ENTRANCE.value]) <= 1


def test_ui_and_api_activity_integration(tmp_path) -> None:
    """Verify Dashboard live movement panel, SnapshotsView Activity Timeline, ReportsView Entry/Exit filter & /api/activities."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.main_window import VaultMainWindow

    app_qt = QApplication.instance() or QApplication([])
    coord = _make_coord(tmp_path)
    _feed_foot_sequence(coord, [(1, 0.50, 0.22), (1, 0.50, 0.30), (1, 0.50, 0.45), (1, 0.50, 0.72), (1, 0.50, 0.78)])

    api = create_app(coordinator=coord, auto_start_workers=False)
    with TestClient(api) as client:
        acts_resp = client.get("/api/persons/1/activities")
        assert acts_resp.status_code == 200
        assert len(acts_resp.json()) >= 1
        assert client.get("/api/activities").status_code == 200

    win = VaultMainWindow(coordinator=coord)
    try:
        win.move(100, 100)
        win.show()
        app_qt.processEvents()

        # 1 & 2: Session status header & API docs bar removed
        assert not hasattr(win, "top_status_lbl")
        assert not hasattr(win, "api_lbl")

        # Persistent sidebar stays visible without hover auto-hide
        assert not hasattr(win, "sidebar_rail")
        assert win.sidebar.isVisible() is True

        # 3 & 4: Start/Stop at right corner + Entry & Exit of person with snap
        win.dashboard_view.refresh_data()
        assert win.dashboard_view.btn_start_session.x() > win.dashboard_view.session_status_lbl.x()
        assert win.dashboard_view.btn_stop_session.x() > win.dashboard_view.btn_start_session.x()
        assert win.dashboard_view.entry_exit_snaps_list.count() >= 1
        first_ee = win.dashboard_view.entry_exit_snaps_list.item(0)
        assert "Person 1" in first_ee.text()
        assert not first_ee.icon().isNull()
        assert win.dashboard_view.live_movement_list.count() >= 1
        assert "Person 1" in win.dashboard_view.live_movement_list.item(0).text()

        from vault_monitor.ui.views.snapshots_view import SnapshotsView
        from vault_monitor.ui.views.reports_view import ReportsView
        snap_view = SnapshotsView(coord)
        snap_view.refresh_gallery()
        snap_view.open_person_profile(1)
        assert snap_view.activity_timeline_table.rowCount() >= 1
        assert "INSIDE" in snap_view.detail_title_lbl.text()
        snap_view.close()

        rep_view = ReportsView(coord)
        rep_view.refresh_data()
        # Only confirmed Entry/Exit records in Final Event Report
        row_cnt = rep_view.identity_report_table.rowCount()
        assert row_cnt >= 1
        for r in range(row_cnt):
            ev_t = rep_view.identity_report_table.item(r, 3).text()
            assert ev_t in {"VAULT ENTRY", "VAULT EXIT", "OUTSIDE ENTRY", "OUTSIDE EXIT"}
        rep_view.close()
    finally:
        win.close()
        app_qt.processEvents()
