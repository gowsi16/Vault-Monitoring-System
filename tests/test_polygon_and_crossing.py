"""Tests for full-body visibility validation, partial crossing rejection, and crossing state machine."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from vault_monitor.config import CrossingThresholds
from vault_monitor.models.schemas import (
    CameraRole,
    CrossingDirection,
    CrossingState,
    EventStatus,
    EventType,
    PolygonPoint,
    PolygonROISchema,
    TrackedPerson,
)
from vault_monitor.roi.crossing_validator import FullBodyCrossingValidator, validate_body_visibility
from vault_monitor.roi.polygon_manager import bbox_polygon_overlap_ratio


def _make_full_keypoints(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> list[tuple[float, float, float]]:
    cx = (x1 + x2) * 0.5
    bw = x2 - x1
    bh = y2 - y1
    kps = [(0.0, 0.0, 0.0)] * 17
    # Head
    kps[0] = (cx, y1 + 0.07 * bh, conf)
    kps[1] = (cx - 0.08 * bw, y1 + 0.05 * bh, conf)
    kps[2] = (cx + 0.08 * bw, y1 + 0.05 * bh, conf)
    # Shoulders
    kps[5] = (cx - 0.25 * bw, y1 + 0.22 * bh, conf)
    kps[6] = (cx + 0.25 * bw, y1 + 0.22 * bh, conf)
    # Elbows & wrists
    kps[7] = (cx - 0.30 * bw, y1 + 0.38 * bh, conf)
    kps[8] = (cx + 0.30 * bw, y1 + 0.38 * bh, conf)
    # Hips
    kps[11] = (cx - 0.18 * bw, y1 + 0.52 * bh, conf)
    kps[12] = (cx + 0.18 * bw, y1 + 0.52 * bh, conf)
    # Knees
    kps[13] = (cx - 0.15 * bw, y1 + 0.74 * bh, conf)
    kps[14] = (cx + 0.15 * bw, y1 + 0.74 * bh, conf)
    # Ankles
    kps[15] = (cx - 0.15 * bw, y1 + 0.95 * bh, conf)
    kps[16] = (cx + 0.15 * bw, y1 + 0.95 * bh, conf)
    return kps


def _make_zone_roi(cam_id: int = 2) -> PolygonROISchema:
    # Central crossing zone: x in [0.25, 0.75], y in [0.35, 0.65], entry direction downwards (+y)
    return PolygonROISchema(
        camera_id=cam_id,
        points=[
            PolygonPoint(x=0.25, y=0.35),
            PolygonPoint(x=0.75, y=0.35),
            PolygonPoint(x=0.75, y=0.65),
            PolygonPoint(x=0.25, y=0.65),
        ],
        entry_direction_dx=0.0,
        entry_direction_dy=1.0,
        locked=True,
    )


def _person(cam_id: int, track_id: int, bbox: tuple[float, float, float, float], kps) -> TrackedPerson:
    return TrackedPerson(camera_id=cam_id, track_id=track_id, bbox=bbox, confidence=0.92, keypoints=kps)


def test_bbox_polygon_overlap_ratio_exact() -> None:
    poly = [(200.0, 200.0), (400.0, 200.0), (400.0, 400.0), (200.0, 400.0)]
    assert bbox_polygon_overlap_ratio((220, 220, 380, 380), poly) == 1.0
    assert bbox_polygon_overlap_ratio((0, 0, 100, 100), poly) == 0.0
    assert round(bbox_polygon_overlap_ratio((100, 200, 300, 400), poly), 2) == 0.50


def test_visibility_rejects_head_only_legs_only_clipped_and_occluded() -> None:
    thresh = CrossingThresholds()
    w, h = 1000, 1000

    # Full body
    full_kps = _make_full_keypoints(450, 200, 550, 500)
    assert validate_body_visibility((450, 200, 550, 500), full_kps, [], w, h, thresh).is_full_body is True

    # Head-only keypoints (missing hips/knees/ankles)
    head_only = [(0.0, 0.0, 0.0)] * 17
    head_only[0] = (500, 220, 0.9)
    res_head = validate_body_visibility((450, 200, 550, 380), head_only, [], w, h, thresh)
    assert res_head.is_full_body is False
    assert "partial_body_missing" in res_head.reason

    # Legs-only keypoints (missing head & shoulders)
    legs_only = [(0.0, 0.0, 0.0)] * 17
    legs_only[13] = (490, 400, 0.9)
    legs_only[15] = (490, 490, 0.9)
    res_legs = validate_body_visibility((450, 350, 550, 500), legs_only, [], w, h, thresh)
    assert res_legs.is_full_body is False

    # Top-clipped against frame border
    clipped_kps = _make_full_keypoints(450, 5, 550, 305)
    res_clip = validate_body_visibility((450, 5, 550, 305), clipped_kps, [], w, h, thresh)
    assert res_clip.is_full_body is False
    assert "top" in res_clip.clipped_edges

    # Occluded by overlapping person box with missing legs
    partial_kps = list(full_kps)
    partial_kps[15] = (0.0, 0.0, 0.0)
    partial_kps[16] = (0.0, 0.0, 0.0)
    res_occ = validate_body_visibility((450, 200, 550, 500), partial_kps, [(440, 210, 560, 510)], w, h, thresh)
    assert res_occ.is_full_body is False
    assert res_occ.occluded is True


def test_partial_crossing_and_temporary_overlap_do_not_confirm() -> None:
    validator = FullBodyCrossingValidator(camera_id=2, camera_role=CameraRole.VAULT_ROOM)
    roi = _make_zone_roi(2)
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    t0 = datetime.utcnow()

    # Case 1: Only legs enter polygon (y2 inside [350..650], head at y1=180 outside!), then back out same side
    boxes_legs_only = [
        (460, 80, 540, 320),   # outside above
        (460, 150, 540, 410),  # legs enter, head still above 350!
        (460, 160, 540, 420),  # still partial overlap
        (460, 80, 540, 320),   # backs out same side
        (460, 60, 540, 300),
    ]
    all_events = []
    for i, box in enumerate(boxes_legs_only):
        p = _person(2, 1, box, _make_full_keypoints(*box))
        _, evs = validator.process_frame([p], roi, 1000, 1000, frame, t0 + timedelta(seconds=i), float(i))
        all_events.extend(evs)
    assert len(all_events) == 0

    # Case 2: Person crosses completely across zone while occluded (missing legs) -> UNCERTAIN, never CONFIRMED
    validator.reset()
    boxes_cross = [
        (460, 100, 540, 320),  # outside above
        (460, 380, 540, 620),  # inside
        (460, 390, 540, 630),  # inside
        (460, 700, 540, 920),  # outside below
        (460, 710, 540, 930),
    ]
    uncertain_events = []
    for i, box in enumerate(boxes_cross):
        kps = _make_full_keypoints(*box)
        kps[13] = (0.0, 0.0, 0.0)
        kps[15] = (0.0, 0.0, 0.0)
        kps[14] = (0.0, 0.0, 0.0)
        kps[16] = (0.0, 0.0, 0.0)
        p = _person(2, 2, box, kps)
        _, evs = validator.process_frame([p], roi, 1000, 1000, frame, t0 + timedelta(seconds=i), float(i))
        uncertain_events.extend(evs)
    assert len(uncertain_events) == 1
    assert uncertain_events[0].event_type == EventType.UNCERTAIN_CROSSING
    assert uncertain_events[0].event_status == EventStatus.UNCERTAIN
    assert uncertain_events[0].frame_snapshot is None


def test_full_body_state_machine_entry_exit_and_single_event_dedup() -> None:
    validator = FullBodyCrossingValidator(camera_id=2, camera_role=CameraRole.VAULT_ROOM)
    roi = _make_zone_roi(2)
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    t0 = datetime.utcnow()

    # Trajectory: approaching -> entering -> full body inside (2+ frames) -> cleared below
    traj = [
        (460, 60, 540, 290),   # outside above (approaching)
        (460, 120, 540, 340),  # approaching close
        (460, 240, 540, 480),  # entering polygon (head outside, legs inside)
        (460, 370, 540, 620),  # full body inside (frame 1)
        (460, 380, 540, 630),  # full body inside (frame 2 -> FULL_BODY_INSIDE)
        (460, 680, 540, 920),  # exiting outside below (frame 1)
        (460, 700, 540, 940),  # cleared below (frame 2 -> EVENT_REGISTERED!)
        (460, 690, 540, 930),  # jitter on destination side -> must NOT fire again!
    ]
    states = []
    emitted = []
    for i, box in enumerate(traj):
        p = _person(2, 7, box, _make_full_keypoints(*box))
        tracked, evs = validator.process_frame([p], roi, 1000, 1000, frame, t0 + timedelta(seconds=i * 0.2), float(i * 0.2))
        states.append(tracked[0].crossing_state)
        emitted.extend(evs)

    assert CrossingState.ENTERING_POLYGON in states
    assert CrossingState.FULL_BODY_INSIDE in states
    assert CrossingState.EVENT_REGISTERED in states
    assert len(emitted) == 1
    assert emitted[0].event_type == EventType.VAULT_ENTRY
    assert emitted[0].event_status == EventStatus.CONFIRMED
    assert emitted[0].full_body_validated is True
    assert emitted[0].direction == CrossingDirection.TOWARDS_VAULT
    assert emitted[0].frame_snapshot is not None

    # Wait past cooldown (5s) and walk in reverse direction -> VAULT_EXIT
    rev_traj = [
        (460, 700, 540, 940),  # outside below
        (460, 520, 540, 760),  # entering from vault side
        (460, 370, 540, 620),  # full body inside 1
        (460, 365, 540, 615),  # full body inside 2
        (460, 80, 540, 320),   # cleared outside above 1
        (460, 60, 540, 300),   # cleared outside above 2
    ]
    exit_emitted = []
    for j, box in enumerate(rev_traj):
        mono = 10.0 + j * 0.2
        p = _person(2, 7, box, _make_full_keypoints(*box))
        _, evs = validator.process_frame([p], roi, 1000, 1000, frame, t0 + timedelta(seconds=mono), mono)
        exit_emitted.extend(evs)

    assert len(exit_emitted) == 1
    assert exit_emitted[0].event_type == EventType.VAULT_EXIT
    assert exit_emitted[0].direction == CrossingDirection.AWAY_FROM_VAULT


def test_camera1_outside_room_approach_entry_attempt_and_exit() -> None:
    validator = FullBodyCrossingValidator(camera_id=1, camera_role=CameraRole.OUTSIDE_ROOM)
    roi = _make_zone_roi(1)
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    t0 = datetime.utcnow()

    # Approaching outside room polygon without entering does NOT trigger entry attempt
    approach_only = [
        (460, 120, 540, 320),
        (460, 130, 540, 330),
        (460, 140, 540, 340),
    ]
    st = []
    evs = []
    for i, box in enumerate(approach_only):
        p = _person(1, 3, box, _make_full_keypoints(*box))
        t_out, e_out = validator.process_frame([p], roi, 1000, 1000, frame, t0 + timedelta(seconds=i * 0.2), float(i) * 0.2)
        st.append(t_out[0].crossing_state)
        evs.extend(e_out)
    assert CrossingState.APPROACHING in st
    assert len(evs) == 0

    # Complete full-body crossing towards vault -> ENTRY_ATTEMPT
    cross_in = [
        (460, 370, 540, 620),
        (460, 380, 540, 630),
        (460, 680, 540, 920),
        (460, 700, 540, 940),
    ]
    evs_in = []
    for j, box in enumerate(cross_in):
        mono = 1.0 + j * 0.2
        p = _person(1, 3, box, _make_full_keypoints(*box))
        _, e_out = validator.process_frame([p], roi, 1000, 1000, frame, t0 + timedelta(seconds=mono), mono)
        evs_in.extend(e_out)
    assert len(evs_in) == 1
    assert evs_in[0].event_type == EventType.ENTRY_ATTEMPT

    # Reverse crossing away from vault -> OUTSIDE_EXIT
    cross_out = [
        (460, 700, 540, 940),
        (460, 380, 540, 630),
        (460, 370, 540, 620),
        (460, 80, 540, 320),
        (460, 60, 540, 300),
    ]
    evs_out = []
    for k, box in enumerate(cross_out):
        mono = 8.0 + k * 0.2
        p = _person(1, 3, box, _make_full_keypoints(*box))
        _, e_out = validator.process_frame([p], roi, 1000, 1000, frame, t0 + timedelta(seconds=mono), mono)
        evs_out.extend(e_out)
    assert len(evs_out) == 1
    assert evs_out[0].event_type == EventType.OUTSIDE_EXIT


def test_outside_polygon_arrival_duplicate_suppression_and_retrigger() -> None:
    from vault_monitor.roi.line_crossing import OutsidePolygonArrivalValidator

    validator = OutsidePolygonArrivalValidator(
        camera_id=1,
        thresholds=CrossingThresholds(
            outside_arrival_overlap_ratio=0.85,
            outside_min_frames=2,
            outside_retrigger_exit_frames=2,
            duplicate_prevention_seconds=1.0,
        ),
        require_pose=False,
    )
    roi = _make_zone_roi(1)  # x in [0.25..0.75], y in [0.35..0.65]
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    t0 = datetime.utcnow()

    # Partial overlap -> no trigger; 2+ frames fully inside -> ONE OUTSIDE ARRIVAL; staying inside -> NO duplicate
    seq = [
        (460, 100, 540, 300),  # outside
        (460, 220, 540, 440),  # partial
        (460, 380, 540, 620),  # full inside frame 1
        (460, 390, 540, 630),  # full inside frame 2 -> TRIGGER #1
        (460, 395, 540, 635),  # still inside (2s later) -> suppressed!
        (460, 385, 540, 625),  # still inside -> suppressed!
        (460, 100, 540, 300),  # left polygon frame 1
        (460, 90, 540, 290),   # left polygon frame 2 -> re-armed!
        (460, 380, 540, 620),  # re-enters frame 1
        (460, 385, 540, 625),  # re-enters frame 2 -> TRIGGER #2
    ]
    fired = []
    for i, box in enumerate(seq):
        p = _person(1, 5, box, None)
        _, evs = validator.process_frame([p], roi, 1000, 1000, frame, t0 + timedelta(seconds=i), float(i))
        fired.extend(evs)

    assert len(fired) == 2
    assert all(e.event_type == EventType.OUTSIDE_ARRIVAL for e in fired)
    assert all(e.frame_snapshot is not None for e in fired)


def test_inside_dual_line_crossing_direction_and_multi_person() -> None:
    from vault_monitor.models.schemas import Camera2LinesSchema, VirtualLineSchema
    from vault_monitor.roi.line_crossing import InsideLineCrossingEngine

    engine = InsideLineCrossingEngine(
        camera_id=2,
        thresholds=CrossingThresholds(
            line_deadband_px=10.0,
            doorway_confirm_frames=2,
            doorway_cancel_frames=3,
            duplicate_prevention_seconds=1.0,
        ),
    )
    doorway = PolygonROISchema(
        camera_id=2,
        points=[
            PolygonPoint(x=0.2, y=0.30),
            PolygonPoint(x=0.8, y=0.30),
            PolygonPoint(x=0.8, y=0.75),
            PolygonPoint(x=0.2, y=0.75),
        ],
    )
    lines_cfg = Camera2LinesSchema(
        camera_id=2,
        outer_line=VirtualLineSchema(name="OUTER_LINE", x1=0.2, y1=0.35, x2=0.8, y2=0.35, direction_dx=0.0, direction_dy=1.0),
        inner_line=VirtualLineSchema(name="INNER_LINE", x1=0.2, y1=0.70, x2=0.8, y2=0.70, direction_dx=0.0, direction_dy=1.0),
    )
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    t0 = datetime.utcnow()

    # Person 1: Outside (250) -> Outer (420) -> Doorway (580) -> Inner (740) -> Inside confirm (780) -> VAULT ENTRY
    # Person 2: Inside (800) -> Inner (620) -> Doorway (480) -> Outer (300) -> Outside confirm (260) -> VAULT EXIT
    # Person 3: Starts Outside (260), steps into doorway (420) and reverses back Outside (260) -> Cancelled, NO event!
    steps = [
        [_person(2, 1, (300, 100, 380, 250), None), _person(2, 2, (600, 620, 680, 800), None), _person(2, 3, (450, 100, 530, 260), None)],
        [_person(2, 1, (300, 240, 380, 420), None), _person(2, 2, (600, 440, 680, 620), None), _person(2, 3, (450, 240, 530, 420), None)],
        [_person(2, 1, (300, 400, 380, 580), None), _person(2, 2, (600, 300, 680, 480), None), _person(2, 3, (450, 250, 530, 430), None)],
        [_person(2, 1, (300, 560, 380, 740), None), _person(2, 2, (600, 120, 680, 300), None), _person(2, 3, (450, 100, 530, 260), None)],
        [_person(2, 1, (300, 600, 380, 780), None), _person(2, 2, (600, 80, 680, 260), None), _person(2, 3, (450, 80, 530, 240), None)],
    ]
    events = []
    for i, people in enumerate(steps):
        _, evs = engine.process_frame(people, lines_cfg, 1000, 1000, frame, t0 + timedelta(seconds=i), float(i), roi=doorway)
        events.extend(evs)

    assert len(events) == 2
    by_track = {e.track_id: e.event_type for e in events}
    assert by_track[1] == EventType.VAULT_ENTRY
    assert by_track[2] == EventType.VAULT_EXIT
    assert 3 not in by_track


def test_polygon_gated_line_crossing_ignores_passersby(tmp_path) -> None:
    from vault_monitor.config import RuntimeConfig
    from vault_monitor.models.schemas import Camera2LinesSchema, PersonDetection, ROIConfigSchema, VirtualLineSchema
    from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
    from vault_monitor.roi.line_crossing import InsideLineCrossingEngine

    doorway = PolygonROISchema(
        camera_id=1,
        points=[
            PolygonPoint(x=0.25, y=0.30),
            PolygonPoint(x=0.75, y=0.30),
            PolygonPoint(x=0.75, y=0.72),
            PolygonPoint(x=0.25, y=0.72),
        ],
    )
    lines_cfg = Camera2LinesSchema(
        camera_id=1,
        outer_line=VirtualLineSchema(name="OUTER_LINE", x1=0.05, y1=0.35, x2=0.95, y2=0.35, direction_dx=0.0, direction_dy=1.0),
        inner_line=VirtualLineSchema(name="INNER_LINE", x1=0.05, y1=0.68, x2=0.95, y2=0.68, direction_dx=0.0, direction_dy=1.0),
    )
    engine = InsideLineCrossingEngine(
        camera_id=1,
        thresholds=CrossingThresholds(line_deadband_px=10.0, doorway_confirm_frames=2, duplicate_prevention_seconds=1.0),
        entry_event_type=EventType.OUTSIDE_ENTRY,
        exit_event_type=EventType.OUTSIDE_EXIT,
    )
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    t0 = datetime.utcnow()

    # Track 1 traverses doorway at x=450..550; Track 2 (passerby at x=60..140 outside doorway polygon) traverses same y -> IGNORED!
    events = []
    frames = [
        [_person(1, 1, (450, 80, 550, 240), None), _person(1, 2, (60, 80, 140, 240), None)],
        [_person(1, 1, (450, 240, 550, 420), None), _person(1, 2, (60, 240, 140, 420), None)],
        [_person(1, 1, (450, 380, 550, 560), None), _person(1, 2, (60, 380, 140, 560), None)],
        [_person(1, 1, (450, 560, 550, 740), None), _person(1, 2, (60, 560, 140, 740), None)],
        [_person(1, 1, (450, 600, 550, 780), None), _person(1, 2, (60, 600, 140, 780), None)],
        [_person(1, 1, (450, 440, 550, 620), None), _person(1, 2, (60, 440, 140, 620), None)],
        [_person(1, 1, (450, 270, 550, 450), None), _person(1, 2, (60, 270, 140, 450), None)],
        [_person(1, 1, (450, 100, 550, 260), None), _person(1, 2, (60, 100, 140, 260), None)],
        [_person(1, 1, (450, 70, 550, 220), None), _person(1, 2, (60, 70, 140, 220), None)],
    ]
    for i, people in enumerate(frames):
        _, evs = engine.process_frame(people, lines_cfg, 1000, 1000, frame, t0 + timedelta(seconds=i * 2), float(i * 2), roi=doorway)
        events.extend(evs)

    assert [e.event_type for e in events] == [EventType.OUTSIDE_ENTRY, EventType.OUTSIDE_EXIT]
    assert all(e.track_id == 1 for e in events)

    # Full coordinator integration on Cam 1 (640x480) with Doorway Polygon + Outer/Inner lines
    cfg = RuntimeConfig()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.crossing.outside_min_frames = 2
    cfg.crossing.outside_arrival_overlap_ratio = 0.70
    cfg.crossing.line_deadband_px = 8.0
    cfg.crossing.doorway_confirm_frames = 2
    cfg.crossing.duplicate_prevention_seconds = 0.5

    class _Det:
        def __init__(self, seq):
            self.seq = seq
            self.idx = 0

        def detect(self, _f):
            bxs = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            return [PersonDetection(bbox=b, confidence=0.94) for b in bxs]

    _entry_exit_ys = [120, 140, 185, 240, 300, 365, 385, 390, 390, 375, 355, 332, 308, 280, 250, 215, 180, 150, 128, 110]
    cam1_seq = [
        [(10, 80, 70, 210)],
        [(10, 140, 70, 270)],
        [(10, 220, 70, 350)],
        [],
        *[[(260, max(0, y - 130), 360, y)] for y in _entry_exit_ys],
    ]
    coord = VaultSystemCoordinator(config=cfg, detector_override=_Det(cam1_seq))
    coord.polygon_manager.save_full_roi_config(
        ROIConfigSchema(
            camera_id=1,
            roi_type="COMBINED",
            polygon_points=[
                PolygonPoint(x=0.25, y=0.30),
                PolygonPoint(x=0.75, y=0.30),
                PolygonPoint(x=0.75, y=0.75),
                PolygonPoint(x=0.25, y=0.75),
            ],
            outer_line=VirtualLineSchema(name="OUTER_LINE", x1=0.20, y1=0.35, x2=0.80, y2=0.35, direction_dx=0.0, direction_dy=1.0),
            inner_line=VirtualLineSchema(name="INNER_LINE", x1=0.20, y1=0.70, x2=0.80, y2=0.70, direction_dx=0.0, direction_dy=1.0),
        )
    )

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(4):
        coord.workers[1].process_single_frame(img, "Outside", t0 + timedelta(seconds=i * 0.2), now_mono=float(i) * 0.2)
    assert coord.occupancy_engine.get_summary()["outside_room_occupancy"] == 0
    assert coord.db.list_events(camera_id=1) == []

    for i in range(4, len(cam1_seq)):
        coord.workers[1].process_single_frame(img, "Outside", t0 + timedelta(seconds=1.0 + i * 0.4), now_mono=1.0 + float(i) * 0.4)

    cam1_types = {e.event_type for e in coord.db.list_events(camera_id=1)}
    assert EventType.OUTSIDE_ENTRY in cam1_types
    assert EventType.OUTSIDE_EXIT in cam1_types
    summary = coord.occupancy_engine.get_summary()
    assert summary["people_currently_inside"] == 0
    assert summary["outside_entries_today"] >= 1
    assert summary["outside_exits_today"] >= 1


def test_doorway_8_mandatory_scenarios() -> None:
    """Tests all 8 Section-8 false-event suppression & sequential traversal scenarios."""
    from vault_monitor.models.schemas import Camera2LinesSchema, CrossingState, ROIConfigSchema, VirtualLineSchema
    from vault_monitor.roi.line_crossing import InsideLineCrossingEngine

    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    roi_cfg = ROIConfigSchema(
        camera_id=2,
        roi_type="COMBINED",
        polygon_points=[
            PolygonPoint(x=0.30, y=0.30),
            PolygonPoint(x=0.70, y=0.30),
            PolygonPoint(x=0.70, y=0.70),
            PolygonPoint(x=0.30, y=0.70),
        ],
        inside_region=[
            PolygonPoint(x=0.05, y=0.70),
            PolygonPoint(x=0.95, y=0.70),
            PolygonPoint(x=0.95, y=0.98),
            PolygonPoint(x=0.05, y=0.98),
        ],
        outside_region=[
            PolygonPoint(x=0.05, y=0.02),
            PolygonPoint(x=0.95, y=0.02),
            PolygonPoint(x=0.95, y=0.30),
            PolygonPoint(x=0.05, y=0.30),
        ],
        outer_line=VirtualLineSchema(name="OUTER_LINE", x1=0.30, y1=0.35, x2=0.70, y2=0.35, direction_dx=0.0, direction_dy=1.0),
        inner_line=VirtualLineSchema(name="INNER_LINE", x1=0.30, y1=0.68, x2=0.70, y2=0.68, direction_dx=0.0, direction_dy=1.0),
    )
    lines_cfg = Camera2LinesSchema(camera_id=2, outer_line=roi_cfg.outer_line, inner_line=roi_cfg.inner_line)

    def _run(seq_per_frame: list[list[tuple[int, float]]], gap_sec: float = 0.5, **kw) -> list:
        eng = InsideLineCrossingEngine(
            camera_id=2,
            thresholds=CrossingThresholds(
                line_deadband_px=10.0,
                doorway_confirm_frames=2,
                doorway_cancel_frames=2,
                occlusion_grace_seconds=6.0,
                duplicate_prevention_seconds=0.8,
            ),
        )
        t0 = datetime.utcnow()
        out = []
        t_cur = 0.0
        for step_idx, frame_items in enumerate(seq_per_frame):
            if step_idx in kw.get("custom_times", {}):
                t_cur = kw["custom_times"][step_idx]
            else:
                t_cur += gap_sec
            ppl = [_person(2, tid, (450, y2 - 200, 550, y2), None) for tid, y2 in frame_items]
            _, evs = eng.process_frame(ppl, lines_cfg, 1000, 1000, frame, t0 + timedelta(seconds=t_cur), t_cur, roi_cfg=roi_cfg)
            out.extend(evs)
        return out, eng

    # 1. Person walks inside vault (even far across vault y=800->920->750) -> NO EXIT
    evs1, _ = _run([[(1, 800)], [(1, 880)], [(1, 920)], [(1, 760)]])
    assert evs1 == []

    # 2. Person sits/jitters near doorway inner edge (y2 oscillating around 715..735) -> NO EXIT
    evs2, _ = _run([[(2, 735)], [(2, 715)], [(2, 730)], [(2, 710)], [(2, 725)]])
    assert evs2 == []

    # 3. Person approaches door, steps into doorway (Inner Line 680 -> 580), and returns Inside -> Cancelled, NO EXIT
    #    and from Outside steps into doorway (Outer Line 350 -> 440) and returns Outside -> Cancelled, NO ENTRY
    evs3a, eng3a = _run([[(3, 760)], [(3, 580)], [(3, 520)], [(3, 740)], [(3, 780)]])
    assert evs3a == []
    assert eng3a.get_track_states()[3] == CrossingState.INSIDE

    evs3b, eng3b = _run([[(4, 220)], [(4, 440)], [(4, 500)], [(4, 260)], [(4, 200)]])
    assert evs3b == []
    assert eng3b.get_track_states()[4] == CrossingState.OUTSIDE

    # 4. Person completely exits (Inside -> Inner -> Doorway -> Outer -> 2 frames Outside) -> 1 VAULT EXIT
    evs4, eng4 = _run([[(5, 760)], [(5, 580)], [(5, 450)], [(5, 280)], [(5, 240)]])
    assert [e.event_type for e in evs4] == [EventType.VAULT_EXIT]
    assert eng4.get_track_states()[5] in (CrossingState.EXIT_CONFIRMED, CrossingState.OUTSIDE)

    # 5. Person completely enters (Outside -> Outer -> Doorway -> Inner -> 2 frames Inside) -> 1 VAULT ENTRY
    evs5, eng5 = _run([[(6, 220)], [(6, 440)], [(6, 560)], [(6, 740)], [(6, 780)]])
    assert [e.event_type for e in evs5] == [EventType.VAULT_ENTRY]
    assert eng5.get_track_states()[6] == CrossingState.INSIDE

    # 6. Two people cross simultaneously in opposite directions -> tracked independently
    evs6, _ = _run([
        [(10, 220), (20, 760)],
        [(10, 440), (20, 580)],
        [(10, 560), (20, 450)],
        [(10, 740), (20, 280)],
        [(10, 780), (20, 240)],
    ])
    assert {e.track_id: e.event_type for e in evs6} == {10: EventType.VAULT_ENTRY, 20: EventType.VAULT_EXIT}

    together, _ = _run([[(10,y), (20,y)] for y in (780, 580, 450, 280, 240, 210)])
    assert sorted((e.track_id, e.event_type) for e in together) == [
        (10, EventType.VAULT_EXIT), (20, EventType.VAULT_EXIT)]

    # 7a. Temporary occlusion inside vault (missing 2.5s < 6s grace) -> preserves INSIDE, NO false exit
    evs7a, eng7a = _run(
        [[(30, 780)], [], [], [(30, 750)], [(30, 790)]],
        custom_times={0: 0.0, 1: 1.0, 2: 2.0, 3: 2.5, 4: 3.0},
    )
    assert evs7a == []
    assert eng7a.get_track_states()[30] == CrossingState.INSIDE

    # 7b. Track spawns mid-doorway after obstruction and exits to Inside -> no false incomplete ENTRY
    evs7b, _ = _run([[(31, 500)], [(31, 560)], [(31, 740)], [(31, 780)]])
    assert evs7b == []

    # 8. Repeated Enter -> Exit -> Enter -> Exit by same Track 40 -> 4 events (2 ENTRY, 2 EXIT)
    evs8, _ = _run(
        [
            [(40, 220)], [(40, 440)], [(40, 560)], [(40, 740)], [(40, 780)],  # Entry #1
            [(40, 580)], [(40, 450)], [(40, 280)], [(40, 240)],               # Exit #1
            [(40, 440)], [(40, 560)], [(40, 740)], [(40, 780)],               # Entry #2
            [(40, 580)], [(40, 450)], [(40, 280)], [(40, 240)],               # Exit #2
        ],
        gap_sec=0.5,
    )
    assert [e.event_type for e in evs8] == [
        EventType.VAULT_ENTRY,
        EventType.VAULT_EXIT,
        EventType.VAULT_ENTRY,
        EventType.VAULT_EXIT,
    ]


def test_dual_camera_cross_verification_different_track_ids(tmp_path) -> None:
    """Cam 1 doorway candidate (track_id=5) links outside arrival/snapshot into Cam 2 entry (track_id=42)."""
    from vault_monitor.config import RuntimeConfig
    from vault_monitor.models.schemas import ROIConfigSchema, VirtualLineSchema
    from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
    from vault_monitor.models.schemas import PersonDetection

    cfg = RuntimeConfig()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.crossing.line_deadband_px = 8.0
    cfg.crossing.doorway_confirm_frames = 2
    cfg.crossing.duplicate_prevention_seconds = 0.5

    cam1_seq = [
        [(280, 10, 360, 120)],
        [(280, 20, 360, 140)],
        [(280, 55, 360, 185)],
        [(280, 110, 360, 240)],
        [(280, 170, 360, 300)],
        [(280, 235, 360, 365)],
        [(280, 255, 360, 385)],
    ]
    cam2_seq = [
        [(200, 10, 280, 120)],
        [(200, 20, 280, 140)],
        [(200, 55, 280, 185)],
        [(200, 110, 280, 240)],
        [(200, 170, 280, 300)],
        [(200, 235, 280, 365)],
        [(200, 255, 280, 385)],
    ]

    class _Det:
        def __init__(self, seq):
            self.seq = seq
            self.idx = 0

        def detect(self, _f):
            bxs = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            return [PersonDetection(bbox=b, confidence=0.95) for b in bxs]

    coord = VaultSystemCoordinator(config=cfg)
    coord.workers[1].detector = _Det(cam1_seq)
    coord.workers[2].detector = _Det(cam2_seq)

    for cid in (1, 2):
        coord.polygon_manager.save_full_roi_config(
            ROIConfigSchema(
                camera_id=cid,
                roi_type="COMBINED",
                polygon_points=[
                    PolygonPoint(x=0.25, y=0.30),
                    PolygonPoint(x=0.75, y=0.30),
                    PolygonPoint(x=0.75, y=0.75),
                    PolygonPoint(x=0.25, y=0.75),
                ],
                outer_line=VirtualLineSchema(name="OUTER_LINE", x1=0.20, y1=0.35, x2=0.80, y2=0.35, direction_dx=0.0, direction_dy=1.0),
                inner_line=VirtualLineSchema(name="INNER_LINE", x1=0.20, y1=0.70, x2=0.80, y2=0.70, direction_dx=0.0, direction_dy=1.0),
            )
        )

    img = np.tile((np.arange(640, dtype=np.uint8) % 16 * 15)[None, :, None], (480, 1, 3))  # repeatable texture for OSNet
    t0 = datetime.utcnow()
    # Cam 1 registers candidate first, then Cam 2 confirms VAULT ENTRY 1.5s later with independent track ID
    for i in range(7):
        coord.workers[1].process_single_frame(img, "Outside", t0 + timedelta(seconds=i * 0.2), now_mono=float(i) * 0.2)
    for i in range(7):
        coord.workers[2].process_single_frame(img, "Vault", t0 + timedelta(seconds=1.5 + i * 0.2), now_mono=1.5 + float(i) * 0.2)

    sessions = coord.db.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].outside_arrival_time is not None
    assert sessions[0].outside_snapshot_path is not None
    assert sessions[0].entry_snapshot_path is not None


def test_tall_doorway_and_fast_stride_with_overlapping_regions() -> None:
    """Tall doorway frame overlapping Outside region + narrow threshold lines works cleanly for entry/exit."""
    from vault_monitor.models.schemas import Camera2LinesSchema, ROIConfigSchema, VirtualLineSchema
    from vault_monitor.roi.line_crossing import InsideLineCrossingEngine

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi_cfg = ROIConfigSchema(
        camera_id=2,
        roi_type="COMBINED",
        polygon_points=[
            PolygonPoint(x=0.287, y=0.0),
            PolygonPoint(x=0.315, y=0.736),
            PolygonPoint(x=0.427, y=0.848),
            PolygonPoint(x=0.408, y=0.0),
        ],
        inside_region=[
            PolygonPoint(x=0.01, y=0.75),
            PolygonPoint(x=0.99, y=0.75),
            PolygonPoint(x=0.99, y=0.99),
            PolygonPoint(x=0.01, y=0.99),
        ],
        outside_region=[
            PolygonPoint(x=0.290, y=0.0),
            PolygonPoint(x=0.319, y=0.719),
            PolygonPoint(x=0.422, y=0.809),
            PolygonPoint(x=0.408, y=0.0),
        ],
        outer_line=VirtualLineSchema(name="OUTER_LINE", x1=0.317, y1=0.715, x2=0.418, y2=0.804, direction_dx=0.66, direction_dy=-0.75),
        inner_line=VirtualLineSchema(name="INNER_LINE", x1=0.301, y1=0.753, x2=0.425, y2=0.884, direction_dx=-0.73, direction_dy=0.69),
    )
    lines_cfg = Camera2LinesSchema(camera_id=2, outer_line=roi_cfg.outer_line, inner_line=roi_cfg.inner_line)
    eng = InsideLineCrossingEngine(
        camera_id=2,
        thresholds=CrossingThresholds(line_deadband_px=8.0, doorway_confirm_frames=2, duplicate_prevention_seconds=0.5),
    )
    t0 = datetime.utcnow()

    def _run_norm(tid: int, norm_pts: list[tuple[float, float]]) -> list:
        out = []
        for idx, (nx, ny) in enumerate(norm_pts):
            px, py = nx * 1280.0, ny * 720.0
            p = _person(tid, tid, (px - 40.0, py - 200.0, px + 40.0, py), None)
            _, evs = eng.process_frame([p], lines_cfg, 1280, 720, frame, t0 + timedelta(seconds=idx * 0.5), idx * 0.5, roi_cfg=roi_cfg)
            out.extend(evs)
        return out

    evs_enter = _run_norm(1, [(0.36, 0.65), (0.36, 0.72), (0.36, 0.785), (0.36, 0.85), (0.36, 0.90)])
    assert [e.event_type for e in evs_enter] == [EventType.VAULT_ENTRY]
    assert evs_enter[0].frame_snapshot is not None

    evs_fast = _run_norm(2, [(0.36, 0.65), (0.36, 0.72), (0.36, 0.86), (0.36, 0.92)])
    assert [e.event_type for e in evs_fast] == [EventType.VAULT_ENTRY]

    evs_exit = _run_norm(1, [(0.36, 0.90), (0.36, 0.85), (0.36, 0.785), (0.36, 0.70), (0.36, 0.60)])
    assert [e.event_type for e in evs_exit] == [EventType.VAULT_EXIT]

    evs_inside = _run_norm(3, [(0.36, 0.90), (0.20, 0.85), (0.15, 0.60), (0.20, 0.85), (0.36, 0.90)])
    assert evs_inside == []


def test_region_only_doorway_traversal_without_lines() -> None:
    """Doorway + Outside Region + Inside Region works cleanly even without Outer/Inner lines drawn."""
    from vault_monitor.models.schemas import Camera2LinesSchema, ROIConfigSchema
    from vault_monitor.roi.line_crossing import InsideLineCrossingEngine

    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    roi_cfg = ROIConfigSchema(
        camera_id=2,
        roi_type="POLYGON",
        polygon_points=[
            PolygonPoint(x=0.30, y=0.35),
            PolygonPoint(x=0.70, y=0.35),
            PolygonPoint(x=0.70, y=0.65),
            PolygonPoint(x=0.30, y=0.65),
        ],
        outside_region=[
            PolygonPoint(x=0.10, y=0.05),
            PolygonPoint(x=0.90, y=0.05),
            PolygonPoint(x=0.90, y=0.35),
            PolygonPoint(x=0.10, y=0.35),
        ],
        inside_region=[
            PolygonPoint(x=0.10, y=0.65),
            PolygonPoint(x=0.90, y=0.65),
            PolygonPoint(x=0.90, y=0.95),
            PolygonPoint(x=0.10, y=0.95),
        ],
    )
    lines_cfg = Camera2LinesSchema(camera_id=2)
    eng = InsideLineCrossingEngine(
        camera_id=2,
        thresholds=CrossingThresholds(doorway_confirm_frames=2, doorway_cancel_frames=2, duplicate_prevention_seconds=0.5),
    )
    t0 = datetime.utcnow()

    def _run_y(tid: int, ys: list[float]) -> list:
        out = []
        for idx, y2 in enumerate(ys):
            p = _person(tid, tid, (460.0, y2 - 180.0, 540.0, y2), None)
            _, evs = eng.process_frame([p], lines_cfg, 1000, 1000, frame, t0 + timedelta(seconds=idx * 0.5), idx * 0.5, roi_cfg=roi_cfg)
            out.extend(evs)
        return out

    # Walk inside vault only -> 0 events
    assert _run_y(1, [750, 820, 900, 720]) == []
    # Enter doorway from Inside and turn back Inside -> 0 events
    assert _run_y(2, [760, 500, 480, 740, 800]) == []
    # Full Entry (Outside -> Doorway -> 2 frames Inside)
    assert [e.event_type for e in _run_y(3, [200, 500, 720, 780])] == [EventType.VAULT_ENTRY]
    # Full Exit (Inside -> Doorway -> 2 frames Outside)
    assert [e.event_type for e in _run_y(3, [760, 500, 250, 200])] == [EventType.VAULT_EXIT]


def test_person_inside_region_off_diagonal_line_shows_inside() -> None:
    """A person sitting/walking anywhere inside Inside Region must show INSIDE even off diagonal line extension."""
    from vault_monitor.models.schemas import Camera2LinesSchema, CrossingState, ROIConfigSchema, VirtualLineSchema
    from vault_monitor.roi.line_crossing import InsideLineCrossingEngine

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi_cfg = ROIConfigSchema(
        camera_id=2,
        roi_type="COMBINED",
        polygon_points=[
            PolygonPoint(x=0.287, y=0.0),
            PolygonPoint(x=0.315, y=0.736),
            PolygonPoint(x=0.427, y=0.848),
            PolygonPoint(x=0.408, y=0.0),
        ],
        inside_region=[
            PolygonPoint(x=0.272, y=0.0),
            PolygonPoint(x=0.007, y=0.001),
            PolygonPoint(x=0.001, y=0.996),
            PolygonPoint(x=0.996, y=0.996),
            PolygonPoint(x=0.997, y=0.0),
            PolygonPoint(x=0.416, y=0.001),
            PolygonPoint(x=0.428, y=0.890),
            PolygonPoint(x=0.308, y=0.745),
        ],
        outside_region=[
            PolygonPoint(x=0.319, y=0.719),
            PolygonPoint(x=0.422, y=0.809),
            PolygonPoint(x=0.408, y=0.001),
            PolygonPoint(x=0.290, y=0.0),
        ],
        outer_line=VirtualLineSchema(name="OUTER_LINE", x1=0.317, y1=0.715, x2=0.418, y2=0.804, direction_dx=0.66, direction_dy=-0.75),
        inner_line=VirtualLineSchema(name="INNER_LINE", x1=0.301, y1=0.753, x2=0.425, y2=0.884, direction_dx=-0.73, direction_dy=0.69),
    )
    lines_cfg = Camera2LinesSchema(camera_id=2, outer_line=roi_cfg.outer_line, inner_line=roi_cfg.inner_line)
    eng = InsideLineCrossingEngine(camera_id=2, thresholds=CrossingThresholds(line_deadband_px=8.0, doorway_confirm_frames=2))
    t0 = datetime.utcnow()

    # Person 10 starts directly on right side of Vault (inside_region, where infinite d_inner < 0!) -> must be INSIDE
    for idx, (nx, ny) in enumerate([(0.65, 0.70), (0.72, 0.55), (0.60, 0.80)]):
        p = _person(2, 10, (nx * 1280 - 40, ny * 720 - 200, nx * 1280 + 40, ny * 720), None)
        tracked, evs = eng.process_frame([p], lines_cfg, 1280, 720, frame, t0 + timedelta(seconds=idx * 0.5), idx * 0.5, roi_cfg=roi_cfg)
        assert tracked[0].crossing_state == CrossingState.INSIDE
        assert evs == []

    # Person 11 enters through doorway then walks diagonally into right half -> VAULT ENTRY & remains INSIDE
    evs_11 = []
    for idx, (nx, ny) in enumerate([(0.36, 0.65), (0.36, 0.72), (0.36, 0.785), (0.38, 0.86), (0.55, 0.78), (0.70, 0.65)]):
        p = _person(2, 11, (nx * 1280 - 40, ny * 720 - 200, nx * 1280 + 40, ny * 720), None)
        tracked, evs = eng.process_frame([p], lines_cfg, 1280, 720, frame, t0 + timedelta(seconds=5.0 + idx * 0.5), 5.0 + idx * 0.5, roi_cfg=roi_cfg)
        evs_11.extend(evs)
    assert [e.event_type for e in evs_11] == [EventType.VAULT_ENTRY]
    assert eng.get_track_states()[11] == CrossingState.INSIDE
