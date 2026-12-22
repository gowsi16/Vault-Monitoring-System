from datetime import datetime, timedelta

import numpy as np

from vault_monitor.ai.identity import Registry
from vault_monitor.models.schemas import (TrackedPerson, CrossingState, CrossingResult,
    CrossingDirection, EventType, EventStatus)
from test_occupancy_and_alerts import _make_coord


def person(track, x):
    return TrackedPerson(2, track, (x, 0, x+40, 100), .95, crossing_state=CrossingState.INSIDE)


def encode(crop):
    # Identical clothing descriptors, distinguishable deep features.
    return np.eye(3)[crop[0,0,0]], np.ones(1), "Shirt Blue | Pant Black"


frame = np.zeros((120, 240, 3), np.uint8)
frame[:, 80:160] = 1


def test_overlap_loss_and_reassignment():
    registry = Registry(encode)
    pair = [person(1,0),person(2,80)]
    observe = lambda people,t: registry.observe(people,frame,t,set())
    assert not observe(pair,0)
    assert [p.number for p in observe(pair,.2).values()] == [1,2]
    assert not observe([person(1,50),person(2,54)],.4)
    assert not observe([],.6)
    changed = [person(8,80),person(9,0)]
    assert not observe(changed,.8)
    assert [p.number for p in observe(changed,1).values()] == [2,1]
    assert not observe([person(9,0),person(7,40)],1.2).get(7)
    assert not observe([person(9,0),person(7,40)],1.4).get(7)


def test_person_two_exit_and_unknown_does_not_close_person_one(tmp_path):
    coord = _make_coord(tmp_path)
    mgr = coord.event_manager
    mgr.registries[2].encode = encode
    start = datetime.utcnow()
    def feed(t, people, exit_id=None):
        ts = start + timedelta(seconds=t)
        events = [] if not exit_id else [CrossingResult(
            2,exit_id,EventType.VAULT_EXIT,EventStatus.CONFIRMED,CrossingDirection.EXIT,
            .95,True,"doorway",CrossingState.EXIT_CONFIRMED,ts,people[-1].bbox,frame_snapshot=frame)]
        mgr.process_people(2,"Vault",people,frame,t,ts,events,None,True)
    for t in (0,.2):
        feed(t,[person(1,0),person(2,80)])
    assert len(coord.db.get_active_sessions()) == 2
    for t in (.4,.6):
        feed(t,[person(1,0),person(22,80)])
    feed(1,[person(1,0),person(22,80)],22)
    active = coord.db.get_active_sessions()
    assert len(active)==1 and active[0].notes.startswith("PERSON 01")
    exited = next(s for s in coord.db.list_sessions() if s.status=="EXITED")
    assert exited.notes.startswith("PERSON 02") and exited.exit_snapshot_path
    feed(2,[person(1,0),person(3,5)],1)
    assert len(coord.db.get_active_sessions())==1
    assert "UNCERTAIN" in coord.db.list_events()[0].validation_notes
    # The outside worker confirms the same trajectory later, under an unrelated ID.
    mgr.registries[1].encode = encode
    for t in (3,4):
        ts = start + timedelta(seconds=t)
        outside = person(77,80)
        outside.camera_id = 1
        events = [] if t==3 else [CrossingResult(
            1,77,EventType.OUTSIDE_EXIT,EventStatus.CONFIRMED,CrossingDirection.EXIT,
            .95,True,"doorway",CrossingState.EXIT_CONFIRMED,ts,outside.bbox,frame_snapshot=frame)]
        mgr.process_people(1,"Outside",[outside],frame,t,ts,events,None,True)
    assert "VERIFIED Cam1 event" in coord.db.get_event(exited.exit_event_id).validation_notes


def test_obstructed_track_survives_weak_box_without_starting_a_new_one():
    from vault_monitor.ai.tracker import CameraTracker
    from vault_monitor.models.schemas import PersonDetection
    tracker = CameraTracker(1)
    first = tracker.update([PersonDetection((50,10,120,118),.91)], frame, minimum_confidence=.45)
    assert len(first)==1
    for dx in (2,4,6):
        found = tracker.update([PersonDetection((50+dx,10,120+dx,125),.22),
                                PersonDetection((160,5,220,90),.35)], frame, minimum_confidence=.45)
        assert [p.track_id for p in found] == [first[0].track_id]
        assert found[0].bbox[3] <= frame.shape[0]


def test_unverified_entry_cannot_take_over_prior_open_track(tmp_path):
    coord = _make_coord(tmp_path)
    mgr = coord.event_manager
    registry = mgr.registries[2]
    registry.encode = encode
    start = datetime.utcnow()
    def feed(t, people, entry=False):
        ts = start + timedelta(seconds=t)
        events = [] if not entry else [CrossingResult(
            2,101,EventType.VAULT_ENTRY,EventStatus.CONFIRMED,CrossingDirection.ENTRY,
            .95,True,"doorway",CrossingState.INSIDE,ts,people[0].bbox,frame_snapshot=frame)]
        mgr.process_people(2,"Vault",people,frame,t,ts,events,None,True)
    feed(0,[person(1,0)])
    feed(.2,[person(1,0)])
    feed(6,[])
    feed(7,[person(101,0),person(55,5)],True)
    feed(8,[person(101,0)])
    feed(9,[person(101,0)])
    assert sorted(s.track_id for s in coord.db.get_active_sessions()) == [1,101]
    assert not coord.db.bind_person(coord.db.get_active_sessions()[0].id,101,"PERSON 01")
    feed(10,[person(101,0),person(55,5)],True)
    assert len(coord.db.get_active_sessions()) == 2
    assert "REVIEW" in coord.db.list_events()[0].validation_notes


def test_person_card_reference_thumbnail_captured_and_displayed(tmp_path):
    """Startup inside occupant & new entries get cropped reference photos without affecting event snapshot counts."""
    import os
    import cv2
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.views.dashboard_view import DashboardView

    qt_app = QApplication.instance() or QApplication([])
    coord = _make_coord(tmp_path)
    mgr = coord.event_manager
    mgr.registries[2].encode = encode
    ts = datetime.utcnow()
    rgb_frame = np.full((180, 320, 3), 2, np.uint8)
    # Initial occupant present at startup (2 frames to bind Profile) -> no VAULT ENTRY event, yet ref image saved!
    for idx in range(2):
        mgr.process_people(2, "Vault", [person(1, 20)], rgb_frame, float(idx), ts, [], None, True)
    sessions = coord.db.get_active_sessions()
    assert len(sessions) == 1
    ref_path = mgr.get_person_reference_path(sessions[0].id)
    assert ref_path is not None and np.all(cv2.imread(ref_path) == 2)
    # Must NOT pollute event snapshots DB table or gallery event files
    assert coord.db.list_snapshots() == []
    assert coord.snapshot_manager.list_snapshot_files() == []

    dash = DashboardView(coord)
    dash.refresh_data()
    assert dash.person_cards.count() == 1
    item = dash.person_cards.item(0)
    assert not item.icon().isNull()
    assert item.data(0x0100) == ref_path  # Qt.UserRole == 0x0100
    dash.close()
    qt_app.processEvents()
