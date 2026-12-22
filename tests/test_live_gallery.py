import numpy as np

from vault_monitor.ai.live_gallery import Gallery, Sample, describe
from vault_monitor.ai.segmentation import build_isolated_from_mask


def sample(vector):
    return Sample(np.asarray(vector, np.float32), np.ones((100, 40, 3), np.uint8), {})


def repeat(db, cam, tracks):
    for _ in range(5):
        answers = db.observe(cam, tracks, "2026-01-01")
    return [pid for pid, score in answers.values()]


def test_four_people_restart_and_crossing(tmp_path):
    path = tmp_path / "gallery.db"
    db = Gallery(path)
    people = [sample(v) for v in np.eye(5)]
    assert repeat(db, 2, {1: people[0]}) == [None]
    assert repeat(db, 1, dict(enumerate(people[:4]))) == [1, 2, 3, 4]
    assert db.db.execute("SELECT count(*) FROM samples").fetchone() == (20,)
    db.db.close()
    db = Gallery(path)
    assert repeat(db, 2, dict(enumerate(reversed(people)))) == [None, 4, 3, 2, 1]
    assert repeat(db, 1, {9: people[0]}) == [1]
    assert repeat(db, 2, {6: people[1], 7: people[1]}) == [None, None]
    assert len(db.profiles) == 4
    db.db.close()


def test_uncertain_and_occluded():
    db = Gallery(":memory:")
    a = sample([1, 0])
    assert repeat(db, 1, {1: a}) == [1]
    assert repeat(db, 1, {5: sample([.8, .6])}) == [None]
    assert len(db.profiles) == 1
    assert repeat(db, 2, {2: sample([.96, .28])}) == [1]
    assert db.observe(2, {2: None}, "now")[2][0] is None
    assert db.observe(2, {2: a}, "now")[2][0] is None
    db.profiles[2] = np.array([.98, .199], np.float32)
    assert repeat(db, 2, {2: a}) == [None]
    db.db.close()


def test_mask_and_features():
    crop = np.random.default_rng(2).integers(0, 255, (150, 60, 3), dtype=np.uint8)
    mask = np.zeros((150, 60), np.uint8)
    mask[:, 10:50] = 255
    box = (0, 0, 60, 150)
    assert describe(build_isolated_from_mask(crop, box, None), None) is None
    result = build_isolated_from_mask(crop, box, mask)
    feature = describe(result, lambda image: (np.array([1]), np.array([1]), ""))
    assert np.isclose(np.linalg.norm(feature.vector), 1)
    assert not feature.image[:, :10].any()
    assert np.array_equal(feature.image[:, 10:50], crop[:, 10:50])


def test_narrow_full_height_mask_and_partial_body():
    image = np.random.default_rng(1).integers(0, 255, (200, 100, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[:, 44:62] = 255
    mask[42:70, 30:72] = 255
    box = (0, 0, 100, 200)
    def encode(crop):
        return np.array([1.]), np.array([1.]), "Blue"
    result = build_isolated_from_mask(image, box, mask)
    assert result.foreground_ratio < .25
    assert describe(result, encode).image.shape == (200, 42, 3)
    mask[160:] = 0
    assert describe(build_isolated_from_mask(image, box, mask), encode) is None


def test_main_app_cross_camera_visit(tmp_path):
    from datetime import datetime, timedelta
    from pathlib import Path
    from test_occupancy_and_alerts import _make_coord
    from vault_monitor.models.schemas import (
        CrossingDirection, CrossingResult, CrossingState, EventStatus, EventType, TrackedPerson)

    coord = _make_coord(tmp_path)
    coord.enable_cross_camera_identity()
    service = coord.person_reid
    frame = np.random.default_rng(4).integers(0, 255, (240, 140, 3), dtype=np.uint8)
    box = (20, 20, 100, 200)

    def segment(image, bbox, **kwargs):
        mask = np.zeros(image.shape[:2], np.uint8)
        x, y, r, b = bbox
        mask[y:b, x+10:r-10] = 255
        return build_isolated_from_mask(image, bbox, mask)

    service.segmentation_engine.segment_person = segment
    service.encoder = lambda crop: (np.array([1., 0.]), np.array([1.]), "Blue")
    start = datetime(2026, 1, 1, 23, 59, 58)

    def passage(cam, tid, sec, direction=None, frames=5):
        for i in range(frames):
            now = sec + i * .1
            ts = start + timedelta(seconds=now)
            p = TrackedPerson(cam, tid, box, .99, crossing_state=CrossingState.INSIDE)
            service.observe_frame(cam, [p], frame, ts, allow_detection_capture=True)
            events = []
            if direction and i == frames-1:
                kind = EventType.VAULT_ENTRY if direction == CrossingDirection.ENTRY else EventType.VAULT_EXIT
                events.append(CrossingResult(cam, tid, kind, EventStatus.CONFIRMED, direction,
                                             .99, True, "confirmed", p.crossing_state, ts, box,
                                             frame_snapshot=frame, snapshot_bbox=box))
            coord.event_manager.process_people(cam, "Door", [p], frame, now, ts, events, None, False)
        return p.identity_label

    assert passage(2, 1, 0) == "Unknown"
    assert passage(1, 12, 1) == "Person 1"
    assert passage(2, 5, 2, CrossingDirection.ENTRY) == "Person 1"
    visit, = coord.db.get_active_sessions()
    assert coord.db.entry_vectors([visit.id]) == {visit.id: [1., 0.]}
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 1
    assert passage(2, 7, 7, CrossingDirection.EXIT, 1) == "Unknown"
    assert len(coord.db.get_active_sessions()) == 1
    # Clothing still matches the gallery, but the fresh OSNet evidence is insufficient.
    service.encoder = lambda crop: (np.array([.8, .6]), np.array([1.]), "Blue")
    assert passage(2, 8, 9, CrossingDirection.EXIT) == "Person 1"
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 1
    service.encoder = lambda crop: (np.array([1., 0.]), np.array([1.]), "Blue")
    assert passage(2, 9, 12, CrossingDirection.EXIT) == "Person 1"
    assert coord.occupancy_engine.get_summary()["people_currently_inside"] == 0
    visit, = coord.db.list_sessions()
    assert visit.duration_seconds == 10
    assert visit.permanent_person_id == 1 and visit.person_label == "Person 1"
    assert visit.notes.startswith("Person 1")
    assert Path(visit.entry_snapshot_path).is_file()
    assert Path(visit.exit_snapshot_path).is_file()
    assert "Entry OSNet cosine 1.000" in coord.db.get_event(visit.exit_event_id).validation_notes
    assert len(coord.person_db.list_persons()) == 1
    reports = coord.person_db.list_identity_reports(person_id=1)
    assert {r["event_id"] for r in reports if r["event_id"]} == {visit.entry_event_id, visit.exit_event_id}

    # A verified exit after an unmatched arrival must not reuse the previous stay.
    assert passage(2, 15, 20, CrossingDirection.EXIT, 3) == "Person 1"
    unpaired = coord.db.list_events(camera_id=2, limit=1)[0]
    report, = coord.person_db.list_identity_reports(event_ids=[unpaired.id])
    assert unpaired.session_id is None and report["person_label"] == "Person 1"
    assert report["snapshot_path"] == unpaired.snapshot_path and Path(unpaired.snapshot_path).is_file()
    assert coord.person_db.get_person(1)["total_dwell_seconds"] == 10
    assert any("Person 1 exited" in a.title for a in coord.db.list_alerts() if a.event_id == unpaired.id)

    # At low frame rates confirmation can precede the third usable view.
    for tid, sec, direction in [(17, 30, CrossingDirection.ENTRY), (19, 42, CrossingDirection.EXIT)]:
        assert passage(2, tid, sec, direction, 2) == "Unknown"
        event = coord.db.list_events(camera_id=2, limit=1)[0]
        assert Path(event.snapshot_path).is_file()
        assert passage(2, tid, sec+1, frames=1) == "Person 1"
        updated, = coord.person_db.list_identity_reports(event_ids=[event.id])
        assert updated["person_label"] == "Person 1"
        assert updated["snapshot_path"] == event.snapshot_path
        assert any("Person 1" in a.title for a in coord.db.list_alerts() if a.event_id == event.id)
    assert sorted(s.duration_seconds for s in coord.db.list_sessions()) == [10, 12]
    assert coord.person_db.get_person(1)["total_dwell_seconds"] == 22
    assert not coord.db.get_active_sessions()

    assert passage(2, 21, 50, CrossingDirection.EXIT, 2) == "Unknown"
    expired = coord.db.list_events(camera_id=2, limit=1)[0]
    assert passage(2, 21, 61, frames=3) == "Person 1"
    assert coord.person_db.list_identity_reports(event_ids=[expired.id])[0]["person_id"] is None
    service.cross_camera.db.close()


def test_departure_ranks_open_entry_records_only():
    db = Gallery(":memory:")
    entries = {sid: v.tolist() for sid, v in enumerate(np.eye(4), 10)}
    samples = [sample(entries[12]) for _ in range(5)]
    for s in samples:
        s.encoded = (s.vector, None, "")
    db.windows[2, 19] = samples
    assert db.match_visit(19, entries) == (12, 1.)
    assert db.match_visit(19, {}) == (None, None)
    assert db.match_visit(19, {**entries, 14: [0., 0., .98, .199]})[0] is None
    samples[-1].encoded = (np.array(entries[11]), None, "")
    assert db.match_visit(19, entries)[0] is None
    db.db.close()
