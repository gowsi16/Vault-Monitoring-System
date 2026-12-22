"""Offscreen tests for the main application's ID overlays and crossing photos."""
from datetime import datetime, timedelta
import os

import cv2
import numpy as np
import pytest

from test_occupancy_and_alerts import _make_coord
from vault_monitor.models.schemas import ActivityStatus, EventStatus, EventType, TrackedPerson


@pytest.fixture
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def test_both_dashboard_canvases_paint_the_identity_and_track(tmp_path, qt_app):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter
    from vault_monitor.ui.views.dashboard_view import CameraFullScreenDialog, DashboardView

    polygon_calls = []

    class CapturingPainter(QPainter):
        def drawText(self, rect, flags, text):
            labels.append(text)
            super().drawText(rect, flags, text)

        def drawPolygon(self, *args, **kwargs):
            polygon_calls.append(args)
            super().drawPolygon(*args, **kwargs)

    coord = _make_coord(tmp_path)
    dashboard = DashboardView(coord)
    frame = np.zeros((320, 640, 3), np.uint8)
    image = QImage(640, 320, QImage.Format_RGB32)
    labels = []
    for cam, canvas in enumerate((dashboard.cam1_canvas, dashboard.cam2_canvas), 1):
        p = TrackedPerson(cam, 31, (410, 22, 620, 295), .96,
                          identity_label="Person 7", identity_score=.93,
                          identity_contours=[[[420, 35], [610, 46], [515, 290]]],
                          activity_status=ActivityStatus.ENTERING_VAULT.value)
        canvas.set_frame(frame, tracked=[p])
        with CapturingPainter(image) as painter:
            canvas._paint_tracks(painter, QRectF(0, 0, 640, 320))
            assert labels[-1] == "Person 7"
            p.identity_label = "Unknown"
            canvas._paint_tracks(painter, QRectF(0, 0, 640, 320))
            assert labels[-1] == "Unknown (Track 31)"
    assert polygon_calls == []

    # Double-clicking camera opens detailed view with full tracking/state info (still no segmentation contours)
    fs = CameraFullScreenDialog(2, coord, show_overlays=True)
    p = TrackedPerson(2, 31, (410, 22, 620, 295), .96,
                      identity_label="Person 7", identity_score=.93,
                      identity_contours=[[[420, 35], [610, 46], [515, 290]]],
                      activity_status=ActivityStatus.ENTERING_VAULT.value)
    fs.canvas.set_frame(frame, tracked=[p])
    with CapturingPainter(image) as painter:
        fs.canvas._paint_tracks(painter, QRectF(0, 0, 640, 320))
        assert labels[-1].startswith("Person 7 | T31 |")
        assert "Sim 0.93" in labels[-1]
    assert polygon_calls == []
    fs.close()
    dashboard.close()


def test_crossing_display_uses_identity_and_original_photo(tmp_path, qt_app):
    from PySide6.QtCore import Qt
    from vault_monitor.ui.views.dashboard_view import DashboardView
    from vault_monitor.ui.views.snapshots_view import SnapshotsView

    coord = _make_coord(tmp_path)
    now = datetime.utcnow().replace(microsecond=0)
    photo = str(tmp_path / "doorway.png")
    best = str(tmp_path / "recognition.png")
    assert cv2.imwrite(photo, np.full((90, 160, 3), 25, np.uint8))
    assert cv2.imwrite(best, np.full((90, 160, 3), 100, np.uint8))
    coord.person_db.register_new_person(now, "OUTSIDE", .97, photo, best, None, None, [1.], {})

    def crossing(kind, seconds, path=photo, camera=2):
        return coord.db.create_event(camera, "Vault", 51, kind, EventStatus.CONFIRMED,
                                     now + timedelta(seconds=seconds), .92, snapshot_path=path)

    def identify(event):
        coord.person_db.create_identity_report(
            event_id=event.id, run_id=None, timestamp=event.timestamp, camera_id=2,
            camera_name="Vault", event_type=event.event_type.value, permanent_person_id=1,
            person_label="Person 1", track_id=event.track_id, snapshot_path=best,
            mask_path=None, isolated_image_path=None, segmentation_status="SEGMENTED",
            appearance_similarity=.97, identity_verification_status="MATCHED_EXISTING",
            previous_vault_status="INSIDE", updated_vault_status="OUTSIDE",
            quality_score=.97, quality_warning="", appearance_summary="", appearance_features={})

    entry = crossing(EventType.VAULT_ENTRY, 0)
    visit = coord.db.create_session(2, 51, entry.timestamp, entry.id, photo)
    assert coord.db.bind_person(visit.id, 51, "Person 1", permanent_id=1)
    exit_event = crossing(EventType.VAULT_EXIT, 20)
    coord.db.complete_session(visit.id, exit_event.timestamp, exit_event.id, photo)
    identify(exit_event)
    crossing(EventType.OUTSIDE_ENTRY, 25, camera=1)
    dash = DashboardView(coord)
    dash.refresh_data()
    rows = dash.entry_exit_snaps_list
    assert rows.count() == 2
    assert dash.card_entries.subtitle_label.text() == f"Person 1 at {entry.timestamp:%H:%M:%S}"
    assert dash.card_exits.subtitle_label.text() == f"Person 1 at {exit_event.timestamp:%H:%M:%S}"
    assert "Person 1 entered the vault" in rows.item(1).text()
    assert "Person 1 exited the vault" in rows.item(0).text()
    assert "Dwell 20.0s" in rows.item(0).text()
    assert "Snapshot saved" in rows.item(0).text()
    assert rows.item(0).data(Qt.UserRole) == photo
    assert not rows.item(0).icon().isNull()

    unpaired = crossing(EventType.VAULT_EXIT, 60)
    gallery = SnapshotsView(coord)
    dash.refresh_data()
    assert "Unknown exited the vault" in rows.item(0).text()
    identify(unpaired)
    dash.refresh_data()
    gallery.refresh_if_changed()
    assert "Person 1 exited the vault" in dash.crossing_title.text()
    assert "No paired entry" in rows.item(0).text()
    assert "Dwell" not in rows.item(0).text()
    assert f"{unpaired.timestamp:%H:%M:%S}" in rows.item(0).text()
    assert "Person 1 | VAULT EXIT" in gallery.gallery_list.item(0).text()
    assert gallery.gallery_list.item(0).data(Qt.UserRole)[0] == photo
    crossing(EventType.VAULT_ENTRY, 90, path=None)
    dash.refresh_data()
    assert "Snapshot not saved" in rows.item(0).text()
    assert rows.item(0).data(Qt.UserRole) is None
    gallery.close()
    dash.close()
