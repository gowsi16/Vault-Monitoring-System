"""End-to-end FastAPI integration tests and headless PySide6 7-page UI smoke verification."""

from __future__ import annotations

import os
from datetime import datetime

import cv2
import numpy as np
from fastapi.testclient import TestClient

from vault_monitor.api.app import create_app
from vault_monitor.config import RuntimeConfig
from vault_monitor.models.schemas import PersonDetection
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator


class _MockHumanDetector:
    """Deterministic human detector used to verify end-to-end pipeline inside offline sandbox."""

    def __init__(self, trajectories: list[list[tuple[float, float, float, float]]]) -> None:
        self.trajectories = trajectories
        self.idx = 0

    def detect(self, _frame: np.ndarray) -> list[PersonDetection]:
        if self.idx >= len(self.trajectories):
            return []
        boxes = self.trajectories[self.idx]
        self.idx += 1
        return [PersonDetection(bbox=b, confidence=0.94) for b in boxes]


def test_fastapi_endpoints_full_flow(tmp_path) -> None:
    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    for _ in range(5):
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()

    cfg = RuntimeConfig()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.crossing.outside_min_frames = 2
    cfg.crossing.duplicate_prevention_seconds = 1.0

    # Doorway Polygon: x in [0.25..0.75], y in [0.30..0.75] (160..480 x 144..360 on 640x480)
    # Outer Line at y=0.35 (168px), Inner Line at y=0.70 (336px); uses bottom-center footpoint y2.
    # Run includes ByteTrack 2-frame activation + Outer -> Doorway -> Inner -> 2 frames Inside (ENTRY),
    # then Inside -> Inner -> Doorway -> Outer -> 2 frames Outside (EXIT).
    _entry_exit_ys = [120, 140, 185, 240, 300, 365, 385, 390, 390, 375, 355, 332, 308, 280, 250, 215, 180, 150, 128, 110]
    cam2_boxes = [[(280, max(0, y - 130), 360, y)] for y in _entry_exit_ys]
    coord = VaultSystemCoordinator(config=cfg, detector_override=_MockHumanDetector(cam2_boxes))
    app = create_app(coordinator=coord, auto_start_workers=False)

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200

        # Probe local test video
        probe = client.post("/api/cameras/2/test", json={"rtsp_url": str(vid_path), "connection_timeout_sec": 3.0})
        assert probe.status_code == 200 and probe.json()["success"] is True

        # Configure Camera 1 Polygon ROI
        poly_payload = {
            "camera_id": 1,
            "points": [{"x": 0.25, "y": 0.35}, {"x": 0.75, "y": 0.35}, {"x": 0.75, "y": 0.75}, {"x": 0.25, "y": 0.75}],
        }
        assert client.put("/api/polygons/1", json=poly_payload).status_code == 200

        # Configure Camera 2 full Doorway ROI (Polygon + Outer Line + Inner Line)
        roi2_payload = {
            "camera_id": 2,
            "roi_type": "COMBINED",
            "polygon_points": [{"x": 0.25, "y": 0.30}, {"x": 0.75, "y": 0.30}, {"x": 0.75, "y": 0.75}, {"x": 0.25, "y": 0.75}],
            "outer_line": {"name": "OUTER_LINE", "x1": 0.2, "y1": 0.35, "x2": 0.8, "y2": 0.35, "direction_dx": 0.0, "direction_dy": 1.0},
            "inner_line": {"name": "INNER_LINE", "x1": 0.2, "y1": 0.70, "x2": 0.8, "y2": 0.70, "direction_dx": 0.0, "direction_dy": 1.0},
        }
        assert client.put("/api/roi/2", json=roi2_payload).status_code == 200

        frame = np.tile(np.arange(640, dtype=np.uint8)[None, :, None], (480, 1, 3))  # repeatable texture for OSNet
        # Entry frames (0..6)
        for i in range(7):
            coord.workers[2].process_single_frame(frame, "Inside Vault", datetime.utcnow(), now_mono=float(i) * 0.25)
        assert client.get("/api/occupancy").json()["people_currently_inside"] == 1

        # Exit frames (7..19) well past cooldown with smooth reversal
        for i in range(7, len(cam2_boxes)):
            coord.workers[2].process_single_frame(frame, "Inside Vault", datetime.utcnow(), now_mono=5.0 + float(i) * 0.25)
        assert client.get("/api/occupancy").json()["people_currently_inside"] == 0

        events = client.get("/api/events").json()
        ev_types = {e["event_type"] for e in events}
        assert "VAULT ENTRY" in ev_types and "VAULT EXIT" in ev_types

        sessions = client.get("/api/sessions").json()
        assert len(sessions) == 1 and sessions[0]["status"] == "EXITED"

        snaps = client.get("/api/snapshots").json()
        assert len(snaps) == 2

        assert "VAULT ENTRY" in client.get("/api/reports/export?kind=events&fmt=csv").text
        excel_resp = client.get("/api/reports/export?kind=sessions&fmt=excel")
        assert excel_resp.status_code == 200 and "<Workbook" in excel_resp.text

        # Test Start & Stop separate Monitoring Runs API
        r_start1 = client.post("/api/monitoring-runs/start")
        assert r_start1.status_code == 200 and r_start1.json()["status"] == "RUNNING"
        r_stop1 = client.post("/api/monitoring-runs/stop")
        assert r_stop1.status_code == 200 and r_stop1.json()["stopped"] is True
        r_start2 = client.post("/api/monitoring-runs/start")
        assert r_start2.status_code == 200 and r_start2.json()["id"] > r_start1.json()["id"]
        runs = client.get("/api/monitoring-runs").json()
        assert len(runs) >= 2


def test_pyside6_desktop_ui_headless_smoke(tmp_path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from vault_monitor.ui.main_window import VaultMainWindow

    qt_app = QApplication.instance() or QApplication([])
    cfg = RuntimeConfig()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"

    coord = VaultSystemCoordinator(config=cfg)
    win = VaultMainWindow(coord)
    win.resize(1280, 800)

    # Verify all 6 VaultGuard AI pages exist and Live Monitoring is default landing page
    assert win.stack.count() == 6
    assert win.stack.currentWidget() is win.dashboard_view
    for idx in range(win.stack.count()):
        win._switch_page(idx)
    win._switch_page(2)  # Switch to ROI Configuration before interactive canvas test

    # Test Camera 1 interactive Polygon ROI + ENTRY_LINE drawing & persistence
    canvas = win.polygon_view.canvas
    canvas.resize(800, 450)
    canvas.set_drawing_mode(True)
    for pt in ((200, 150), (600, 150), (600, 350), (200, 350)):
        QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(*pt).toPoint())
    assert canvas.close_polygon() is True
    assert len(canvas.get_draft_points()) == 4

    canvas.start_line_drawing("ENTRY_LINE")
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(200, 200).toPoint())
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(600, 200).toPoint())
    assert canvas.get_lines_schema().camera_id == 1
    assert canvas.get_lines_schema().entry_line is not None
    coord.polygon_manager.save_polygon(
        win.polygon_view._persist_polygon(), force_unlock=True
    )
    cam1_lines = canvas.get_lines_schema()
    cam1_lines.camera_id = 1
    coord.polygon_manager.save_camera_lines(cam1_lines, force_unlock=True)

    # Test Camera 2 interactive Doorway Polygon, Inside/Outside Regions & Outer/Inner Lines drawing & persistence
    win.polygon_view.cam_selector.setCurrentIndex(1)
    canvas.set_polygon_target("DOORWAY")
    for pt in ((180, 120), (620, 120), (620, 360), (180, 360)):
        QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(*pt).toPoint())
    assert canvas.close_polygon() is True
    assert len(canvas.get_draft_points()) == 4

    canvas.set_polygon_target("INSIDE")
    for pt in ((150, 340), (650, 340), (650, 440), (150, 440)):
        QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(*pt).toPoint())
    assert canvas.close_polygon() is True

    canvas.set_polygon_target("OUTSIDE")
    for pt in ((150, 20), (650, 20), (650, 150), (150, 150)):
        QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(*pt).toPoint())
    assert canvas.close_polygon() is True

    canvas.start_line_drawing("OUTER_LINE")
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(200, 150).toPoint())
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(600, 150).toPoint())
    canvas.start_line_drawing("INNER_LINE")
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(200, 330).toPoint())
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(600, 330).toPoint())
    canvas.start_line_drawing("ENTRY_LINE")
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(200, 180).toPoint())
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPointF(600, 180).toPoint())
    full_cam2 = win.polygon_view._persist_all_config()
    assert full_cam2 is not None and full_cam2.camera_id == 2
    assert len(full_cam2.inside_region) == 4 and len(full_cam2.outside_region) == 4
    assert full_cam2.outer_line is not None and full_cam2.inner_line is not None
    lines2 = canvas.get_lines_schema()
    assert lines2.camera_id == 2
    assert lines2.entry_line is not None
    assert lines2.outer_line is not None and lines2.inner_line is not None

    # Switching back to Camera 1 must preserve both Cam 1 Polygon & Cam 1 Entry Line
    win.polygon_view.cam_selector.setCurrentIndex(0)
    assert len(canvas.get_draft_points()) == 4
    assert canvas.get_lines_schema().camera_id == 1
    assert canvas.get_lines_schema().entry_line is not None

    # Verify Dashboard unified Live Activity + Pending Crossings card + Tracking table
    win._switch_page(0)
    dash = win.dashboard_view
    assert not hasattr(dash, "alerts_list")
    assert not hasattr(dash, "latest_arrival_box")
    assert not hasattr(dash, "latest_entry_box")
    assert hasattr(dash, "card_pending")
    assert hasattr(dash, "tracking_table")
    assert dash.cam1_canvas._detailed_overlay is False
    assert dash.cam2_canvas._detailed_overlay is False
    # Render a frame + bbox onto live preview canvas to confirm clean paint without errors
    from vault_monitor.models.schemas import CrossingState, TrackedPerson
    sample_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    sample_track = TrackedPerson(camera_id=2, track_id=1, bbox=(120.0, 60.0, 220.0, 300.0), confidence=0.95, crossing_state=CrossingState.INSIDE)
    dash.cam2_canvas.set_frame(sample_frame, tracked=[sample_track], roi_cfg=full_cam2, frame_seq=1)
    dash.cam2_canvas.grab()
    dash.refresh_video_frames()
    dash.refresh_data()

    def _send_dbl_click(widget) -> None:
        center = QPointF(widget.rect().center())
        ev = QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            center,
            center,
            Qt.LeftButton,
            Qt.LeftButton,
            Qt.NoModifier,
        )
        qt_app.sendEvent(widget, ev)
        qt_app.processEvents()

    _send_dbl_click(dash.cam1_canvas)
    assert dash._fullscreen_dialog is not None and dash._fullscreen_dialog.camera_id == 1
    assert dash._fullscreen_dialog.canvas._detailed_overlay is True
    assert "Resolution:" in dash._fullscreen_dialog.spec_lbl.text()
    assert "AI Engine:" in dash._fullscreen_dialog.spec_lbl.text()
    assert "Inside [" in dash._fullscreen_dialog.spec_lbl.text()
    assert "Outside [" in dash._fullscreen_dialog.spec_lbl.text()
    assert dash._fullscreen_dialog.card_count is not None
    assert dash._fullscreen_dialog.card_entry is not None
    assert dash._fullscreen_dialog.card_exit is not None
    dash._fullscreen_dialog.refresh_video()
    dash._fullscreen_dialog.refresh_data()
    # Double-clicking full-screen video canvas also exits cleanly
    _send_dbl_click(dash._fullscreen_dialog.canvas)
    assert dash._fullscreen_dialog is None

    _send_dbl_click(dash.cam2_canvas)
    assert dash._fullscreen_dialog is not None and dash._fullscreen_dialog.camera_id == 2
    assert dash._fullscreen_dialog.canvas._detailed_overlay is True
    dash._fullscreen_dialog.canvas.set_frame(sample_frame, tracked=[sample_track], roi_cfg=full_cam2, frame_seq=2)
    dash._fullscreen_dialog.canvas.grab()
    assert "Resolution:" in dash._fullscreen_dialog.spec_lbl.text()
    assert dash._fullscreen_dialog.card_count is not None
    assert dash._fullscreen_dialog.card_entry is not None
    assert dash._fullscreen_dialog.card_exit is not None
    dash._fullscreen_dialog.close()
    qt_app.processEvents()
    assert dash._fullscreen_dialog is None

    # Verify Start / End Session buttons create separate non-merged runs & update Session Info header
    dash.btn_start_session.click()
    qt_app.processEvents()
    assert "SESS-0001" in dash.session_id_lbl.text()
    assert dash.session_status_lbl.text() == "Active"
    assert not dash.btn_start_session.isEnabled() and dash.btn_stop_session.isEnabled()
    dash._on_stop_session(skip_confirm=True)
    qt_app.processEvents()
    assert dash.session_status_lbl.text() == "Completed"
    assert dash.btn_start_session.isEnabled() and not dash.btn_stop_session.isEnabled()
    dash.btn_start_session.click()
    qt_app.processEvents()
    assert "SESS-0002" in dash.session_id_lbl.text()
    assert dash.session_status_lbl.text() == "Active"

    runs = coord.db.list_monitoring_runs()
    assert len(runs) >= 2
    snaps = coord.db.list_snapshots()
    assert isinstance(snaps, list)

    win.close()
    qt_app.processEvents()


def test_detector_device_fallback_and_missing_weights(tmp_path) -> None:
    from vault_monitor.ai.detector import HumanDetectionEngine
    from vault_monitor.config import AIConfig, detect_compute_device

    assert detect_compute_device("cpu") == "cpu"
    assert detect_compute_device("cuda:0") in ("cpu", "cuda:0")

    ai_cfg = AIConfig(detector_backend="yolo", detection_model=str(tmp_path / "missing_yolo11n.pt"), pose_model=str(tmp_path / "missing_pose.pt"))
    det = HumanDetectionEngine(ai_cfg, models_dir=tmp_path)
    assert det.load_models() is False
    assert det.load_error != ""
    assert det.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == []


def test_nano_only_loads_selected_model_and_maps_coco_person(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from vault_monitor.ai.detector import HumanDetectionEngine
    from vault_monitor.config import AIConfig

    class RFDETRNano:
        def __init__(self, device):
            self.device = device

        def predict(self, frame, threshold):
            assert frame[0, 0].tolist() == [3, 2, 1]
            return SimpleNamespace(xyxy=[[1, 2, 8, 9]] * 3, class_id=[0, 1, 2],
                                   confidence=[.95, .91, .99])

    class Package(type(sys)):
        def __getattr__(self, name):
            if not name.startswith("RFDETR"):
                raise AttributeError(name)
            assert name == "RFDETRNano"
            return RFDETRNano

    monkeypatch.setitem(sys.modules, "rfdetr", Package("rfdetr"))
    monkeypatch.setenv("RF_HOME", str(tmp_path))
    det = HumanDetectionEngine(AIConfig(device="cpu"), tmp_path)
    result = det.detect(np.full((10, 10, 3), [1, 2, 3], dtype=np.uint8))
    assert det.active_model == "RFDETRNano"
    assert [(p.class_id, p.confidence) for p in result] == [(0, .91)]
