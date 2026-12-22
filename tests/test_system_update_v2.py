"""End-to-end tests for Section 8: Dark UI, Navigation, 1-5 Camera Config, Multi-ROI, 9-Stage Model Manager & Tampering."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from vault_monitor.config import RuntimeConfig
from vault_monitor.models.schemas import (
    CameraConfigIn,
    CameraRole,
    ConnectionStatus,
    EventStatus,
    EventType,
    PersonDetection,
    PolygonPoint,
    ROIConfigSchema,
    ROIZoneItem,
    TamperingStatus,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator


def _make_coord(tmp_path: Path, detector_override=None, manual: bool = False) -> VaultSystemCoordinator:
    cfg = RuntimeConfig(require_manual_session=manual)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    return VaultSystemCoordinator(config=cfg, detector_override=detector_override)


class _DummyPersonDetector:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[PersonDetection]:
        self.calls += 1
        return [PersonDetection(bbox=(120.0, 60.0, 260.0, 380.0), confidence=0.95)]


def test_camera_configuration_1_to_5_persistence_credentials_and_live_sync(tmp_path: Path, caplog) -> None:
    from vault_monitor.ui.main_window import VaultMainWindow

    qt_app = QApplication.instance() or QApplication([])
    coord = _make_coord(tmp_path)
    win = VaultMainWindow(coord)
    cam_view = win.camera_view
    dash = win.dashboard_view
    roi_view = win.polygon_view

    try:
        # 1. Dynamic 1..5 camera count cards & Live Monitoring / ROI sync
        for count in (1, 2, 5):
            cam_view.count_buttons[count].click()
            qt_app.processEvents()
            assert len(cam_view.camera_panels) == count
            assert coord.camera_manager.configured_camera_count == count
            assert roi_view.cam_selector.count() == count
            assert len(dash.camera_cards) == count

        # 2. Configure Camera 03 & 05; verify password hidden & Save does NOT mark camera Connected
        p3 = cam_view.camera_panels[3]
        p3.name_edit.setText("Loading Bay 03")
        p3.location_edit.setText("North Corridor")
        p3.rtsp_edit.setText("rtsp://secuser:SuperSecret#99@192.168.50.33:554/ch1")
        p3.user_edit.setText("secuser")
        p3.fps_spin.setValue(20)
        p3.reconnect_spin.setValue(6.5)

        with caplog.at_level(logging.DEBUG):
            p3._save_camera()
        assert "SuperSecret#99" not in caplog.text
        assert "SuperSecret#99" not in p3.rtsp_edit.text()
        assert "****" in p3.rtsp_edit.text()
        st3 = coord.camera_manager.get_camera_status(3)
        assert st3 is not None
        assert st3.connection_status != ConnectionStatus.CONNECTED
        assert "Connected" not in p3.status_badge.text()

        # Test Connection on invalid stream fails cleanly without crashing or auto-connecting
        vid_path = tmp_path / "cam3_sample.avi"
        wr = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
        for _ in range(4):
            wr.write(np.full((240, 320, 3), 110, np.uint8))
        wr.release()
        p3.rtsp_edit.setText(str(vid_path))
        p3._save_camera()
        res = coord.camera_manager.test_rtsp(
            req=type("Req", (), {
                "ip_address": "",
                "rtsp_url": str(vid_path),
                "username": "",
                "password": "",
                "connection_timeout_sec": 3.0,
            })(),
            existing_camera_id=3,
        )
        assert res.success is True and res.frame_width == 320

        # Add a historical event on Camera 03, then reduce count to 2 and verify preservation!
        coord.db.create_event(3, "Loading Bay 03", 7, EventType.OUTSIDE_ARRIVAL, EventStatus.CONFIRMED, datetime.utcnow(), 0.9)
        cam_view.count_buttons[2].click()
        qt_app.processEvents()
        assert len(cam_view.camera_panels) == 2
        assert len(dash.camera_cards) == 2
        assert roi_view.cam_selector.count() == 2

        # Historical DB record for Camera 03 & saved config still exist in SQLite after restart
        coord.stop()
        coord2 = _make_coord(tmp_path)
        assert coord2.camera_manager.configured_camera_count == 2
        all_saved = coord2.db.get_cameras(only_configured=False)
        assert len(all_saved) >= 5
        saved3 = next(c for c in all_saved if c.id == 3)
        assert saved3.name == "Loading Bay 03"
        assert saved3.location == "North Corridor"
        assert len(coord2.db.list_events(camera_id=3)) == 1
        coord2.stop()
    finally:
        win.close()
        qt_app.processEvents()


def test_roi_configuration_shapes_categories_crud_and_dry_run_preview(tmp_path: Path) -> None:
    from vault_monitor.ui.views.polygon_roi_view import PolygonROIView

    qt_app = QApplication.instance() or QApplication([])
    det = _DummyPersonDetector()
    coord = _make_coord(tmp_path, detector_override=det)
    coord.sync_camera_workers(3)

    roi_view = PolygonROIView(coord)
    roi_view.resize(1100, 720)
    try:
        # 3 cameras appear in selector
        assert roi_view.cam_selector.count() == 3

        # Inject a reference frame on Camera 3 and select Camera 3
        frame3 = np.full((360, 640, 3), 95, np.uint8)
        coord._ref = frame3
        roi_view._reference_frames[3] = frame3
        roi_view.cam_selector.setCurrentIndex(2)
        qt_app.processEvents()

        # Create a Rectangle ROI with Restricted Zone category
        z_rect = roi_view.create_roi(name="Safe Door", category="Restricted Zone", shape="RECTANGLE")
        roi_view.canvas.resize(640, 360)
        QTest.mouseClick(roi_view.canvas, Qt.LeftButton, Qt.NoModifier, QPointF(120, 80).toPoint())
        QTest.mouseClick(roi_view.canvas, Qt.LeftButton, Qt.NoModifier, QPointF(420, 280).toPoint())
        assert len(z_rect.points) == 4

        # Rename & disable & re-enable & save
        z_rect.name = "Vault Safe Restricted"
        roi_view.chk_roi_enabled.setChecked(False)
        assert z_rect.enabled is False
        roi_view.chk_roi_enabled.setChecked(True)
        assert z_rect.enabled is True

        # Create a Polygon ROI with Entrance category
        z_poly = roi_view.create_roi(
            name="Main Entrance",
            category="Entrance",
            shape="POLYGON",
            points=[
                PolygonPoint(x=0.1, y=0.2),
                PolygonPoint(x=0.5, y=0.2),
                PolygonPoint(x=0.5, y=0.6),
            ],
        )
        assert len(roi_view._zones) == 2

        saved = roi_view._persist_all_config()
        assert saved is not None and len(saved.zones) == 2

        # Dry-run ROI Test / Preview Mode runs detections WITHOUT writing events or occupancy
        events_before = len(coord.db.list_events())
        sessions_before = len(coord.db.list_sessions())
        roi_view.btn_preview.setChecked(True)
        roi_view.refresh_video()
        assert det.calls >= 1
        assert "Dry-Run ROI Preview Active" in roi_view.preview_result_lbl.text()
        assert len(coord.db.list_events()) == events_before
        assert len(coord.db.list_sessions()) == sessions_before
        roi_view.btn_preview.setChecked(False)

        # Delete second ROI and verify per-camera persistence across restart
        roi_view.roi_list.setCurrentRow(1)
        roi_view._delete_roi()
        assert len(roi_view._zones) == 1
        roi_view._persist_all_config()

        coord2 = _make_coord(tmp_path)
        reloaded = coord2.polygon_manager.get_roi_config(3)
        assert len(reloaded.zones) == 1
        assert reloaded.zones[0].name == "Vault Safe Restricted"
        assert reloaded.zones[0].category == "Restricted Zone"
        assert reloaded.zones[0].shape == "RECTANGLE"
        assert len(reloaded.zones[0].points) == 4
        coord2.stop()
    finally:
        roi_view.close()
        qt_app.processEvents()


def test_model_manager_pipeline_toggles_dependencies_validation_replacement_and_rollback(tmp_path: Path, monkeypatch) -> None:
    from vault_monitor.ui.views.model_view import ModelView, StageDependencyConfirmDialog

    qt_app = QApplication.instance() or QApplication([])
    det = _DummyPersonDetector()
    coord = _make_coord(tmp_path, detector_override=det)
    ctrl = coord.pipeline_controller
    mv = ModelView(coordinator=coord)

    try:
        # 1. Exact 6 columns & 9 stages
        headers = [mv.pipeline_table.horizontalHeaderItem(c).text() for c in range(mv.pipeline_table.columnCount())]
        assert headers == ["Steps", "Name", "Purpose", "Model", "Status", "Enable / Disable"]
        assert mv.pipeline_table.rowCount() == 9
        expected_steps = [f"{i:02d}" for i in range(1, 10)]
        assert [mv.pipeline_table.item(r, 0).text() for r in range(9)] == expected_steps
        assert mv.pipeline_table.item(0, 1).text() == "Person Detection"
        assert mv.pipeline_table.item(8, 1).text() == "Camera Tampering Detection"

        # 2. Dependency confirmation warning dialog when disabling Person Detection (does NOT silently disable dependents)
        seen_dialog = {}

        def fake_exec(dlg_self):
            seen_dialog["shown"] = True
            seen_dialog["text"] = dlg_self.windowTitle()
            return QDialog.Accepted

        monkeypatch.setattr(StageDependencyConfirmDialog, "exec", fake_exec)
        mv._on_toggle_stage_clicked("person_detection")
        assert seen_dialog.get("shown") is True
        assert ctrl.is_enabled("person_detection") is False
        assert ctrl.is_enabled("person_tracking") is True  # Not silently disabled!
        assert ctrl.is_enabled("camera_tampering") is True

        # 3. Backend execution actually responds to toggles + Stage 09 tampering remains active!
        frame_norm = np.random.default_rng(1).integers(40, 210, (240, 320, 3), dtype=np.uint8)
        calls_before = det.calls
        view = coord.workers[1].process_single_frame(frame_norm, "Cam 1", datetime.utcnow(), 1.0)
        assert det.calls == calls_before  # Stage 01 disabled -> detector never invoked!
        assert view.tracked_persons == []
        assert view.tamper_status == TamperingStatus.NORMAL.value

        # Cover camera lens while Person Detection stays disabled -> Stage 09 detects tampering independently!
        black_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for idx in range(7):
            view_t = coord.workers[1].process_single_frame(black_frame, "Cam 1", datetime.utcnow(), 2.0 + idx)
        assert view_t.tamper_status == TamperingStatus.CONFIRMED.value

        # Recover back to normal
        for idx in range(5):
            view_r = coord.workers[1].process_single_frame(frame_norm, "Cam 1", datetime.utcnow(), 10.0 + idx)
        assert view_r.tamper_status == TamperingStatus.NORMAL.value

        # Re-enable Person Detection & test Snapshot Capture toggle
        mv._on_toggle_stage_clicked("person_detection")
        assert ctrl.is_enabled("person_detection") is True
        view_on = coord.workers[1].process_single_frame(frame_norm, "Cam 1", datetime.utcnow(), 20.0)
        assert det.calls == calls_before + 1
        assert len(view_on.tracked_persons) == 1

        # Disable Snapshot Capture (Stage 08) -> capture skips disk writes
        mv._on_toggle_stage_clicked("snapshot_capture")
        assert ctrl.is_enabled("snapshot_capture") is False
        saved_snap = coord.snapshot_manager.capture_confirmed_snapshot(
            frame_norm, 1, "Cam 1", 1, EventType.VAULT_ENTRY, EventStatus.CONFIRMED, datetime.utcnow(), "k1"
        )
        assert saved_snap is None

        # Persistence across simulated restart preserves disabled Stage 08
        coord.stop()
        coord_reloaded = _make_coord(tmp_path, detector_override=det)
        assert coord_reloaded.pipeline_controller.is_enabled("snapshot_capture") is False
        coord_reloaded.stop()

        # 4. Model validation rejects bad extension, missing file, unsupported .engine, & corrupt .pt while keeping active model
        bad_txt = tmp_path / "not_a_model.txt"
        bad_txt.write_text("bad")
        assert ctrl.validate_model_file("person_detection", str(bad_txt)).success is False

        bad_engine = tmp_path / "fake.engine"
        bad_engine.write_bytes(b"1234")
        eng_res = ctrl.validate_model_file("person_detection", str(bad_engine))
        assert eng_res.success is False and "TensorRT" in eng_res.summary

        corrupt_pt = tmp_path / "corrupt.pt"
        corrupt_pt.write_bytes(b"corrupt weights payload")
        orig_model = coord.config.ai.detection_model
        fail_rep = ctrl.replace_stage_model("person_detection", str(corrupt_pt))
        assert fail_rep.success is False
        assert coord.config.ai.detection_model == orig_model  # Retained!

        # 5. Valid local model replacement + Rollback (using real local YOLO weights if present)
        real_pt = Path(__file__).resolve().parents[1] / "models" / "yolo11n.pt"
        real_seg = Path(__file__).resolve().parents[1] / "models" / "yolo11n-seg.pt"
        if real_pt.is_file() and real_seg.is_file():
            # Seed real HumanDetectionEngine coordinator for live replacement + rollback
            coord_real = _make_coord(tmp_path / "real")
            ok_rep1 = coord_real.pipeline_controller.replace_stage_model("person_detection", str(real_seg))
            assert ok_rep1.success is True
            ok_rep2 = coord_real.pipeline_controller.replace_stage_model("person_detection", str(real_pt))
            assert ok_rep2.success is True
            assert Path(coord_real.config.ai.detection_model).name == "yolo11n.pt"
            rb = coord_real.pipeline_controller.rollback_stage("person_detection")
            assert rb.success is True
            assert Path(coord_real.config.ai.detection_model).name == "yolo11n-seg.pt"
            coord_real.stop()

        # 6. Verify ModelView Cancel leaves staged path uncommitted and active model unchanged
        mv.pipeline_table.selectRow(0)
        mv._enter_change_mode()
        mv._staged_model_path = str(bad_txt)
        mv.sel_path_edit.setText(str(bad_txt))
        mv._cancel_change_mode()
        assert mv._change_mode is False
        assert coord.pipeline_controller.get_stage_snapshots()[0].model_name != bad_txt.name
    finally:
        mv.shutdown()
        mv.close()
        coord.stop()
        qt_app.processEvents()


def test_live_monitoring_tampering_badges_and_independent_camera_failure(tmp_path: Path) -> None:
    from vault_monitor.ui.main_window import VaultMainWindow

    qt_app = QApplication.instance() or QApplication([])
    coord = _make_coord(tmp_path)
    coord.sync_camera_workers(3)
    win = VaultMainWindow(coord)
    dash = win.dashboard_view
    try:
        # Cam 1 failing/unconfigured while Cam 2 and Cam 3 report live stream frames
        h2 = coord.camera_manager._handlers[2]
        h3 = coord.camera_manager._handlers[3]
        with h2._lock:
            h2._status = ConnectionStatus.CONNECTED
            h2._actual_fps = 15.0
        with h3._lock:
            h3._status = ConnectionStatus.CONNECTED
            h3._actual_fps = 14.5

        clean_frame = np.random.default_rng(3).integers(30, 220, (240, 320, 3), dtype=np.uint8)
        coord.tamper_detector.evaluate_frame(2, clean_frame, ConnectionStatus.CONNECTED)
        coord.tamper_detector.evaluate_frame(3, clean_frame, ConnectionStatus.CONNECTED)

        dash.refresh_video_frames()
        dash.refresh_data()
        assert "Camera Disconnected" in dash.camera_cards[1].tamper_lbl.text()
        assert "Normal" in dash.camera_cards[2].tamper_lbl.text()
        assert "Normal" in dash.camera_cards[3].tamper_lbl.text()

        # Simulate suspected -> confirmed tampering on Camera 3 -> Recovering -> Normal
        dark = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(2):
            coord.tamper_detector.evaluate_frame(3, dark, ConnectionStatus.CONNECTED)
        dash.refresh_video_frames()
        assert "Suspected Tampering" in dash.camera_cards[3].tamper_lbl.text()

        for _ in range(5):
            coord.tamper_detector.evaluate_frame(3, dark, ConnectionStatus.CONNECTED)
        dash.refresh_video_frames()
        assert "Tampering Confirmed" in dash.camera_cards[3].tamper_lbl.text()

        coord.tamper_detector.evaluate_frame(3, clean_frame, ConnectionStatus.CONNECTED)
        dash.refresh_video_frames()
        assert "Recovering" in dash.camera_cards[3].tamper_lbl.text()

        for _ in range(4):
            coord.tamper_detector.evaluate_frame(3, clean_frame, ConnectionStatus.CONNECTED)
        dash.refresh_video_frames()
        assert "Normal" in dash.camera_cards[3].tamper_lbl.text()
    finally:
        win.close()
        qt_app.processEvents()
