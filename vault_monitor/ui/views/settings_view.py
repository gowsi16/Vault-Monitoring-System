"""Page 7: Settings — detection, tracking, snapshots, duplicate prevention, alerts, DB, and preferences."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.config import get_hardware_summary
from vault_monitor.models.schemas import SettingsUpdate
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import build_page_header


class SettingsView(QWidget):
    """Comprehensive system settings page."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._build_ui()
        self.load_settings()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(12)

        root.addWidget(build_page_header("System Settings", "Detection, Tracking, Snapshots, Alerts & Database Maintenance"))

        hw = get_hardware_summary()
        hw_lbl = QLabel(
            f"Compute Hardware: PyTorch {hw['torch_version']} | CUDA Available: {hw['cuda_available']} | "
            f"GPU: {hw['gpu_name'] or 'None (CPU Fallback)'}"
        )
        hw_lbl.setStyleSheet("color: #2563EB; font-weight: 700; font-size: 13px;")
        root.addWidget(hw_lbl)

        # 1. Detection & Tracking Card
        ai_card = QFrame()
        ai_card.setObjectName("Card")
        ai_lay = QVBoxLayout(ai_card)
        ai_lay.addWidget(QLabel("1. Detection & Tracking Configuration"))
        ai_form = QFormLayout()

        self.det_model_combo = QComboBox()
        self.det_model_combo.setEditable(True)
        self.det_model_combo.addItems(["yolo11n.pt", "yolov8n.pt", "yolo11n-pose.pt", "yolov8n-pose.pt"])
        det_row = QHBoxLayout()
        det_row.addWidget(self.det_model_combo, 1)
        det_browse = QPushButton("Browse .pt...")
        det_browse.clicked.connect(self._browse_model)
        det_row.addWidget(det_browse)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda:0"])

        self.det_conf_spin = QDoubleSpinBox()
        self.det_conf_spin.setRange(0.10, 0.95)
        self.det_conf_spin.setSingleStep(0.05)

        self.tracker_combo = QComboBox()
        self.tracker_combo.addItems(["bytetrack", "botsort"])

        self.track_buf_spin = QSpinBox()
        self.track_buf_spin.setRange(5, 300)
        self.track_buf_spin.setSuffix(" frames")

        self.inf_fps_spin = QDoubleSpinBox()
        self.inf_fps_spin.setRange(1.0, 60.0)
        self.inf_fps_spin.setSingleStep(1.0)

        ai_form.addRow("Pretrained YOLO Model:", det_row)
        ai_form.addRow("Compute Device:", self.device_combo)
        ai_form.addRow("Detection Confidence Threshold:", self.det_conf_spin)
        ai_form.addRow("Tracking Algorithm:", self.tracker_combo)
        ai_form.addRow("Tracking Buffer (occlusion recovery):", self.track_buf_spin)
        ai_form.addRow("Inference FPS Limit:", self.inf_fps_spin)
        ai_lay.addLayout(ai_form)
        root.addWidget(ai_card)

        # 2. Snapshots & Duplicate Prevention Card
        snap_card = QFrame()
        snap_card.setObjectName("Card")
        snap_lay = QVBoxLayout(snap_card)
        snap_lay.addWidget(QLabel("2. Snapshot Storage, Capture Rules & Duplicate Prevention"))
        snap_form = QFormLayout()

        snap_dir_row = QHBoxLayout()
        self.snap_dir_edit = QLineEdit()
        btn_snap_dir = QPushButton("Browse Folder...")
        btn_snap_dir.clicked.connect(self._browse_snap_dir)
        snap_dir_row.addWidget(self.snap_dir_edit, 1)
        snap_dir_row.addWidget(btn_snap_dir)

        self.cap_outside_chk = QCheckBox("Capture Outside Arrival Snapshots")
        self.cap_entry_chk = QCheckBox("Capture Vault Entry Snapshots")
        self.cap_exit_chk = QCheckBox("Capture Vault Exit Snapshots")

        self.dup_interval_spin = QDoubleSpinBox()
        self.dup_interval_spin.setRange(0.5, 60.0)
        self.dup_interval_spin.setSuffix(" sec")

        self.outside_overlap_spin = QDoubleSpinBox()
        self.outside_overlap_spin.setRange(0.10, 1.00)
        self.outside_overlap_spin.setSingleStep(0.05)

        self.outside_retrigger_spin = QSpinBox()
        self.outside_retrigger_spin.setRange(1, 30)
        self.outside_retrigger_spin.setSuffix(" frames outside")

        self.line_deadband_spin = QDoubleSpinBox()
        self.line_deadband_spin.setRange(2.0, 80.0)
        self.line_deadband_spin.setSuffix(" px")

        snap_form.addRow("Snapshot Storage Location:", snap_dir_row)
        snap_form.addRow("", self.cap_outside_chk)
        snap_form.addRow("", self.cap_entry_chk)
        snap_form.addRow("", self.cap_exit_chk)
        snap_form.addRow("Duplicate Prevention Interval:", self.dup_interval_spin)
        snap_form.addRow("Outside Polygon BBox Overlap:", self.outside_overlap_spin)
        snap_form.addRow("Outside Re-arm Delay:", self.outside_retrigger_spin)
        snap_form.addRow("Line Crossing Anti-Jitter Band:", self.line_deadband_spin)
        snap_lay.addLayout(snap_form)
        root.addWidget(snap_card)

        # 3. Alerts & Session Rules Card
        alert_card = QFrame()
        alert_card.setObjectName("Card")
        al_lay = QVBoxLayout(alert_card)
        al_lay.addWidget(QLabel("3. Alert Settings & Session Recovery Rules"))
        al_form = QFormLayout()

        self.alerts_enabled_chk = QCheckBox("Enable System & Activity Alerts")
        self.al_outside_chk = QCheckBox("Alert on Outside Arrival")
        self.al_entry_chk = QCheckBox("Alert on Vault Entry")
        self.al_exit_chk = QCheckBox("Alert on Vault Exit")
        self.al_cam_chk = QCheckBox("Alert on Camera Disconnect / Reconnect")
        self.al_incomp_chk = QCheckBox("Alert on Incomplete / Interrupted Sessions")

        self.ext_stay_spin = QSpinBox()
        self.ext_stay_spin.setRange(10, 86400)
        self.ext_stay_spin.setSuffix(" sec")

        self.track_int_spin = QDoubleSpinBox()
        self.track_int_spin.setRange(1.0, 120.0)
        self.track_int_spin.setSuffix(" sec")

        self.cam_grace_spin = QDoubleSpinBox()
        self.cam_grace_spin.setRange(1.0, 60.0)
        self.cam_grace_spin.setSuffix(" sec")

        al_form.addRow("", self.alerts_enabled_chk)
        al_form.addRow("", self.al_outside_chk)
        al_form.addRow("", self.al_entry_chk)
        al_form.addRow("", self.al_exit_chk)
        al_form.addRow("", self.al_cam_chk)
        al_form.addRow("", self.al_incomp_chk)
        al_form.addRow("Extended Vault Stay Alert:", self.ext_stay_spin)
        al_form.addRow("Incomplete Session Timeout (Cam 2):", self.track_int_spin)
        al_form.addRow("Camera Disconnect Grace Period:", self.cam_grace_spin)
        al_lay.addLayout(al_form)
        root.addWidget(alert_card)

        # 4. Database & Application Preferences Card
        db_card = QFrame()
        db_card.setObjectName("Card")
        db_lay = QVBoxLayout(db_card)
        db_lay.addWidget(QLabel("4. Database Configuration & Application Preferences"))
        db_form = QFormLayout()

        self.db_info_lbl = QLabel("")
        self.db_info_lbl.setWordWrap(True)
        btn_vacuum = QPushButton("Compact Database (VACUUM)")
        btn_vacuum.clicked.connect(self._vacuum_db)

        self.default_overlay_chk = QCheckBox("Show Detection Overlays on Live Dashboard by Default")
        self.video_ms_spin = QSpinBox()
        self.video_ms_spin.setRange(15, 250)
        self.video_ms_spin.setSuffix(" ms")

        db_form.addRow("SQLite Database:", self.db_info_lbl)
        db_form.addRow("", btn_vacuum)
        db_form.addRow("", self.default_overlay_chk)
        db_form.addRow("Video UI Refresh Interval:", self.video_ms_spin)
        db_lay.addLayout(db_form)
        root.addWidget(db_card)

        # Save Button
        save_btn = QPushButton("Save && Apply All Settings")
        save_btn.setObjectName("PrimaryButton")
        save_btn.setMinimumHeight(38)
        save_btn.clicked.connect(self._save_all)
        root.addWidget(save_btn)
        root.addStretch()

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Model", str(self.coordinator.config.paths.models_dir), "Weights (*.pt)"
        )
        if path:
            self.det_model_combo.setCurrentText(path)

    def _browse_snap_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Snapshot Storage Folder", self.snap_dir_edit.text())
        if folder:
            self.snap_dir_edit.setText(folder)

    def _vacuum_db(self) -> None:
        self.coordinator.db.vacuum_database()
        self.load_settings()
        QMessageBox.information(self, "Database", "SQLite database compacted cleanly.")

    def load_settings(self) -> None:
        s = self.coordinator.get_settings_dict()
        ai = s["ai"]
        cr = s["crossing"]
        sn = s["snapshots"]
        al = s["alerts"]
        pr = s["preferences"]
        db_st = s["db_stats"]

        self.det_model_combo.setCurrentText(ai["detection_model"])
        self.device_combo.setCurrentText(ai["device"])
        self.det_conf_spin.setValue(float(ai["detection_confidence"]))
        self.tracker_combo.setCurrentText(ai["tracker_type"])
        self.track_buf_spin.setValue(int(ai["track_buffer"]))
        self.inf_fps_spin.setValue(float(ai["inference_fps"]))

        self.snap_dir_edit.setText(s["snapshot_storage_dir"])
        self.cap_outside_chk.setChecked(bool(sn["capture_outside_arrival"]))
        self.cap_entry_chk.setChecked(bool(sn["capture_vault_entry"]))
        self.cap_exit_chk.setChecked(bool(sn["capture_vault_exit"]))
        self.dup_interval_spin.setValue(float(cr["duplicate_prevention_seconds"]))
        self.outside_overlap_spin.setValue(float(cr["outside_arrival_overlap_ratio"]))
        self.outside_retrigger_spin.setValue(int(cr["outside_retrigger_exit_frames"]))
        self.line_deadband_spin.setValue(float(cr["line_deadband_px"]))

        self.alerts_enabled_chk.setChecked(bool(al["alerts_enabled"]))
        self.al_outside_chk.setChecked(bool(al["alert_on_outside_arrival"]))
        self.al_entry_chk.setChecked(bool(al["alert_on_vault_entry"]))
        self.al_exit_chk.setChecked(bool(al["alert_on_vault_exit"]))
        self.al_cam_chk.setChecked(bool(al["alert_on_camera_events"]))
        self.al_incomp_chk.setChecked(bool(al["alert_on_incomplete_session"]))
        self.ext_stay_spin.setValue(int(al["extended_stay_seconds"]))
        self.track_int_spin.setValue(float(al["tracking_interruption_seconds"]))
        self.cam_grace_spin.setValue(float(al["camera_disconnect_grace_seconds"]))

        self.db_info_lbl.setText(
            f"{db_st['db_path']} ({db_st['size_kb']} KB | "
            f"{db_st['events_count']} events, {db_st['sessions_count']} sessions, "
            f"{db_st['snapshots_count']} snapshots, {db_st['alerts_count']} alerts)"
        )
        self.default_overlay_chk.setChecked(bool(pr["show_ai_overlays_default"]))
        self.video_ms_spin.setValue(int(pr["ui_video_refresh_ms"]))

    def _save_all(self) -> None:
        patch = SettingsUpdate(
            detection_model=self.det_model_combo.currentText().strip(),
            device=self.device_combo.currentText(),
            detection_confidence=self.det_conf_spin.value(),
            tracker_type=self.tracker_combo.currentText(),
            track_buffer=self.track_buf_spin.value(),
            inference_fps=self.inf_fps_spin.value(),
            snapshot_storage_dir=self.snap_dir_edit.text().strip(),
            capture_outside_arrival=self.cap_outside_chk.isChecked(),
            capture_vault_entry=self.cap_entry_chk.isChecked(),
            capture_vault_exit=self.cap_exit_chk.isChecked(),
            duplicate_prevention_seconds=self.dup_interval_spin.value(),
            outside_arrival_overlap_ratio=self.outside_overlap_spin.value(),
            outside_retrigger_exit_frames=self.outside_retrigger_spin.value(),
            line_deadband_px=self.line_deadband_spin.value(),
            alerts_enabled=self.alerts_enabled_chk.isChecked(),
            alert_on_outside_arrival=self.al_outside_chk.isChecked(),
            alert_on_vault_entry=self.al_entry_chk.isChecked(),
            alert_on_vault_exit=self.al_exit_chk.isChecked(),
            alert_on_camera_events=self.al_cam_chk.isChecked(),
            alert_on_incomplete_session=self.al_incomp_chk.isChecked(),
            extended_stay_seconds=self.ext_stay_spin.value(),
            tracking_interruption_seconds=self.track_int_spin.value(),
            camera_disconnect_grace_seconds=self.cam_grace_spin.value(),
            show_ai_overlays_default=self.default_overlay_chk.isChecked(),
            ui_video_refresh_ms=self.video_ms_spin.value(),
        )
        self.coordinator.update_settings(patch)
        self.load_settings()
        QMessageBox.information(self, "Settings Saved", "All settings saved and applied to live workers.")
