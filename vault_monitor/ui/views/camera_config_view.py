"""Page 3: Camera Configuration — independent Outside and Inside IP camera settings, Connect/Disconnect, and Test."""

from __future__ import annotations

import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.models.schemas import CameraConfigIn, CameraRole, RTSPTestRequest, RTSPTestResponse
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.widgets.stat_card import status_pill_style


class CameraConfigPanel(QFrame):
    """Independent configuration panel for Outside or Inside IP Camera."""

    test_completed = Signal(object)

    def __init__(self, camera_id: int, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.camera_id = camera_id
        self.coordinator = coordinator
        self.setObjectName("Card")
        self.test_completed.connect(self._on_test_result)
        self._build_ui()
        self.load_from_db()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        role_title = "Outside Room Camera (Camera 1)" if self.camera_id == 1 else "Inside Vault Camera (Camera 2)"
        title = QLabel(role_title)
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        self.status_badge = QLabel("UNCONFIGURED")
        self.status_badge.setStyleSheet(status_pill_style("UNCONFIGURED"))
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(self.status_badge)
        lay.addLayout(hdr)

        form = QFormLayout()
        form.setSpacing(8)
        self.name_edit = QLineEdit()
        self.ip_edit = QLineEdit()
        self.ip_edit.setPlaceholderText("e.g. 192.168.1.100:554")
        self.rtsp_edit = QLineEdit()
        self.rtsp_edit.setPlaceholderText("rtsp://username:password@192.168.1.100:554/stream1")
        self.user_edit = QLineEdit()
        self.pass_edit = QLineEdit()
        self.pass_edit.setEchoMode(QLineEdit.Password)
        self.pass_edit.setPlaceholderText("Leave blank to keep stored password")

        res_row = QHBoxLayout()
        self.width_spin = QSpinBox()
        self.width_spin.setRange(160, 7680)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(120, 4320)
        res_row.addWidget(self.width_spin)
        res_row.addWidget(QLabel("x"))
        res_row.addWidget(self.height_spin)

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 120)

        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(1.0, 60.0)
        self.timeout_spin.setSingleStep(0.5)
        self.timeout_spin.setSuffix(" sec")

        self.enabled_chk = QCheckBox("Auto-connect on startup")

        form.addRow("Camera Name:", self.name_edit)
        form.addRow("IP Address:", self.ip_edit)
        form.addRow("RTSP URL:", self.rtsp_edit)
        form.addRow("Username:", self.user_edit)
        form.addRow("Password:", self.pass_edit)
        form.addRow("Resolution:", res_row)
        form.addRow("FPS:", self.fps_spin)
        form.addRow("Connection Timeout:", self.timeout_spin)
        form.addRow("", self.enabled_chk)
        lay.addLayout(form)

        # File / Synthetic Stream helpers
        helper_row = QHBoxLayout()
        btn_browse = QPushButton("Browse Video File...")
        btn_browse.clicked.connect(self._browse_video)
        btn_sim = QPushButton("Use Synthetic Demo Stream")
        btn_sim.clicked.connect(self._fill_synthetic)
        helper_row.addWidget(btn_browse)
        helper_row.addWidget(btn_sim)
        helper_row.addStretch()
        lay.addLayout(helper_row)

        # Connection Controls: Test | Save & Connect | Connect | Disconnect
        btn_row = QHBoxLayout()
        self.test_btn = QPushButton("Test Connection")
        self.test_btn.clicked.connect(self._test_connection)
        self.save_btn = QPushButton("Save & Apply")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.clicked.connect(self._save_camera)
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setObjectName("SuccessButton")
        self.connect_btn.clicked.connect(self._connect_cam)
        self.disconnect_btn = QPushButton("Disconnect")
        self.disconnect_btn.setObjectName("DangerButton")
        self.disconnect_btn.clicked.connect(self._disconnect_cam)
        for b in (self.test_btn, self.save_btn, self.connect_btn, self.disconnect_btn):
            btn_row.addWidget(b)
        lay.addLayout(btn_row)

        self.result_lbl = QLabel("")
        self.result_lbl.setWordWrap(True)
        self.result_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        lay.addWidget(self.result_lbl)

    def load_from_db(self) -> None:
        cam = self.coordinator.camera_manager.get_camera_status(self.camera_id)
        if not cam:
            return
        self.name_edit.setText(cam.name)
        self.ip_edit.setText(cam.ip_address)
        self.rtsp_edit.setText(cam.rtsp_url_masked)
        self.user_edit.setText(cam.username)
        self.pass_edit.clear()
        if cam.has_password:
            self.pass_edit.setPlaceholderText("Stored (encrypted) — leave blank to keep")
        self.width_spin.setValue(cam.resolution_width)
        self.height_spin.setValue(cam.resolution_height)
        self.fps_spin.setValue(cam.fps)
        self.timeout_spin.setValue(cam.connection_timeout_sec)
        self.enabled_chk.setChecked(cam.enabled)
        self.refresh_status()

    def refresh_status(self) -> None:
        cam = self.coordinator.camera_manager.get_camera_status(self.camera_id)
        if cam:
            self.status_badge.setText(cam.connection_status.value)
            self.status_badge.setStyleSheet(status_pill_style(cam.connection_status.value))
            if cam.last_error and cam.connection_status.value != "CONNECTED":
                self.result_lbl.setText(f"Stream status: {cam.last_error}")
                self.result_lbl.setStyleSheet("color: #d29922; font-size: 12px;")

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "", "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)"
        )
        if path:
            self.rtsp_edit.setText(path)

    def _fill_synthetic(self) -> None:
        self.rtsp_edit.setText("sim://outside" if self.camera_id == 1 else "sim://vault")
        self.ip_edit.setText("")

    def _test_connection(self) -> None:
        self.test_btn.setEnabled(False)
        self.result_lbl.setText("Testing RTSP connection...")
        self.result_lbl.setStyleSheet("color: #d29922; font-size: 12px;")
        raw_url = self.rtsp_edit.text().strip()
        if "****" in raw_url:
            raw_url = ""
        req = RTSPTestRequest(
            ip_address=self.ip_edit.text().strip(),
            rtsp_url=raw_url,
            username=self.user_edit.text().strip(),
            password=self.pass_edit.text(),
            connection_timeout_sec=self.timeout_spin.value(),
        )

        def _worker() -> None:
            res = self.coordinator.camera_manager.test_rtsp(req, existing_camera_id=self.camera_id)
            self.test_completed.emit(res)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_test_result(self, res: RTSPTestResponse) -> None:
        self.test_btn.setEnabled(True)
        if res.success:
            self.result_lbl.setText(
                f"SUCCESS: {res.message} ({res.frame_width}x{res.frame_height}, {res.fps} FPS, {res.latency_ms} ms)"
            )
            self.result_lbl.setStyleSheet("color: #3fb950; font-size: 12px;")
        else:
            self.result_lbl.setText(f"FAILED: {res.message} ({res.latency_ms} ms)")
            self.result_lbl.setStyleSheet("color: #f85149; font-size: 12px;")

    def _save_camera(self) -> None:
        raw_url = self.rtsp_edit.text().strip()
        if "****" in raw_url:
            resolved = self.coordinator.db.get_camera_resolved_rtsp(self.camera_id)
            raw_url = resolved["rtsp_url"] if resolved else ""

        cfg = CameraConfigIn(
            id=self.camera_id,
            name=self.name_edit.text().strip() or f"Camera {self.camera_id}",
            role=CameraRole.OUTSIDE_ROOM if self.camera_id == 1 else CameraRole.VAULT_ROOM,
            ip_address=self.ip_edit.text().strip(),
            rtsp_url=raw_url,
            username=self.user_edit.text().strip(),
            password=self.pass_edit.text(),
            keep_existing_password=(not bool(self.pass_edit.text())),
            resolution_width=self.width_spin.value(),
            resolution_height=self.height_spin.value(),
            fps=self.fps_spin.value(),
            connection_timeout_sec=self.timeout_spin.value(),
            enabled=self.enabled_chk.isChecked(),
        )
        saved = self.coordinator.camera_manager.save_and_apply_camera(cfg)
        self.rtsp_edit.setText(saved.rtsp_url_masked)
        self.pass_edit.clear()
        self.result_lbl.setText("Configuration saved securely (encrypted credentials) and applied.")
        self.result_lbl.setStyleSheet("color: #3fb950; font-size: 12px;")
        self.refresh_status()

    def _connect_cam(self) -> None:
        self.coordinator.camera_manager.connect_camera(self.camera_id)
        self.result_lbl.setText("Connecting stream...")
        self.result_lbl.setStyleSheet("color: #58a6ff; font-size: 12px;")
        self.refresh_status()

    def _disconnect_cam(self) -> None:
        self.coordinator.camera_manager.disconnect_camera(self.camera_id)
        self.result_lbl.setText("Stream disconnected by administrator.")
        self.result_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        self.refresh_status()


class CameraConfigView(QWidget):
    """Independent configuration page for Outside and Inside Room IP cameras."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(12)

        info = QLabel(
            "Configure Outside Room Camera (Camera 1) and Inside Vault Camera (Camera 2) independently. "
            "Credentials are encrypted at rest; AI & tracking settings are configured under the Settings tab."
        )
        info.setStyleSheet("color: #8b949e; font-size: 12px;")
        info.setWordWrap(True)
        root.addWidget(info)

        cams_row = QHBoxLayout()
        cams_row.setSpacing(12)
        self.cam1_panel = CameraConfigPanel(1, self.coordinator)
        self.cam2_panel = CameraConfigPanel(2, self.coordinator)
        cams_row.addWidget(self.cam1_panel)
        cams_row.addWidget(self.cam2_panel)
        root.addLayout(cams_row)
        root.addStretch()

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def refresh_statuses(self) -> None:
        self.cam1_panel.refresh_status()
        self.cam2_panel.refresh_status()
