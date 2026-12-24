"""Dynamic Camera Configuration (1 to 5 independent cameras, encrypted credentials, live test, connect/disconnect)."""

from __future__ import annotations

import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.models.schemas import (
    CameraConfigIn,
    CameraRole,
    ConnectionStatus,
    RTSPTestRequest,
    RTSPTestResponse,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import build_page_header
from vault_monitor.ui.widgets.stat_card import status_pill_style

_ROLE_CHOICES: tuple[tuple[str, CameraRole], ...] = (
    ("Inside Vault Room", CameraRole.VAULT_ROOM),
    ("Entrance Room", CameraRole.OUTSIDE_ROOM),
    ("Entrance", CameraRole.ENTRANCE),
    ("Corridor", CameraRole.CORRIDOR),
    ("Restricted Area", CameraRole.RESTRICTED_AREA),
    ("General Monitoring", CameraRole.GENERAL_MONITORING),
)

_CAMERA_TYPES: tuple[str, ...] = (
    "RTSP IP Camera",
    "ONVIF / Network Stream",
    "Video File",
    "USB / Local Device",
    "Synthetic Stream",
)

_RESOLUTION_PRESETS: tuple[tuple[str, str], ...] = (
    ("1280 x 720 (HD)", "1280x720"),
    ("1920 x 1080 (Full HD)", "1920x1080"),
    ("2560 x 1440 (QHD)", "2560x1440"),
    ("640 x 480 (SD)", "640x480"),
    ("Custom", ""),
)


def _human_connection_status(status: ConnectionStatus, test_override: str | None = None) -> str:
    if test_override:
        return test_override
    return {
        ConnectionStatus.UNCONFIGURED: "Not Configured",
        ConnectionStatus.CONNECTED: "Connected",
        ConnectionStatus.DISCONNECTED: "Disconnected",
        ConnectionStatus.CONNECTING: "Reconnecting",
        ConnectionStatus.RECONNECTING: "Reconnecting",
        ConnectionStatus.ERROR: "Connection Failed",
    }.get(status, "Disconnected")


class CameraConfigPanel(QFrame):
    """Independent configuration card for a single camera (Camera 01 .. Camera 05)."""

    test_completed = Signal(object)
    config_saved = Signal(int)

    def __init__(self, camera_id: int, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.camera_id = camera_id
        self.coordinator = coordinator
        self._test_status_override: str | None = None
        self._editing_enabled = True
        self.setObjectName("Card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumSize(460, 400)
        self.test_completed.connect(self._on_test_result)
        self._build_ui()
        self.setMinimumHeight(max(400, self.sizeHint().height()))
        self.load_from_db()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        self.id_badge = QLabel(f"Camera {self.camera_id:02d}")
        self.id_badge.setStyleSheet(
            "background-color: #172A46; color: #60A5FA; border: 1px solid #3B82F6; "
            "border-radius: 6px; padding: 3px 9px; font-weight: 700; font-size: 12px;"
        )
        self.header_title = QLabel(f"Camera {self.camera_id:02d} Configuration")
        self.header_title.setStyleSheet("font-size: 14px; font-weight: 700; color: #F8FAFC;")
        self.status_badge = QLabel("Not Configured")
        self.status_badge.setStyleSheet(status_pill_style("Not Configured"))
        hdr.addWidget(self.id_badge)
        hdr.addWidget(self.header_title)
        hdr.addStretch()
        hdr.addWidget(self.status_badge)
        lay.addLayout(hdr)

        form = QFormLayout()
        form.setSpacing(6)

        self.id_readonly = QLineEdit(f"CAM-{self.camera_id:02d}")
        self.id_readonly.setReadOnly(True)
        self.id_readonly.setMaximumWidth(95)

        self.name_edit = QLineEdit()
        id_name_row = QHBoxLayout()
        id_name_row.addWidget(self.id_readonly)
        id_name_row.addWidget(self.name_edit, 1)

        self.role_combo = QComboBox()
        for label, role in _ROLE_CHOICES:
            self.role_combo.addItem(label, role)
        self.location_edit = QLineEdit()
        self.location_edit.setPlaceholderText("e.g. Vault Corridor North")

        role_loc_row = QHBoxLayout()
        role_loc_row.addWidget(self.role_combo, 1)
        role_loc_row.addWidget(self.location_edit, 1)

        self.type_combo = QComboBox()
        self.type_combo.addItems(list(_CAMERA_TYPES))
        self.enabled_chk = QCheckBox("Enable Camera")
        type_en_row = QHBoxLayout()
        type_en_row.addWidget(self.type_combo, 1)
        type_en_row.addWidget(self.enabled_chk)

        self.ip_edit = QLineEdit()
        self.ip_edit.setPlaceholderText("e.g. 192.168.1.100:554")
        self.rtsp_edit = QLineEdit()
        self.rtsp_edit.setPlaceholderText("rtsp://username:password@192.168.1.100:554/stream1")
        net_row = QHBoxLayout()
        net_row.addWidget(self.ip_edit, 1)
        net_row.addWidget(self.rtsp_edit, 2)

        self.user_edit = QLineEdit()
        self.user_edit.setPlaceholderText("Username")
        self.pass_edit = QLineEdit()
        self.pass_edit.setEchoMode(QLineEdit.Password)
        self.pass_edit.setPlaceholderText("Password (blank keeps saved)")
        cred_row = QHBoxLayout()
        cred_row.addWidget(self.user_edit, 1)
        cred_row.addWidget(self.pass_edit, 1)

        res_row = QHBoxLayout()
        self.res_preset_combo = QComboBox()
        for label, dims in _RESOLUTION_PRESETS:
            self.res_preset_combo.addItem(label, dims)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(160, 7680)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(120, 4320)
        self.res_preset_combo.currentIndexChanged.connect(self._on_res_preset_changed)
        res_row.addWidget(self.res_preset_combo, 1)
        res_row.addWidget(self.width_spin)
        res_row.addWidget(QLabel("x"))
        res_row.addWidget(self.height_spin)

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 120)
        self.fps_spin.setSuffix(" fps")

        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(1.0, 60.0)
        self.timeout_spin.setSingleStep(0.5)
        self.timeout_spin.setPrefix("Timeout ")
        self.timeout_spin.setSuffix("s")

        self.reconnect_spin = QDoubleSpinBox()
        self.reconnect_spin.setRange(0.5, 120.0)
        self.reconnect_spin.setSingleStep(0.5)
        self.reconnect_spin.setPrefix("Retry ")
        self.reconnect_spin.setSuffix("s")

        timing_row = QHBoxLayout()
        timing_row.addWidget(self.fps_spin, 1)
        timing_row.addWidget(self.timeout_spin, 1)
        timing_row.addWidget(self.reconnect_spin, 1)

        form.addRow("ID / Name:", id_name_row)
        form.addRow("Role / Location:", role_loc_row)
        form.addRow("Type / State:", type_en_row)
        self.rules_combo = QComboBox()
        self.rules_combo.addItems(["Default", "Custom"])
        self.rules_combo.setToolTip("Default uses built-in camera rules; Custom uses rules assigned in Rule Engine.")
        form.addRow("Rules:", self.rules_combo)
        form.addRow("IP / RTSP URL:", net_row)
        form.addRow("Credentials:", cred_row)
        form.addRow("Resolution:", res_row)
        form.addRow("Stream Timing:", timing_row)
        self.capture_interval = QSpinBox()
        self.capture_interval.setRange(0, 86400)
        self.capture_interval.setSpecialValueText("Off")
        self.capture_interval.setSuffix(" seconds between detections")
        self.capture_interval.setValue(self.coordinator.db.get_setting(f"snapshot_interval_{self.camera_id}", 0))
        form.addRow("General snapshots:", self.capture_interval)
        lay.addLayout(form)

        for field_w in (
            self.id_readonly,
            self.name_edit,
            self.role_combo,
            self.location_edit,
            self.type_combo,
            self.ip_edit,
            self.rtsp_edit,
            self.user_edit,
            self.pass_edit,
            self.res_preset_combo,
            self.width_spin,
            self.height_spin,
            self.fps_spin,
            self.timeout_spin,
            self.capture_interval,
            self.reconnect_spin,
        ):
            field_w.setMinimumHeight(28)

        # File / Synthetic Stream helpers
        helper_row = QHBoxLayout()
        self.browse_btn = QPushButton("Browse Video File...")
        self.browse_btn.clicked.connect(self._browse_video)
        self.sim_btn = QPushButton("Use Synthetic Demo Stream")
        self.sim_btn.clicked.connect(self._fill_synthetic)
        helper_row.addWidget(self.browse_btn)
        helper_row.addWidget(self.sim_btn)
        helper_row.addStretch()
        lay.addLayout(helper_row)

        # Camera actions: Test Connection | Connect | Disconnect | Save | Edit
        btn_row = QHBoxLayout()
        self.test_btn = QPushButton("Test Connection")
        self.test_btn.clicked.connect(self._test_connection)
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setObjectName("SuccessButton")
        self.connect_btn.clicked.connect(self._connect_cam)
        self.disconnect_btn = QPushButton("Disconnect")
        self.disconnect_btn.setObjectName("DangerButton")
        self.disconnect_btn.clicked.connect(self._disconnect_cam)
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.clicked.connect(self._save_camera)
        self.edit_btn = QPushButton("Edit")
        self.edit_btn.setCheckable(True)
        self.edit_btn.setChecked(True)
        self.edit_btn.toggled.connect(self._set_edit_mode)
        for b in (self.test_btn, self.connect_btn, self.disconnect_btn, self.save_btn, self.edit_btn):
            btn_row.addWidget(b)
        lay.addLayout(btn_row)

        self.result_lbl = QLabel("")
        self.result_lbl.setWordWrap(True)
        self.result_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        lay.addWidget(self.result_lbl)

    def _on_res_preset_changed(self) -> None:
        key = str(self.res_preset_combo.currentData() or "")
        if "x" in key:
            w_str, h_str = key.split("x", 1)
            self.width_spin.setValue(int(w_str))
            self.height_spin.setValue(int(h_str))

    def _set_edit_mode(self, editable: bool) -> None:
        self._editing_enabled = editable
        self.edit_btn.setText("Lock View" if editable else "Edit")
        for w in (
            self.name_edit,
            self.role_combo,
            self.location_edit,
            self.type_combo,
            self.ip_edit,
            self.rtsp_edit,
            self.user_edit,
            self.pass_edit,
            self.res_preset_combo,
            self.width_spin,
            self.height_spin,
            self.fps_spin,
            self.timeout_spin,
            self.capture_interval,
            self.reconnect_spin,
            self.enabled_chk,
            self.rules_combo,
            self.browse_btn,
            self.sim_btn,
            self.save_btn,
        ):
            w.setEnabled(editable)

    def load_from_db(self) -> None:
        cam = self.coordinator.camera_manager.get_camera_status(self.camera_id)
        if not cam:
            return
        self.name_edit.setText(cam.name)
        idx = self.role_combo.findData(cam.role)
        if idx >= 0:
            self.role_combo.setCurrentIndex(idx)
        self.location_edit.setText(getattr(cam, "location", "") or "")
        t_idx = self.type_combo.findText(getattr(cam, "camera_type", "RTSP IP Camera") or "RTSP IP Camera")
        if t_idx >= 0:
            self.type_combo.setCurrentIndex(t_idx)
        self.ip_edit.setText(cam.ip_address)
        self.rtsp_edit.setText(cam.rtsp_url_masked)
        self.user_edit.setText(cam.username)
        self.pass_edit.clear()
        if cam.has_password:
            self.pass_edit.setPlaceholderText("Stored (encrypted) — leave blank to keep")
        self.width_spin.setValue(cam.resolution_width)
        self.height_spin.setValue(cam.resolution_height)
        p_idx = self.res_preset_combo.findData(f"{cam.resolution_width}x{cam.resolution_height}")
        self.res_preset_combo.blockSignals(True)
        self.res_preset_combo.setCurrentIndex(p_idx if p_idx >= 0 else (self.res_preset_combo.count() - 1))
        self.res_preset_combo.blockSignals(False)
        self.fps_spin.setValue(cam.fps)
        self.timeout_spin.setValue(cam.connection_timeout_sec)
        self.reconnect_spin.setValue(float(getattr(cam, "reconnect_interval_sec", 3.0) or 3.0))
        self.enabled_chk.setChecked(cam.enabled)
        self.rules_combo.setCurrentText(self.coordinator.policies.mode(self.camera_id))
        self.refresh_status()

    def refresh_status(self) -> None:
        cam = self.coordinator.camera_manager.get_camera_status(self.camera_id)
        if not cam:
            return
        self.header_title.setText(f"{cam.name}")
        if cam.connection_status == ConnectionStatus.CONNECTED:
            self._test_status_override = None
        label = _human_connection_status(cam.connection_status, self._test_status_override)
        self.status_badge.setText(label)
        self.status_badge.setStyleSheet(status_pill_style(label))
        if cam.last_error and cam.connection_status != ConnectionStatus.CONNECTED and not self._test_status_override:
            self.result_lbl.setText(f"Stream status: {cam.last_error}")
            self.result_lbl.setStyleSheet("color: #F59E0B; font-size: 12px;")

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "", "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)"
        )
        if path:
            self.rtsp_edit.setText(path)
            t_idx = self.type_combo.findText("Video File")
            if t_idx >= 0:
                self.type_combo.setCurrentIndex(t_idx)

    def _fill_synthetic(self) -> None:
        self.rtsp_edit.setText("sim://vault" if self.camera_id == 1 else ("sim://outside" if self.camera_id == 2 else f"sim://cam{self.camera_id}"))
        self.ip_edit.setText("")
        t_idx = self.type_combo.findText("Synthetic Stream")
        if t_idx >= 0:
            self.type_combo.setCurrentIndex(t_idx)

    def _test_connection(self) -> None:
        self.test_btn.setEnabled(False)
        self._test_status_override = "Testing"
        self.status_badge.setText("Testing")
        self.status_badge.setStyleSheet(status_pill_style("Testing"))
        self.result_lbl.setText("Testing stream availability...")
        self.result_lbl.setStyleSheet("color: #FBBF24; font-size: 12px;")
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
            self._test_status_override = "Connection Successful"
            self.status_badge.setText("Connection Successful")
            self.status_badge.setStyleSheet(status_pill_style("Connection Successful"))
            self.result_lbl.setText(
                f"Connection Successful: {res.message} ({res.frame_width}x{res.frame_height}, {res.fps} FPS, {res.latency_ms} ms)"
            )
            self.result_lbl.setStyleSheet("color: #4ADE80; font-size: 12px;")
        else:
            self._test_status_override = "Connection Failed"
            self.status_badge.setText("Connection Failed")
            self.status_badge.setStyleSheet(status_pill_style("Connection Failed"))
            self.result_lbl.setText(f"Connection Failed: {res.message} ({res.latency_ms} ms)")
            self.result_lbl.setStyleSheet("color: #F87171; font-size: 12px;")

    def _save_camera(self) -> None:
        self._test_status_override = None
        raw_url = self.rtsp_edit.text().strip()
        if "****" in raw_url:
            resolved = self.coordinator.db.get_camera_resolved_rtsp(self.camera_id)
            raw_url = resolved["rtsp_url"] if resolved else ""

        role = self.role_combo.currentData() or CameraRole.GENERAL_MONITORING
        cfg = CameraConfigIn(
            id=self.camera_id,
            name=self.name_edit.text().strip() or f"Camera {self.camera_id:02d}",
            role=role,
            location=self.location_edit.text().strip(),
            camera_type=self.type_combo.currentText(),
            ip_address=self.ip_edit.text().strip(),
            rtsp_url=raw_url,
            username=self.user_edit.text().strip(),
            password=self.pass_edit.text(),
            keep_existing_password=(not bool(self.pass_edit.text())),
            resolution_width=self.width_spin.value(),
            resolution_height=self.height_spin.value(),
            fps=self.fps_spin.value(),
            connection_timeout_sec=self.timeout_spin.value(),
            reconnect_interval_sec=self.reconnect_spin.value(),
            enabled=self.enabled_chk.isChecked(),
        )
        saved = self.coordinator.configure_camera(cfg, snapshot_interval=self.capture_interval.value())
        self.coordinator.policies.set_mode(self.camera_id, self.rules_combo.currentText())
        self.rtsp_edit.setText(saved.rtsp_url_masked)
        self.pass_edit.clear()
        self.result_lbl.setText("Configuration applied to this camera." if self.coordinator._active_run
                                else "Configuration saved securely (encrypted credentials). Click Connect to start stream.")
        self.result_lbl.setStyleSheet("color: #60A5FA; font-size: 12px;")
        self.refresh_status()
        self.config_saved.emit(self.camera_id)

    def _connect_cam(self) -> None:
        self._test_status_override = None
        self.coordinator.camera_manager.connect_camera(self.camera_id)
        self.coordinator.sync_camera_workers()
        self.result_lbl.setText("Connecting stream...")
        self.result_lbl.setStyleSheet("color: #60A5FA; font-size: 12px;")
        self.refresh_status()
        self.config_saved.emit(self.camera_id)

    def _disconnect_cam(self) -> None:
        self._test_status_override = None
        self.coordinator.camera_manager.disconnect_camera(self.camera_id)
        self.result_lbl.setText("Stream disconnected by administrator.")
        self.result_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.refresh_status()
        self.config_saved.emit(self.camera_id)


class CameraConfigView(QWidget):
    """Dynamic Camera Configuration supporting 1 to 5 independent IP cameras."""

    cameras_changed = Signal()

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self.count_buttons: dict[int, QPushButton] = {}
        self.camera_panels: dict[int, CameraConfigPanel] = {}
        self._build_ui()
        self._rebuild_cards(self.coordinator.camera_manager.configured_camera_count)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        outer.addWidget(
            build_page_header(
                "Camera Configuration",
                "Dynamic 1–5 Camera Setup, Encrypted Credentials & Independent Stream Controls",
            )
        )

        # Camera Count Selector Bar: 1 | 2 | 3 | 4 | 5
        selector_card = QFrame()
        selector_card.setObjectName("Card")
        s_lay = QHBoxLayout(selector_card)
        s_lay.setContentsMargins(14, 10, 14, 10)
        s_lay.setSpacing(8)
        lbl = QLabel("Configured Camera Count:")
        lbl.setStyleSheet("font-weight: 700; color: #F8FAFC; font-size: 13px;")
        s_lay.addWidget(lbl)

        self._count_group = QButtonGroup(self)
        self._count_group.setExclusive(True)
        cur_cnt = self.coordinator.camera_manager.configured_camera_count
        for n in range(1, 6):
            btn = QPushButton(str(n))
            btn.setCheckable(True)
            btn.setFixedWidth(44)
            btn.setChecked(n == cur_cnt)
            btn.clicked.connect(lambda _chk=False, count=n: self._on_count_selected(count))
            self._count_group.addButton(btn, n)
            self.count_buttons[n] = btn
            s_lay.addWidget(btn)

        for delta, title in ((1, "+ Add"), (-1, "Remove last")):
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, d=delta: self._on_count_selected(
                self.coordinator.camera_manager.configured_camera_count + d))
            s_lay.addWidget(button)
        self.count_hint_lbl = QLabel(
            f"Showing Camera 01 through Camera {cur_cnt:02d}. Reducing count preserves historical camera records and ROIs."
        )
        self.count_hint_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        s_lay.addSpacing(10)
        s_lay.addWidget(self.count_hint_lbl, 1)
        outer.addWidget(selector_card)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self._cards_host = QWidget()
        host_vbox = QVBoxLayout(self._cards_host)
        host_vbox.setContentsMargins(0, 0, 0, 0)
        host_vbox.setSpacing(0)
        self._cards_grid = QGridLayout()
        self._cards_grid.setContentsMargins(0, 0, 0, 0)
        self._cards_grid.setSpacing(12)
        host_vbox.addLayout(self._cards_grid)
        host_vbox.addStretch(1)
        scroll.setWidget(self._cards_host)
        outer.addWidget(scroll, 1)

    @property
    def cam1_panel(self) -> CameraConfigPanel | None:
        return self.camera_panels.get(1)

    @property
    def cam2_panel(self) -> CameraConfigPanel | None:
        return self.camera_panels.get(2)

    def _on_count_selected(self, count: int) -> None:
        eff = self.coordinator.sync_camera_workers(count)
        self._rebuild_cards(eff)
        self.cameras_changed.emit()

    def _rebuild_cards(self, count: int) -> None:
        while self._cards_grid.count():
            item = self._cards_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.camera_panels.clear()

        for cid in range(1, count + 1):
            panel = CameraConfigPanel(cid, self.coordinator)
            panel.config_saved.connect(lambda _cid: self.cameras_changed.emit())
            self.camera_panels[cid] = panel
            row = (cid - 1) // 2
            col = (cid - 1) % 2
            self._cards_grid.addWidget(panel, row, col)
        self._cards_host.adjustSize()
        self.count_hint_lbl.setText(
            f"Showing Camera 01{' through Camera ' + f'{count:02d}' if count > 1 else ''}. "
            "Reducing count preserves historical camera records and ROIs."
        )
        if count in self.count_buttons:
            self.count_buttons[count].setChecked(True)

    def refresh_statuses(self) -> None:
        for panel in self.camera_panels.values():
            panel.refresh_status()
