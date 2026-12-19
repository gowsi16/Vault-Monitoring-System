"""Page 1: Live Dashboard — clean side-by-side cameras, double-click full screen with specs, and unified Live Activity."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.theme import DARK_QSS
from vault_monitor.ui.widgets.stat_card import StatCard, status_pill_style
from vault_monitor.ui.widgets.video_canvas import VideoCanvas


class SnapshotPreviewDialog(QDialog):
    """Modal viewer displaying a full snapshot image alongside event metadata."""

    def __init__(self, image_path: str, metadata_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Vault Event Snapshot Details")
        self.resize(860, 620)
        layout = QVBoxLayout(self)
        img_label = QLabel()
        img_label.setAlignment(Qt.AlignCenter)
        pix = QPixmap(image_path)
        if not pix.isNull():
            img_label.setPixmap(pix.scaled(820, 500, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            img_label.setText(f"Unable to load snapshot: {image_path}")
        meta_lbl = QLabel(metadata_text)
        meta_lbl.setWordWrap(True)
        meta_lbl.setStyleSheet("color: #8b949e; padding: 8px; background: #161b22; border-radius: 6px;")
        layout.addWidget(img_label, 1)
        layout.addWidget(meta_lbl)


def _get_cached_icon(cache: dict[str, QIcon], path_str: str | None, size: tuple[int, int] = (72, 46)) -> QIcon | None:
    if not path_str:
        return None
    cache_key = f"{size[0]}x{size[1]}:{path_str}"
    icon = cache.get(cache_key)
    if icon is not None:
        return icon
    if Path(path_str).is_file():
        pix = QPixmap(path_str)
        if not pix.isNull():
            icon = QIcon(pix.scaled(size[0], size[1], Qt.KeepAspectRatio, Qt.SmoothTransformation))
            if len(cache) > 200:
                cache.pop(next(iter(cache)))
            cache[cache_key] = icon
            return icon
    return None


class CameraFullScreenDialog(QDialog):
    """Full-screen live camera window displaying HD video + per-camera specs, occupancy, and entry/exit counts."""

    def __init__(
        self,
        camera_id: int,
        coordinator: VaultSystemCoordinator,
        show_overlays: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.camera_id = camera_id
        self.coordinator = coordinator
        self._icon_cache: dict[str, QIcon] = {}
        self._last_events_sig: tuple | None = None
        role_title = "CAMERA 1 — OUTSIDE ROOM" if camera_id == 1 else "CAMERA 2 — INSIDE VAULT ROOM"
        self.setWindowTitle(f"VaultGuard AI — {role_title} (Full Screen)")
        self.setStyleSheet(DARK_QSS)
        self._build_ui(role_title, show_overlays)
        self.refresh_video()
        self.refresh_data()

    def _build_ui(self, role_title: str, show_overlays: bool) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)

        # Top HUD Header Bar
        hdr_card = QFrame()
        hdr_card.setObjectName("Card")
        hdr = QHBoxLayout(hdr_card)
        hdr.setContentsMargins(14, 8, 14, 8)
        hdr.setSpacing(12)

        self.title_lbl = QLabel(role_title)
        color = "#58a6ff" if self.camera_id == 1 else "#3fb950"
        self.title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {color};")
        self.status_lbl = QLabel("UNCONFIGURED")
        self.status_lbl.setStyleSheet(status_pill_style("UNCONFIGURED"))
        self.quick_spec_lbl = QLabel("0.0 FPS | AI 0 ms")
        self.quick_spec_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")

        self.overlay_chk = QCheckBox("AI Overlays & Zones")
        self.overlay_chk.setChecked(show_overlays)
        self.overlay_chk.toggled.connect(self._toggle_overlays)

        btn_exit = QPushButton("Exit Full Screen (Esc)")
        btn_exit.setObjectName("PrimaryButton")
        btn_exit.clicked.connect(self.close)

        hdr.addWidget(self.title_lbl)
        hdr.addWidget(self.status_lbl)
        hdr.addWidget(self.quick_spec_lbl)
        hdr.addStretch()
        hdr.addWidget(self.overlay_chk)
        hdr.addWidget(btn_exit)
        root.addWidget(hdr_card)

        # Body: Full-Screen Video Feed + Side Specs / Stats / Events Panel
        body = QHBoxLayout()
        body.setSpacing(12)

        self.canvas = VideoCanvas("Connecting camera stream... (Double-click or press Esc to exit)", interactive=False)
        self.canvas.max_display_width = 1920
        self.canvas.set_show_ai_overlays(show_overlays)
        self.canvas.double_clicked.connect(self.close)
        body.addWidget(self.canvas, 4)

        side = QFrame()
        side.setObjectName("Card")
        side.setFixedWidth(350)
        s_lay = QVBoxLayout(side)
        s_lay.setContentsMargins(12, 12, 12, 12)
        s_lay.setSpacing(10)

        # 2x2 Per-Camera Metrics Grid (Count, Arrivals/Inside, Entries, Exits)
        grid = QGridLayout()
        grid.setSpacing(8)
        if self.camera_id == 1:
            self.card_count = StatCard("Live Outside Count", "0", "Outside Room live", "#58a6ff")
            self.card_extra = StatCard("Polygon Arrivals Today", "0", "Outside zone arrivals", "#d29922")
            self.card_entry = StatCard("Confirmed Entries", "0", "Doorway entry traversals", "#3fb950")
            self.card_exit = StatCard("Confirmed Exits", "0", "Doorway exit traversals", "#f0883e")
        else:
            self.card_count = StatCard("Live Inside Count (Vault Room)", "0", "Visible inside Vault region", "#3fb950")
            self.card_extra = StatCard("Open Vault Visits", "0", "Active vault sessions", "#58a6ff")
            self.card_entry = StatCard("Confirmed Entries", "0", "Complete doorway entries", "#3fb950")
            self.card_exit = StatCard("Confirmed Exits", "0", "Complete doorway exits", "#f0883e")
        grid.addWidget(self.card_count, 0, 0)
        grid.addWidget(self.card_extra, 0, 1)
        grid.addWidget(self.card_entry, 1, 0)
        grid.addWidget(self.card_exit, 1, 1)
        s_lay.addLayout(grid)

        # Camera Hardware / AI / Zone Spec Sheet
        spec_box = QFrame()
        spec_box.setStyleSheet("background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 6px;")
        sp_lay = QVBoxLayout(spec_box)
        sp_title = QLabel("Camera Specifications & Features")
        sp_title.setStyleSheet("font-weight: 700; color: #e6edf3; font-size: 13px; border: none;")
        self.spec_lbl = QLabel("Loading specs...")
        self.spec_lbl.setWordWrap(True)
        self.spec_lbl.setStyleSheet("color: #8b949e; font-size: 12px; line-height: 1.4; border: none;")
        sp_lay.addWidget(sp_title)
        sp_lay.addWidget(self.spec_lbl)
        s_lay.addWidget(spec_box)

        # Recent Camera-Specific Activity (Double-Click Snapshot to Enlarge)
        ev_hdr = QLabel("Camera Recent Entry / Exit Activity")
        ev_hdr.setStyleSheet("font-weight: 700; font-size: 13px;")
        s_lay.addWidget(ev_hdr)

        self.events_list = QListWidget()
        self.events_list.setIconSize(QSize(72, 46))
        self.events_list.itemDoubleClicked.connect(self._open_event_snapshot)
        s_lay.addWidget(self.events_list, 1)

        body.addWidget(side, 0)
        root.addLayout(body, 1)

    def _toggle_overlays(self, checked: bool) -> None:
        self.canvas.set_show_ai_overlays(checked)

    def _open_event_snapshot(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.UserRole)
        if path and Path(path).is_file():
            SnapshotPreviewDialog(path, item.text(), self).exec()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    def refresh_video(self) -> None:
        cam = self.coordinator.camera_manager.get_camera_status(self.camera_id)
        pkt = self.coordinator.camera_manager.get_latest_frame(self.camera_id)
        view = self.coordinator.workers[self.camera_id].get_latest_view()
        roi = self.coordinator.polygon_manager.get_polygon(self.camera_id)
        lines = self.coordinator.polygon_manager.get_camera_lines(self.camera_id)
        roi_cfg = self.coordinator.polygon_manager.get_roi_config(self.camera_id)
        if cam:
            self.status_lbl.setText(cam.connection_status.value)
            self.status_lbl.setStyleSheet(status_pill_style(cam.connection_status.value))
            res_txt = f"{cam.frame_width or cam.resolution_width}x{cam.frame_height or cam.resolution_height}"
            self.quick_spec_lbl.setText(
                f"{res_txt}  |  {cam.actual_fps:.1f} FPS  |  AI {view.inference_ms:.0f} ms"
            )
            banner = cam.last_error if cam.connection_status.value != "CONNECTED" else ""
        else:
            banner = "Unconfigured"
        self.canvas.set_frame(
            pkt.frame if pkt else None,
            tracked=view.tracked_persons,
            roi=roi,
            lines_cfg=lines,
            roi_cfg=roi_cfg,
            status_banner=banner,
            frame_seq=pkt.sequence if pkt else -1,
            tracked_updated_at=view.updated_at,
        )

    def refresh_data(self) -> None:
        occ = self.coordinator.occupancy_engine.get_summary()
        cam = self.coordinator.camera_manager.get_camera_status(self.camera_id)
        view = self.coordinator.workers[self.camera_id].get_latest_view()
        roi = self.coordinator.polygon_manager.get_polygon(self.camera_id)
        lines = self.coordinator.polygon_manager.get_camera_lines(self.camera_id)
        roi_cfg = self.coordinator.polygon_manager.get_roi_config(self.camera_id)
        s = self.coordinator.get_settings_dict(include_db_stats=False)
        disp_run_id = occ.get("display_run_id")
        require_manual = self.coordinator.config.require_manual_session

        if self.camera_id == 1:
            tids = occ["outside_track_ids"]
            self.card_count.set_data(str(occ["outside_room_occupancy"]), f"Track IDs: {tids or 'None'}")
            self.card_extra.set_data(str(occ["outside_arrivals_today"]), "Doorway arrivals")
            self.card_entry.set_data(str(occ["outside_entries_today"]), "Doorway entry traversals")
            self.card_exit.set_data(str(occ["outside_exits_today"]), "Doorway exit traversals")
        else:
            tids = occ["vault_track_ids"]
            self.card_count.set_data(str(occ["vault_visual_count"]), f"Track IDs: {tids or 'None'}")
            self.card_extra.set_data(str(occ["people_currently_inside"]), f"Unresolved: {occ['unresolved_visits']}")
            self.card_entry.set_data(str(occ["vault_entries_today"]), "Confirmed doorway entries")
            self.card_exit.set_data(str(occ["vault_exits_today"]), "Confirmed doorway exits")

        dw_txt = f"{len(roi_cfg.polygon_points)} pts" if len(roi_cfg.polygon_points) >= 3 else "Not drawn"
        in_reg_txt = f"{len(roi_cfg.inside_region)} pts" if len(roi_cfg.inside_region) >= 3 else "Not drawn"
        out_reg_txt = f"{len(roi_cfg.outside_region)} pts" if len(roi_cfg.outside_region) >= 3 else "Not drawn"
        out_txt = (
            "Ready"
            if (roi_cfg.outer_line and roi_cfg.outer_line.enabled)
            else ("Legacy" if (lines.entry_line and lines.entry_line.enabled) else "Not drawn")
        )
        in_txt = (
            "Ready"
            if (roi_cfg.inner_line and roi_cfg.inner_line.enabled)
            else ("Legacy" if (lines.exit_line and lines.exit_line.enabled) else "Not drawn")
        )
        pend_in = occ.get("pending_entries_count", 0)
        pend_out = occ.get("pending_exits_count", 0)
        live_states = ", ".join(
            f"ID:{t['track_id']}={t['state']}"
            for t in occ.get("live_tracks_details", [])
            if t.get("camera_id") == self.camera_id
        ) or "None"
        res_txt = f"{(cam.frame_width or cam.resolution_width) if cam else 1280}x{(cam.frame_height or cam.resolution_height) if cam else 720}"
        sess_txt = (
            f"Session #{disp_run_id} ({'RUNNING' if occ.get('session_running') else 'STOPPED'})"
            if disp_run_id is not None
            else ("STOPPED (Ready)" if require_manual else "Continuous")
        )
        self.spec_lbl.setText(
            f"Stream Name: {cam.name if cam else f'Camera {self.camera_id}'}  |  Run: {sess_txt}\n"
            f"Resolution: {res_txt}  |  Actual FPS: {cam.actual_fps if cam else 0.0:.1f} (Cfg {cam.fps if cam else 15})\n"
            f"AI Engine: {s['ai']['detection_model']} ({s['active_device']}) | Tracker: {s['ai']['tracker_type']}\n"
            f"AI Latency: {view.inference_ms:.1f} ms  |  Pending In/Out: {pend_in}/{pend_out}\n"
            f"Zones: Doorway [{dw_txt}] | Inside [{in_reg_txt}] | Outside [{out_reg_txt}] | Outer [{out_txt}] | Inner [{in_txt}]\n"
            f"Live States: {live_states}"
        )

        if require_manual and disp_run_id is None:
            events = []
        else:
            events = self.coordinator.db.list_events(camera_id=self.camera_id, run_id=disp_run_id, limit=25)
        sig = tuple((ev.id, ev.snapshot_path, ev.validation_notes) for ev in events)
        if sig != self._last_events_sig:
            self._last_events_sig = sig
            self.events_list.clear()
            for ev in events:
                sess_txt = f" | Session #{ev.session_id}" if ev.session_id else ""
                txt = f"{ev.timestamp.strftime('%H:%M:%S')} — {ev.event_type.value}\nTrack {ev.track_id}{sess_txt}"
                if " | " in ev.validation_notes:
                    txt += "\n" + ev.validation_notes.split(" | ", 1)[1]
                item = QListWidgetItem(txt)
                icon = _get_cached_icon(self._icon_cache, ev.snapshot_path)
                if icon is not None:
                    item.setIcon(icon)
                if ev.snapshot_path:
                    item.setData(Qt.UserRole, ev.snapshot_path)
                self.events_list.addItem(item)


class DashboardView(QWidget):
    """Primary monitoring screen with clean side-by-side cameras, double-click full screen, and unified Live Activity."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._icon_cache: dict[str, QIcon] = {}
        self._last_activity_sig: tuple | None = None
        self._last_tracks_sig: tuple | None = None
        self._fullscreen_dialog: CameraFullScreenDialog | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Monitoring Session Run Control Bar (Separate Start / Stop Sessions — never merged)
        sess_card = QFrame()
        sess_card.setObjectName("Card")
        s_row = QHBoxLayout(sess_card)
        s_row.setContentsMargins(12, 8, 12, 8)
        s_row.setSpacing(10)

        self.btn_start_session = QPushButton("Start Session")
        self.btn_start_session.setObjectName("SuccessButton")
        self.btn_start_session.clicked.connect(self._on_start_session)

        self.btn_stop_session = QPushButton("Stop Session")
        self.btn_stop_session.setObjectName("DangerButton")
        self.btn_stop_session.setEnabled(False)
        self.btn_stop_session.clicked.connect(self._on_stop_session)

        self.session_status_lbl = QLabel("SESSION STOPPED — Click Start Session to record")
        self.session_status_lbl.setStyleSheet(status_pill_style("DISCONNECTED"))
        self.session_duration_lbl = QLabel("Duration: 00:00:00")
        self.session_duration_lbl.setStyleSheet("color: #8b949e; font-weight: 600;")

        s_row.addWidget(self.btn_start_session)
        s_row.addWidget(self.btn_stop_session)
        s_row.addWidget(self.session_status_lbl)
        s_row.addWidget(self.session_duration_lbl)
        s_row.addStretch()

        hint_lbl = QLabel("Each Start -> Stop creates an isolated session | Double-click camera for Full Screen")
        hint_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        s_row.addWidget(hint_lbl)
        root.addWidget(sess_card)

        # Top 5 Summary Cards (Live Inside, Live Outside, Confirmed Entries, Confirmed Exits, Pending)
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.card_inside = StatCard("Live Inside Count (Vault Room)", "0", "Open visits: 0 | Unresolved: 0", "#3fb950")
        self.card_arrivals = StatCard("Live Outside Count", "0", "Outside Room live", "#58a6ff")
        self.card_entries = StatCard("Confirmed Entries", "0", "Complete doorway entries", "#3fb950")
        self.card_exits = StatCard("Confirmed Exits", "0", "Complete doorway exits", "#f0883e")
        self.card_pending = StatCard("Pending Crossings", "0", "In doorway: 0 in / 0 out", "#d29922")
        for c in (self.card_inside, self.card_arrivals, self.card_entries, self.card_exits, self.card_pending):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)
        self.person_cards = QListWidget()
        self.person_cards.setFlow(QListWidget.Flow.LeftToRight)
        self.person_cards.setIconSize(QSize(56, 76))
        self.person_cards.setSpacing(6)
        self.person_cards.setFixedHeight(92)
        self.person_cards.itemDoubleClicked.connect(self._open_event_snapshot)
        self.person_cards.hide()
        root.addWidget(self.person_cards)

        # Overlay Toggle Bar (Preview shows bounding box + 'person' only; double-click shows all ROI/line details)
        bar = QHBoxLayout()
        self.overlay_chk = QCheckBox("Show Detection Boxes (Double-click camera for Doorway ROI, Lines & Region details)")
        self.overlay_chk.setChecked(self.coordinator.config.preferences.show_ai_overlays_default)
        self.overlay_chk.toggled.connect(self._toggle_overlays)
        bar.addWidget(self.overlay_chk)
        bar.addStretch()
        root.addLayout(bar)

        # Vertical Splitter: Clean Side-by-Side Cameras | Unified Live Activity
        splitter = QSplitter(Qt.Vertical)

        cams_container = QWidget()
        cams_row = QHBoxLayout(cams_container)
        cams_row.setContentsMargins(0, 0, 0, 0)
        cams_row.setSpacing(12)

        # LEFT PANEL: OUTSIDE ROOM CAMERA (Clean feed, no entry/exit strip underneath)
        left_panel = QFrame()
        left_panel.setObjectName("Card")
        l_lay = QVBoxLayout(left_panel)
        l_lay.setContentsMargins(10, 8, 10, 8)
        l_lay.setSpacing(6)
        l_hdr = QHBoxLayout()
        l_title = QLabel("OUTSIDE ROOM CAMERA")
        l_title.setStyleSheet("font-weight: 700; font-size: 14px; color: #58a6ff;")
        self.cam1_count_lbl = QLabel("Outside Count: 0")
        self.cam1_count_lbl.setStyleSheet("font-weight: 600; color: #e6edf3;")
        self.cam1_fps_lbl = QLabel("0.0 FPS")
        self.cam1_fps_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.cam1_status_lbl = QLabel("UNCONFIGURED")
        self.cam1_status_lbl.setStyleSheet(status_pill_style("UNCONFIGURED"))
        l_hdr.addWidget(l_title)
        l_hdr.addStretch()
        l_hdr.addWidget(self.cam1_count_lbl)
        l_hdr.addSpacing(8)
        l_hdr.addWidget(self.cam1_fps_lbl)
        l_hdr.addWidget(self.cam1_status_lbl)
        l_lay.addLayout(l_hdr)

        self.cam1_canvas = VideoCanvas("Configure Outside Room Camera in Camera Configuration (Double-click for Full Screen)", interactive=False)
        self.cam1_canvas.set_detailed_overlay(False)
        self.cam1_canvas.setToolTip("Double-click to open Camera 1 Full Screen with Doorway ROI, Lines & Regions")
        self.cam1_canvas.double_clicked.connect(lambda: self.open_camera_fullscreen(1))
        l_lay.addWidget(self.cam1_canvas, 1)
        cams_row.addWidget(left_panel, 1)

        # RIGHT PANEL: INSIDE VAULT CAMERA (Clean feed, no entry/exit strip underneath)
        right_panel = QFrame()
        right_panel.setObjectName("Card")
        r_lay = QVBoxLayout(right_panel)
        r_lay.setContentsMargins(10, 8, 10, 8)
        r_lay.setSpacing(6)
        r_hdr = QHBoxLayout()
        r_title = QLabel("INSIDE VAULT CAMERA")
        r_title.setStyleSheet("font-weight: 700; font-size: 14px; color: #3fb950;")
        self.cam2_count_lbl = QLabel("Inside Count: 0")
        self.cam2_count_lbl.setStyleSheet("font-weight: 600; color: #e6edf3;")
        self.cam2_fps_lbl = QLabel("0.0 FPS")
        self.cam2_fps_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.cam2_status_lbl = QLabel("UNCONFIGURED")
        self.cam2_status_lbl.setStyleSheet(status_pill_style("UNCONFIGURED"))
        r_hdr.addWidget(r_title)
        r_hdr.addStretch()
        r_hdr.addWidget(self.cam2_count_lbl)
        r_hdr.addSpacing(8)
        r_hdr.addWidget(self.cam2_fps_lbl)
        r_hdr.addWidget(self.cam2_status_lbl)
        r_lay.addLayout(r_hdr)

        self.cam2_canvas = VideoCanvas("Configure Inside Vault Camera in Camera Configuration (Double-click for Full Screen)", interactive=False)
        self.cam2_canvas.set_detailed_overlay(False)
        self.cam2_canvas.setToolTip("Double-click to open Camera 2 Full Screen with Doorway ROI, Lines & Regions")
        self.cam2_canvas.double_clicked.connect(lambda: self.open_camera_fullscreen(2))
        r_lay.addWidget(self.cam2_canvas, 1)
        cams_row.addWidget(right_panel, 1)

        splitter.addWidget(cams_container)

        bottom_container = QWidget()
        bottom_row = QHBoxLayout(bottom_container)
        bottom_row.setContentsMargins(0, 0, 0, 0)
        bottom_row.setSpacing(10)

        # BOTTOM LEFT: UNIFIED LIVE ACTIVITY (Arrivals, Entries, Exits & Alerts stored cleanly in one place)
        activity_card = QFrame()
        activity_card.setObjectName("Card")
        act_lay = QVBoxLayout(activity_card)
        act_lay.setContentsMargins(12, 8, 12, 8)
        act_hdr = QHBoxLayout()
        act_title = QLabel("Live Activity — Entry / Exit Events, Snapshots & Alerts (Double-Click to View)")
        act_title.setStyleSheet("font-weight: 700; font-size: 13px;")
        self.activity_filter = QComboBox()
        self.activity_filter.addItem("All Live Activity", "ALL")
        self.activity_filter.addItem("Camera 1 — Outside Room", "CAM1")
        self.activity_filter.addItem("Camera 2 — Inside Vault", "CAM2")
        self.activity_filter.addItem("Entry / Exit & Arrivals Only", "EVENTS")
        self.activity_filter.addItem("System Alerts Only", "ALERTS")
        self.activity_filter.currentIndexChanged.connect(self._on_filter_changed)
        act_hdr.addWidget(act_title)
        act_hdr.addStretch()
        act_hdr.addWidget(self.activity_filter)
        act_lay.addLayout(act_hdr)

        self.activity_events_list = QListWidget()
        self.activity_events_list.setIconSize(QSize(72, 46))
        self.activity_events_list.itemDoubleClicked.connect(self._open_event_snapshot)
        act_lay.addWidget(self.activity_events_list, 1)

        # BOTTOM RIGHT: LIVE TRACKING STATES & ACTIVE VAULT STAYS
        tracking_card = QFrame()
        tracking_card.setObjectName("Card")
        trk_lay = QVBoxLayout(tracking_card)
        trk_lay.setContentsMargins(12, 8, 12, 8)
        trk_title = QLabel("Live Tracking States & Active Vault Stays")
        trk_title.setStyleSheet("font-weight: 700; font-size: 13px;")
        trk_lay.addWidget(trk_title)

        self.tracking_table = QTableWidget(0, 5)
        self.tracking_table.setHorizontalHeaderLabels(["Cam", "Track ID", "Movement State", "Entry Time", "Time Inside"])
        self.tracking_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tracking_table.setEditTriggers(QTableWidget.NoEditTriggers)
        trk_lay.addWidget(self.tracking_table, 1)

        bottom_row.addWidget(activity_card, 3)
        bottom_row.addWidget(tracking_card, 2)

        splitter.addWidget(bottom_container)
        splitter.setSizes([520, 210])
        root.addWidget(splitter, 1)

    def _on_filter_changed(self) -> None:
        self._last_activity_sig = None
        self.refresh_data()

    def _on_start_session(self) -> None:
        self.coordinator.start_monitoring_session()
        self._last_activity_sig = None
        self.refresh_data()
        self.refresh_fullscreen_data()

    def _on_stop_session(self) -> None:
        self.coordinator.stop_monitoring_session()
        self._last_activity_sig = None
        self.refresh_data()
        self.refresh_fullscreen_data()

    def _toggle_overlays(self, checked: bool) -> None:
        self.cam1_canvas.set_show_ai_overlays(checked)
        self.cam2_canvas.set_show_ai_overlays(checked)

    def open_camera_fullscreen(self, camera_id: int) -> CameraFullScreenDialog:
        if self._fullscreen_dialog is not None:
            try:
                self._fullscreen_dialog.close()
            except Exception:
                pass
            self._fullscreen_dialog = None
        dlg = CameraFullScreenDialog(
            camera_id=camera_id,
            coordinator=self.coordinator,
            show_overlays=True,
            parent=self,
        )
        dlg.finished.connect(self._on_fullscreen_closed)
        self._fullscreen_dialog = dlg
        dlg.showFullScreen()
        return dlg

    def _on_fullscreen_closed(self) -> None:
        self._fullscreen_dialog = None

    def close_fullscreen(self) -> None:
        if self._fullscreen_dialog is not None:
            try:
                self._fullscreen_dialog.close()
            except Exception:
                pass
            self._fullscreen_dialog = None

    def refresh_fullscreen_video(self) -> None:
        if self._fullscreen_dialog is not None and self._fullscreen_dialog.isVisible():
            self._fullscreen_dialog.refresh_video()

    def refresh_fullscreen_data(self) -> None:
        if self._fullscreen_dialog is not None and self._fullscreen_dialog.isVisible():
            self._fullscreen_dialog.refresh_data()

    def _open_event_snapshot(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.UserRole)
        if path and Path(path).is_file():
            SnapshotPreviewDialog(path, item.text(), self).exec()

    def _refresh_tracking_table(self, occ: dict) -> None:
        rows: list[tuple[str, str, str, str, str]] = []
        seen_cam2_tids: set[int] = set()
        for t in occ.get("live_tracks_details", []):
            cam_id = int(t.get("camera_id", 0))
            tid = int(t.get("track_id", 0))
            if cam_id == 2:
                seen_cam2_tids.add(tid)
            sec = int(t.get("inside_seconds") or 0)
            dur_str = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}" if t.get("session_id") or sec > 0 else "—"
            rows.append((
                f"Cam {cam_id}",
                f"ID {tid}",
                str(t.get("state", "—")),
                str(t.get("entry_time", "—")),
                dur_str,
            ))
        for sess in occ.get("active_sessions", []):
            if sess.track_id not in seen_cam2_tids:
                sec = int(sess.duration_seconds)
                dur_str = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
                rows.append((
                    "Cam 2",
                    f"ID {sess.track_id}",
                    "INSIDE (Occluded)" if sess.status == "INSIDE" else sess.status,
                    sess.entry_time.strftime("%H:%M:%S"),
                    dur_str,
                ))
        sig = tuple(rows)
        if sig == self._last_tracks_sig:
            return
        self._last_tracks_sig = sig
        self.tracking_table.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for c, val in enumerate(vals):
                self.tracking_table.setItem(r, c, QTableWidgetItem(val))

    def refresh_video_frames(self) -> None:
        cameras = {c.id: c for c in self.coordinator.camera_manager.get_all_camera_statuses()}

        # Camera 1 (Outside Room)
        cam1 = cameras.get(1)
        pkt1 = self.coordinator.camera_manager.get_latest_frame(1)
        view1 = self.coordinator.workers[1].get_latest_view()
        roi1 = self.coordinator.polygon_manager.get_polygon(1)
        lines1 = self.coordinator.polygon_manager.get_camera_lines(1)
        roi_cfg1 = self.coordinator.polygon_manager.get_roi_config(1)
        if cam1:
            self.cam1_status_lbl.setText(cam1.connection_status.value)
            self.cam1_status_lbl.setStyleSheet(status_pill_style(cam1.connection_status.value))
            self.cam1_fps_lbl.setText(f"{cam1.actual_fps:.1f} FPS | AI {view1.inference_ms:.0f} ms")
            banner1 = cam1.last_error if cam1.connection_status.value != "CONNECTED" else ""
        else:
            banner1 = "Unconfigured"
        self.cam1_canvas.set_frame(
            pkt1.frame if pkt1 else None,
            tracked=view1.tracked_persons,
            roi=roi1,
            lines_cfg=lines1,
            roi_cfg=roi_cfg1,
            status_banner=banner1,
            frame_seq=pkt1.sequence if pkt1 else -1,
            tracked_updated_at=view1.updated_at,
        )

        # Camera 2 (Inside Vault Room)
        cam2 = cameras.get(2)
        pkt2 = self.coordinator.camera_manager.get_latest_frame(2)
        view2 = self.coordinator.workers[2].get_latest_view()
        roi2 = self.coordinator.polygon_manager.get_polygon(2)
        lines2 = self.coordinator.polygon_manager.get_camera_lines(2)
        roi_cfg2 = self.coordinator.polygon_manager.get_roi_config(2)
        if cam2:
            self.cam2_status_lbl.setText(cam2.connection_status.value)
            self.cam2_status_lbl.setStyleSheet(status_pill_style(cam2.connection_status.value))
            self.cam2_fps_lbl.setText(f"{cam2.actual_fps:.1f} FPS | AI {view2.inference_ms:.0f} ms")
            banner2 = cam2.last_error if cam2.connection_status.value != "CONNECTED" else ""
        else:
            banner2 = "Unconfigured"
        self.cam2_canvas.set_frame(
            pkt2.frame if pkt2 else None,
            tracked=view2.tracked_persons,
            roi=roi2,
            lines_cfg=lines2,
            roi_cfg=roi_cfg2,
            status_banner=banner2,
            frame_seq=pkt2.sequence if pkt2 else -1,
            tracked_updated_at=view2.updated_at,
        )

    def refresh_data(self) -> None:
        occ = self.coordinator.occupancy_engine.get_summary()
        running = bool(occ.get("session_running"))
        disp_run = occ.get("display_run")
        disp_run_id = occ.get("display_run_id")
        require_manual = self.coordinator.config.require_manual_session

        self.btn_start_session.setEnabled(not running)
        self.btn_stop_session.setEnabled(running)
        if running and disp_run is not None:
            dur = int(disp_run.duration_seconds)
            hh, rem = divmod(dur, 3600)
            mm, ss = divmod(rem, 60)
            self.session_status_lbl.setText(f"RUNNING: {disp_run.name}")
            self.session_status_lbl.setStyleSheet(status_pill_style("CONNECTED"))
            self.session_duration_lbl.setText(f"Duration: {hh:02d}:{mm:02d}:{ss:02d}")
        elif disp_run is not None:
            dur = int(disp_run.duration_seconds)
            hh, rem = divmod(dur, 3600)
            mm, ss = divmod(rem, 60)
            self.session_status_lbl.setText(f"STOPPED: {disp_run.name} (Saved — Next Start creates new session)")
            self.session_status_lbl.setStyleSheet(status_pill_style("RECONNECTING"))
            self.session_duration_lbl.setText(f"Final Duration: {hh:02d}:{mm:02d}:{ss:02d}")
        elif require_manual:
            self.session_status_lbl.setText("SESSION STOPPED — Click Start Session to record")
            self.session_status_lbl.setStyleSheet(status_pill_style("DISCONNECTED"))
            self.session_duration_lbl.setText("Duration: 00:00:00")
        else:
            self.session_status_lbl.setText("ACTIVE (Continuous Monitoring)")
            self.session_status_lbl.setStyleSheet(status_pill_style("CONNECTED"))
            self.session_duration_lbl.setText("")

        inside = occ["people_currently_inside"]
        cards_data: list[tuple[int, str, str | None]] = []
        for s in occ["active_sessions"]:
            card_txt = (s.notes or f"Track {s.track_id}").replace(" | ", "\n", 1) + " | " + s.status
            ref_path = (
                self.coordinator.event_manager.get_person_reference_path(s.id)
                or s.entry_snapshot_path
                or s.outside_snapshot_path
            )
            cards_data.append((s.id, card_txt, ref_path))
        cards_sig = tuple(cards_data)
        if cards_sig != getattr(self, "_cards", None):
            self._cards = cards_sig
            self.person_cards.clear()
            for _sid, txt, ref_path in cards_data:
                item = QListWidgetItem(txt)
                icon = _get_cached_icon(self._icon_cache, ref_path, size=(56, 76))
                if icon is not None:
                    item.setIcon(icon)
                if ref_path:
                    item.setData(Qt.UserRole, ref_path)
                    item.setToolTip("Double-click to enlarge reference photo")
                self.person_cards.addItem(item)
            self.person_cards.setVisible(bool(cards_data))
        last_en = occ.get("last_entry_timestamp")
        last_ex = occ.get("last_exit_timestamp")
        en_sub = f"Last: {last_en.strftime('%H:%M:%S') if hasattr(last_en, 'strftime') else last_en}" if last_en else "Complete doorway entries"
        ex_sub = f"Last: {last_ex.strftime('%H:%M:%S') if hasattr(last_ex, 'strftime') else last_ex}" if last_ex else "Complete doorway exits"
        pend_in = occ.get("pending_entries_count", 0)
        pend_out = occ.get("pending_exits_count", 0)
        pend_total = occ.get("pending_events_count", pend_in + pend_out)

        self.card_inside.set_data(str(occ["vault_visual_count"]), f"Open visits: {inside} | Unresolved: {occ['unresolved_visits']}")
        self.card_arrivals.set_data(
            str(occ["outside_room_occupancy"]),
            f"Entries/Exits: {occ['outside_entries_today']}/{occ['outside_exits_today']} | Arrivals: {occ['outside_arrivals_today']}",
        )
        self.card_entries.set_data(str(occ["vault_entries_today"]), en_sub)
        self.card_exits.set_data(str(occ["vault_exits_today"]), ex_sub)
        self.card_pending.set_data(str(pend_total), f"In doorway: {pend_in} in / {pend_out} out")
        self.cam1_count_lbl.setText(f"Live Outside Count: {occ['outside_room_occupancy']}")
        self.cam2_count_lbl.setText(f"Live Inside Count: {occ['vault_visual_count']}")

        self._refresh_tracking_table(occ)

        filt = str(self.activity_filter.currentData() or "ALL")
        if require_manual and disp_run_id is None:
            events = []
            alerts = []
        else:
            events = self.coordinator.db.list_events(run_id=disp_run_id, limit=30) if filt != "ALERTS" else []
            alerts = self.coordinator.alert_manager.list_alerts(run_id=disp_run_id, limit=20) if filt != "EVENTS" else []

        sig = (
            filt,
            disp_run_id,
            tuple((ev.id, ev.snapshot_path, ev.validation_notes) for ev in events),
            tuple((a.id, a.severity.value) for a in alerts),
        )
        if sig == self._last_activity_sig:
            return
        self._last_activity_sig = sig

        if require_manual and disp_run_id is None:
            self.activity_events_list.clear()
            placeholder = QListWidgetItem("No active session — click 'Start Session' above to begin recording entries, exits & snapshots.")
            placeholder.setForeground(Qt.gray)
            self.activity_events_list.addItem(placeholder)
            return

        label_map = {
            "OUTSIDE ARRIVAL": "Person Arrived (Outside Polygon)",
            "ENTRY_ATTEMPT": "Person Arrived (Outside Polygon)",
            "OUTSIDE ENTRY": "Outside Line Entry (Cam 1)",
            "OUTSIDE_EXIT": "Outside Line Exit (Cam 1)",
            "VAULT ENTRY": "Person Entered Vault (Cam 2)",
            "VAULT_ENTRY": "Person Entered Vault (Cam 2)",
            "VAULT EXIT": "Person Exited Vault (Cam 2)",
            "VAULT_EXIT": "Person Exited Vault (Cam 2)",
        }

        merged: list[tuple[object, str, object]] = []
        for ev in events:
            if filt == "CAM1" and ev.camera_id != 1:
                continue
            if filt == "CAM2" and ev.camera_id != 2:
                continue
            merged.append((ev.timestamp, "event", ev))
        for al in alerts:
            if filt == "CAM1" and al.camera_id != 1:
                continue
            if filt == "CAM2" and al.camera_id != 2:
                continue
            merged.append((al.timestamp, "alert", al))

        merged.sort(key=lambda x: x[0], reverse=True)

        self.activity_events_list.clear()
        for _ts, kind, obj in merged[:40]:
            if kind == "event":
                ev = obj
                nice = label_map.get(ev.event_type.value, ev.event_type.value)
                sess_txt = f" | Session #{ev.session_id}" if ev.session_id else ""
                txt = (
                    f"{ev.timestamp.strftime('%H:%M:%S')} — {nice} | {ev.camera_name} "
                    f"(Track {ev.track_id}{sess_txt})"
                )
                if " | " in ev.validation_notes:
                    txt += "\n" + ev.validation_notes.split(" | ", 1)[1]
                item = QListWidgetItem(txt)
                icon = _get_cached_icon(self._icon_cache, ev.snapshot_path)
                if icon is not None:
                    item.setIcon(icon)
                if ev.snapshot_path:
                    item.setData(Qt.UserRole, ev.snapshot_path)
                if "EXIT" in ev.event_type.value:
                    item.setForeground(Qt.cyan)
                else:
                    item.setForeground(Qt.green)
                self.activity_events_list.addItem(item)
            else:
                al = obj
                txt = f"{al.timestamp.strftime('%H:%M:%S')} — [{al.severity.value}] {al.title}: {al.message}"
                item = QListWidgetItem(txt)
                if al.severity.value == "CRITICAL":
                    item.setForeground(Qt.red)
                elif al.severity.value == "WARNING":
                    item.setForeground(Qt.yellow)
                self.activity_events_list.addItem(item)
