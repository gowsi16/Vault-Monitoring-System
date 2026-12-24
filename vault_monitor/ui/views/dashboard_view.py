"""Live Monitoring Page — dynamic 1–5 camera previews with inline tampering status, KPI cards, and Person Monitoring Table."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QKeyEvent, QPixmap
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
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.models.schemas import (
    ConnectionStatus,
    EventOut,
    EventStatus,
    EventType,
    SessionOut,
    TamperingStatus,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import APP_NAME, get_vaultguard_icon
from vault_monitor.ui.theme import APP_QSS
from vault_monitor.ui.widgets.person_monitoring_table import PersonMonitoringTableWidget
from vault_monitor.ui.widgets.stat_card import StatCard, status_pill_style
from vault_monitor.ui.widgets.video_canvas import VideoCanvas


class SnapshotPreviewDialog(QDialog):
    """Modal viewer displaying a full snapshot image alongside event metadata."""

    def __init__(
        self,
        image_path: str,
        metadata_text: str,
        parent: QWidget | None = None,
        pixmap: QPixmap | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Snapshot & Identity Preview")
        self.setWindowIcon(get_vaultguard_icon())
        self.resize(860, 620)
        self.setStyleSheet(APP_QSS)
        layout = QVBoxLayout(self)
        img_label = QLabel()
        img_label.setAlignment(Qt.AlignCenter)
        pix = QPixmap(image_path) if image_path else QPixmap()
        if pix.isNull() and pixmap is not None and not pixmap.isNull():
            pix = pixmap
        if not pix.isNull():
            img_label.setPixmap(pix.scaled(820, 500, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            img_label.setText(f"Unable to load snapshot: {image_path}")
        footer_text = f"{metadata_text}\n{image_path}".strip() if image_path else metadata_text
        meta_lbl = QLabel(footer_text)
        meta_lbl.setTextFormat(Qt.PlainText)
        meta_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        meta_lbl.setWordWrap(True)
        meta_lbl.setStyleSheet(
            "color: #CBD5E1; padding: 8px; background: #111C2E; border: 1px solid #2A3F5F; border-radius: 6px;"
        )
        layout.addWidget(img_label, 1)
        layout.addWidget(meta_lbl)


def reports_for_events(coordinator: VaultSystemCoordinator, event_ids: Iterable[int | None]) -> dict[int, dict]:
    """Fetch only crossing reports so unrelated detections cannot displace a saved identity."""
    ids = sorted({eid for eid in event_ids if eid})
    if not ids or not hasattr(coordinator, "person_db"):
        return {}
    reports = {}
    for report in coordinator.person_db.list_identity_reports(event_ids=ids, limit=len(ids)):
        if report.get("run_id") and report.get("permanent_person_id"):
            report["person_label"] = coordinator.session_labels.label(
                report["run_id"], report["permanent_person_id"], report["person_label"])
        reports.setdefault(report["event_id"], report)
    return reports


def event_person(report: dict | None, session: SessionOut | None = None) -> str:
    if report is None:
        return session.person_label if session and session.person_label else "Unknown"
    if not report.get("permanent_person_id"):
        return "Unknown"
    return report["person_label"]


def _visit_lookup(coordinator: VaultSystemCoordinator, events: list[EventOut], run_id: int | None) -> dict[int, SessionOut]:
    if not any(ev.session_id for ev in events):
        return {}
    return {s.id: s for s in coordinator.db.list_sessions(run_id=run_id, limit=100)}


def _vault_movement(event: EventOut, person: str) -> str:
    action = "entered" if event.event_type == EventType.VAULT_ENTRY else "exited"
    return f"{person} {action} the vault"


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
    """Full-screen live camera window displaying HD video + per-camera specs, tampering status & entry/exit counts."""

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
        role = coordinator.workers[camera_id].camera_role.value.replace("_", " ")
        role_title = f"CAMERA {camera_id:02d} | {role}"
        self.setWindowTitle(f"{APP_NAME} — {role_title} (Full Screen)")
        self.setWindowIcon(get_vaultguard_icon())
        self.setStyleSheet(APP_QSS)
        self._build_ui(role_title, show_overlays)
        self.refresh_video()
        self.refresh_data()

    def _build_ui(self, role_title: str, show_overlays: bool) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)

        hdr_card = QFrame()
        hdr_card.setObjectName("Card")
        hdr = QHBoxLayout(hdr_card)
        hdr.setContentsMargins(14, 8, 14, 8)
        hdr.setSpacing(10)

        self.title_lbl = QLabel(role_title)
        title_color = "#60A5FA" if self.camera_id != 2 else "#4ADE80"
        self.title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {title_color};")
        self.status_lbl = QLabel("UNCONFIGURED")
        self.status_lbl.setStyleSheet(status_pill_style("UNCONFIGURED"))
        self.tamper_lbl = QLabel("Camera Disconnected")
        self.tamper_lbl.setStyleSheet(status_pill_style("Camera Disconnected"))
        self.quick_spec_lbl = QLabel("0.0 FPS | AI 0 ms")
        self.quick_spec_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")

        self.overlay_chk = QCheckBox("AI Overlays && Zones")
        self.overlay_chk.setChecked(show_overlays)
        self.overlay_chk.toggled.connect(self._toggle_overlays)

        btn_exit = QPushButton("Exit Full Screen (Esc)")
        btn_exit.setObjectName("PrimaryButton")
        btn_exit.clicked.connect(self.close)

        hdr.addWidget(self.title_lbl)
        hdr.addWidget(self.status_lbl)
        hdr.addWidget(self.tamper_lbl)
        hdr.addWidget(self.quick_spec_lbl)
        hdr.addStretch()
        hdr.addWidget(self.overlay_chk)
        hdr.addWidget(btn_exit)
        root.addWidget(hdr_card)

        body = QHBoxLayout()
        body.setSpacing(12)

        self.canvas = VideoCanvas("Connecting camera stream... (Double-click or press Esc to exit)", interactive=False)
        self.canvas.max_display_width = 1920
        self.canvas.set_show_ai_overlays(show_overlays)
        self.canvas.double_clicked.connect(self.close)
        body.addWidget(self.canvas, 4)

        side = QFrame()
        side.setObjectName("Card")
        side.setFixedWidth(360)
        s_lay = QVBoxLayout(side)
        s_lay.setContentsMargins(12, 12, 12, 12)
        s_lay.setSpacing(10)

        grid = QGridLayout()
        grid.setSpacing(8)
        if self.camera_id in self.coordinator.outside_ids:
            self.card_count = StatCard("Live Outside Count", "0", "Outside Room live", "#3B82F6")
            self.card_extra = StatCard("Polygon Arrivals", "0", "Outside zone arrivals", "#F59E0B")
            self.card_entry = StatCard("Confirmed Entries", "0", "Doorway entries", "#22C55E")
            self.card_exit = StatCard("Confirmed Exits", "0", "Doorway exits", "#FB923C")
        elif self.camera_id in self.coordinator.vault_ids:
            self.card_count = StatCard("Live Inside Count", "0", "Visible inside Vault", "#22C55E")
            self.card_extra = StatCard("Open Vault Visits", "0", "Active vault sessions", "#3B82F6")
            self.card_entry = StatCard("Confirmed Entries", "0", "Complete doorway entries", "#22C55E")
            self.card_exit = StatCard("Confirmed Exits", "0", "Complete doorway exits", "#FB923C")
        else:
            self.card_count = StatCard("Tracked Subjects", "0", "Live feed count", "#3B82F6")
            self.card_extra = StatCard("Camera Status", "Standby", "Stream state", "#94A3B8")
            self.card_entry = StatCard("Detection", "--", "Model", "#22C55E")
            self.card_exit = StatCard("Rules", "Off", "General monitoring", "#FB923C")
        grid.addWidget(self.card_count, 0, 0)
        grid.addWidget(self.card_extra, 0, 1)
        grid.addWidget(self.card_entry, 1, 0)
        grid.addWidget(self.card_exit, 1, 1)
        s_lay.addLayout(grid)

        spec_box = QFrame()
        spec_box.setStyleSheet("background: #111C2E; border: 1px solid #2A3F5F; border-radius: 6px; padding: 6px;")
        sp_lay = QVBoxLayout(spec_box)
        sp_title = QLabel("Camera Specifications & Features")
        sp_title.setStyleSheet("font-weight: 700; color: #F8FAFC; font-size: 13px; border: none;")
        self.spec_lbl = QLabel("Loading specs...")
        self.spec_lbl.setWordWrap(True)
        self.spec_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px; line-height: 1.4; border: none;")
        sp_lay.addWidget(sp_title)
        sp_lay.addWidget(self.spec_lbl)
        s_lay.addWidget(spec_box)

        ev_hdr = QLabel("Camera Recent Entry / Exit Activity")
        ev_hdr.setStyleSheet("font-weight: 700; font-size: 13px; color: #F8FAFC;")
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

    def _tamper_label_for_cam(self, view, cam) -> str:
        ctrl = getattr(self.coordinator, "pipeline_controller", None)
        if ctrl is not None and not ctrl.is_enabled("camera_tampering"):
            return "Disabled"
        if hasattr(self.coordinator, "tamper_detector"):
            st = self.coordinator.tamper_detector.get_state(self.camera_id).status.value
            return st
        if view is not None and getattr(view, "tamper_status", ""):
            return view.tamper_status
        return TamperingStatus.NORMAL.value if (cam and cam.connection_status == ConnectionStatus.CONNECTED) else TamperingStatus.DISCONNECTED.value

    def refresh_video(self) -> None:
        cam = self.coordinator.camera_manager.get_camera_status(self.camera_id)
        pkt = self.coordinator.camera_manager.get_latest_frame(self.camera_id)
        worker = self.coordinator.workers.get(self.camera_id)
        view = worker.get_latest_view() if worker else None
        roi = self.coordinator.polygon_manager.get_polygon(self.camera_id)
        lines = self.coordinator.polygon_manager.get_camera_lines(self.camera_id)
        roi_cfg = self.coordinator.polygon_manager.get_roi_config(self.camera_id)
        tamper_txt = self._tamper_label_for_cam(view, cam)
        self.tamper_lbl.setText(f"Tamper: {tamper_txt}")
        self.tamper_lbl.setStyleSheet(status_pill_style(tamper_txt))

        if cam:
            self.status_lbl.setText(cam.connection_status.value)
            self.status_lbl.setStyleSheet(status_pill_style(cam.connection_status.value))
            res_txt = f"{cam.frame_width or cam.resolution_width}x{cam.frame_height or cam.resolution_height}"
            inf_ms = view.inference_ms if view else 0.0
            self.quick_spec_lbl.setText(f"{res_txt}  |  {cam.actual_fps:.1f} FPS  |  AI {inf_ms:.0f} ms")
            banner = cam.last_error if cam.connection_status.value != "CONNECTED" else ""
        else:
            banner = "Unconfigured"
        self.canvas.set_frame(
            pkt.frame if pkt else None,
            tracked=view.tracked_persons if view else [],
            roi=roi,
            lines_cfg=lines,
            roi_cfg=roi_cfg,
            status_banner=banner,
            frame_seq=pkt.sequence if pkt else -1,
            tracked_updated_at=view.updated_at if view else None,
        )

    def refresh_data(self) -> None:
        occ = self.coordinator.occupancy_engine.get_summary()
        cam = self.coordinator.camera_manager.get_camera_status(self.camera_id)
        worker = self.coordinator.workers.get(self.camera_id)
        view = worker.get_latest_view() if worker else None
        lines = self.coordinator.polygon_manager.get_camera_lines(self.camera_id)
        roi_cfg = self.coordinator.polygon_manager.get_roi_config(self.camera_id)
        s = self.coordinator.get_settings_dict(include_db_stats=False)
        disp_run_id = occ.get("display_run_id")
        require_manual = self.coordinator.config.require_manual_session

        if self.camera_id in self.coordinator.outside_ids:
            tids = occ["outside_track_ids"]
            self.card_count.set_data(str(occ["camera_counts"].get(self.camera_id, 0)), f"Track IDs: {tids or 'None'}")
            self.card_extra.set_data(str(occ["outside_arrivals_today"]), "Doorway arrivals")
            self.card_entry.set_data(str(occ["outside_entries_today"]), "Doorway entry traversals")
            self.card_exit.set_data(str(occ["outside_exits_today"]), "Doorway exit traversals")
        elif self.camera_id in self.coordinator.vault_ids:
            tids = occ["vault_track_ids"]
            self.card_count.set_data(str(occ["camera_counts"].get(self.camera_id, 0)), f"Track IDs: {tids or 'None'}")
            self.card_extra.set_data(str(occ["people_currently_inside"]), f"Unresolved: {occ['unresolved_visits']}")
            self.card_entry.set_data(str(occ["vault_entries_today"]), "Confirmed doorway entries")
            self.card_exit.set_data(str(occ["vault_exits_today"]), "Confirmed doorway exits")
        else:
            cnt_live = len(view.tracked_persons) if view else 0
            self.card_count.set_data(str(cnt_live), "Active tracks")
            self.card_extra.set_data(cam.connection_status.value if cam else "Standby", f"Cam {self.camera_id:02d}")
            self.card_entry.set_data(worker.detection_status, worker.assignment)
            self.card_exit.set_data("Off", "General monitoring")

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
        inf_ms = view.inference_ms if view else 0.0
        self.spec_lbl.setText(
            f"Stream Name: {cam.name if cam else f'Camera {self.camera_id:02d}'}  |  Run: {sess_txt}\n"
            f"Resolution: {res_txt}  |  Actual FPS: {cam.actual_fps if cam else 0.0:.1f} (Cfg {cam.fps if cam else 15})\n"
            f"AI Engine: {s['active_model']} ({s['active_device']}) | Tracker: {s['ai']['tracker_type']}\n"
            f"AI Latency: {inf_ms:.1f} ms\n"
            f"Zones: Doorway [{dw_txt}] | Inside [{in_reg_txt}] | Outside [{out_reg_txt}] | Outer [{out_txt}] | Inner [{in_txt}]\n"
            f"Live States: {live_states}"
        )

        if require_manual and disp_run_id is None:
            events = []
        else:
            events = self.coordinator.db.list_events(camera_id=self.camera_id, run_id=disp_run_id, limit=25)
        reports = reports_for_events(self.coordinator, (ev.id for ev in events))
        visits = _visit_lookup(self.coordinator, events, disp_run_id)
        names = {ev.id: event_person(reports.get(ev.id), visits.get(ev.session_id)) for ev in events}
        sig = tuple((ev.id, ev.snapshot_path, ev.validation_notes, names[ev.id]) for ev in events)
        if sig != self._last_events_sig:
            self._last_events_sig = sig
            self.events_list.clear()
            for ev in events:
                sess_txt = f" | Session #{ev.session_id}" if ev.session_id else ""
                name = names[ev.id]
                if ev.event_status == EventStatus.CONFIRMED and ev.event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT):
                    movement = _vault_movement(ev, name)
                else:
                    movement = f"{name} | {ev.event_type.value}"
                txt = f"{ev.timestamp.strftime('%H:%M:%S')} — {movement}\nTrack {ev.track_id}{sess_txt}"
                if " | " in ev.validation_notes:
                    txt += "\n" + ev.validation_notes.split(" | ", 1)[1]
                item = QListWidgetItem(txt)
                icon = _get_cached_icon(self._icon_cache, ev.snapshot_path)
                if icon is not None:
                    item.setIcon(icon)
                if ev.snapshot_path:
                    item.setData(Qt.UserRole, ev.snapshot_path)
                self.events_list.addItem(item)


class EndSessionConfirmDialog(QDialog):
    """Explicit confirmation dialog for ending a monitoring session cleanly without fabricating exits."""

    def __init__(self, run, remaining_inside: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Confirm End Session")
        self.setWindowIcon(get_vaultguard_icon())
        self.setMinimumWidth(460)
        self.setStyleSheet(APP_QSS)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        code = getattr(run, "session_code", "") or f"SESS-{run.id:04d}"
        hdr = QLabel(f"End Monitoring Session: {code} ({run.name})?")
        hdr.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC;")
        lay.addWidget(hdr)

        stats = QLabel(
            f"Entries: {run.vault_entries_count}  |  Exits: {run.vault_exits_count}  |  Remaining Inside: {remaining_inside}"
        )
        stats.setStyleSheet("color: #CBD5E1; background: #111C2E; padding: 8px; border: 1px solid #2A3F5F; border-radius: 6px;")
        lay.addWidget(stats)

        if remaining_inside > 0:
            warn = QLabel(
                f"Notice: {remaining_inside} person(s) remain inside the vault. "
                "Ending the session will preserve their unfinished visits without fabricating exit events, "
                "and require occupancy verification when the next session starts."
            )
            warn.setWordWrap(True)
            warn.setStyleSheet("color: #FBBF24; font-size: 12px;")
            lay.addWidget(warn)

        btns = QHBoxLayout()
        btns.addStretch()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.confirm_btn = QPushButton("Confirm End Session")
        self.confirm_btn.setObjectName("DangerButton")
        self.confirm_btn.clicked.connect(self.accept)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.confirm_btn)
        lay.addLayout(btns)


class OccupancyVerificationDialog(QDialog):
    """Operator verification modal to carry forward unfinished occupants (or mark reconciled) without false entry events."""

    def __init__(self, coordinator: VaultSystemCoordinator, run_id: int, unresolved: list, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.coordinator = coordinator
        self.run_id = run_id
        self.unresolved = unresolved
        self.checkboxes: dict[int, QCheckBox] = {}
        self.setWindowTitle(f"{APP_NAME} — Initial Occupancy Verification (SESS-{run_id:04d})")
        self.setWindowIcon(get_vaultguard_icon())
        self.setMinimumSize(680, 380)
        self.setStyleSheet(APP_QSS)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        info = QLabel(
            "Unfinished inside visit(s) from prior monitoring sessions require verification. "
            "Check each person still inside the vault to carry forward their permanent Person ID and original entry time "
            "(without generating a duplicate entry event). Unchecked visits will be marked Reconciled."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #FBBF24;")
        lay.addWidget(info)

        self.tbl = QTableWidget(len(unresolved), 5)
        self.tbl.setHorizontalHeaderLabels(["Still Inside?", "Prior Session", "Person ID", "Original Entry Time", "Camera / Status"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        for r, v in enumerate(unresolved):
            chk = QCheckBox("Still Inside")
            chk.setChecked(True)
            self.checkboxes[v.id] = chk
            self.tbl.setCellWidget(r, 0, chk)
            self.tbl.setItem(r, 1, QTableWidgetItem(f"SESS-{v.run_id:04d}" if v.run_id else "--"))
            self.tbl.setItem(r, 2, QTableWidgetItem(v.person_label or f"Track {v.track_id}"))
            orig = getattr(v, "original_entry_time", None) or v.entry_time
            self.tbl.setItem(r, 3, QTableWidgetItem(orig.strftime("%Y-%m-%d %H:%M:%S")))
            self.tbl.setItem(r, 4, QTableWidgetItem(f"Cam {v.camera_id:02d} ({v.status})"))
        lay.addWidget(self.tbl, 1)

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        apply_btn = QPushButton("Apply Occupancy Verification")
        apply_btn.setObjectName("PrimaryButton")
        apply_btn.clicked.connect(self._apply)
        btns.addWidget(cancel_btn)
        btns.addWidget(apply_btn)
        lay.addLayout(btns)

    def _apply(self) -> None:
        carry = [vid for vid, chk in self.checkboxes.items() if chk.isChecked()]
        close = [vid for vid, chk in self.checkboxes.items() if not chk.isChecked()]
        self.coordinator.verify_occupancy_operator(self.run_id, carry, close)
        self.accept()


class _CameraPreviewCard(QFrame):
    """Single camera card rendered in Live Monitoring grid with inline tampering badge."""

    def __init__(self, camera_id: int, cam_name: str, on_double_click) -> None:
        super().__init__()
        self.camera_id = camera_id
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        if camera_id == 2:
            title_txt = "Camera 1 – Outside Preview"
            t_col = "#F8FAFC"
        elif camera_id == 1:
            title_txt = "Camera 2 – Inside Preview"
            t_col = "#4ADE80"
        else:
            title_txt = f"Camera {camera_id:02d} – {cam_name}"
            t_col = "#60A5FA"
        self.title_lbl = QLabel(title_txt)
        self.title_lbl.setStyleSheet(f"font-weight: 700; font-size: 13px; color: {t_col};")

        self.count_lbl = QLabel(
            "Outside Count: 0" if camera_id == 2 else ("Inside Count: 0" if camera_id == 1 else "Live Count: 0")
        )
        self.count_lbl.setStyleSheet("font-weight: 600; font-size: 12px; color: #F8FAFC;")
        self.fps_lbl = QLabel("0.0 FPS")
        self.fps_lbl.setStyleSheet("color: #94A3B8; font-size: 11px;")
        self.tamper_lbl = QLabel("Tamper: Camera Disconnected")
        self.tamper_lbl.setStyleSheet(status_pill_style("Camera Disconnected"))
        self.status_lbl = QLabel("UNCONFIGURED")
        self.status_lbl.setStyleSheet(status_pill_style("UNCONFIGURED"))

        self.title_lbl.setWordWrap(True)
        hdr.addWidget(self.title_lbl, 1)
        hdr.addWidget(self.count_lbl)
        hdr.addWidget(self.status_lbl)
        lay.addLayout(hdr)
        details = QHBoxLayout()
        self.fps_lbl.setWordWrap(True)
        details.addWidget(self.fps_lbl, 1)
        details.addWidget(self.tamper_lbl)
        lay.addLayout(details)

        placeholder = (
            f"Configure Camera {camera_id:02d} in Camera Configuration (Double-click for Full Screen)"
        )
        self.canvas = VideoCanvas(placeholder, interactive=False)
        self.canvas.set_detailed_overlay(False)
        self.canvas.setToolTip(f"Double-click to open Camera {camera_id:02d} Full Screen view")
        self.canvas.double_clicked.connect(lambda cid=camera_id: on_double_click(cid))
        lay.addWidget(self.canvas, 1)


class DashboardView(QWidget):
    """Primary Live Monitoring page with dynamic camera cards, tampering status, KPIs & Person Monitoring Table."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._icon_cache: dict[str, QIcon] = {}
        self._last_activity_sig: tuple | None = None
        self._last_ee_sig: tuple | None = None
        self._last_tracks_sig: tuple | None = None
        self._fullscreen_dialog: CameraFullScreenDialog | None = None
        self.camera_cards: dict[int, _CameraPreviewCard] = {}
        self._build_ui()
        self.rebuild_camera_cards()
        self.person_monitoring_table.refresh()

    def minimumSizeHint(self):
        # The dashboard is intentionally fluid. Wide tables and camera cards
        # may scroll inside their own views instead of forcing the main window
        # wider than the display.
        return QSize(0, 0)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(6)

        # Live Monitoring Header (single brand logo and app title stay in the sidebar)
        welcome_card = QFrame()
        welcome_card.setObjectName("BrandBanner")
        w_row = QHBoxLayout(welcome_card)
        w_row.setContentsMargins(14, 8, 14, 8)
        w_row.setSpacing(10)

        w_txt = QVBoxLayout()
        w_txt.setContentsMargins(0, 0, 0, 0)
        w_txt.setSpacing(1)
        self.welcome_title_lbl = QLabel("Live Monitoring")
        self.welcome_title_lbl.setStyleSheet("font-size: 15px; font-weight: 800; color: #F8FAFC;")
        self.welcome_sub_lbl = QLabel("Intelligent Vault Security Monitoring")
        self.welcome_sub_lbl.setStyleSheet("font-size: 11px; color: #60A5FA; font-weight: 500;")
        w_txt.addWidget(self.welcome_title_lbl)
        w_txt.addWidget(self.welcome_sub_lbl)
        w_row.addLayout(w_txt)
        self.camera_totals = QLabel()
        self.camera_totals.setWordWrap(True)
        w_row.addWidget(self.camera_totals, 1)
        gallery = QPushButton("Snapshot Gallery")
        gallery.clicked.connect(self.open_gallery)
        w_row.addWidget(gallery)
        root.addWidget(welcome_card)

        # Session Information & Lifecycle Control Bar
        sess_card = QFrame()
        sess_card.setObjectName("Card")
        session_layout = QVBoxLayout(sess_card)
        session_layout.setContentsMargins(10, 5, 10, 5)
        session_layout.setSpacing(3)
        s_row = QHBoxLayout()
        session_layout.addLayout(s_row)
        s_row.setSpacing(8)

        self.session_id_lbl = QLabel("Session: --")
        self.session_id_lbl.setStyleSheet("color: #F8FAFC; font-weight: 700; font-size: 12px;")
        self.session_start_lbl = QLabel("Start: --")
        self.session_start_lbl.setStyleSheet("color: #CBD5E1; font-size: 11px;")
        self.session_duration_lbl = QLabel("Duration: 00:00:00")
        self.session_duration_lbl.setStyleSheet("color: #94A3B8; font-weight: 600; font-size: 12px;")
        self.session_status_lbl = QLabel("Not Started")
        self.session_status_lbl.setStyleSheet(status_pill_style("NOT STARTED"))
        self.session_occ_ver_lbl = QLabel("Occupancy: Verified")
        self.session_occ_ver_lbl.setStyleSheet(status_pill_style("VERIFIED"))
        self.session_occ_ver_lbl.hide()
        self.session_observed_lbl = QLabel("Observed: 0")
        self.session_observed_lbl.setStyleSheet("color: #93C5FD; font-size: 11px; font-weight: 600;")

        self.btn_verify_occupancy = QPushButton("Verify Occupancy")
        self.btn_verify_occupancy.setObjectName("PrimaryButton")
        self.btn_verify_occupancy.clicked.connect(self._on_verify_occupancy)
        self.btn_verify_occupancy.hide()

        self.overlay_chk = QCheckBox("Person IDs and boxes")
        self.overlay_chk.setToolTip("Double-click any camera preview for detailed view.")
        self.overlay_chk.setChecked(self.coordinator.config.preferences.show_ai_overlays_default)
        self.overlay_chk.toggled.connect(self._toggle_overlays)

        self.btn_start_session = QPushButton("Start New Session")
        self.btn_start_session.setObjectName("SuccessButton")
        self.btn_start_session.clicked.connect(self._on_start_session)

        self.btn_stop_session = QPushButton("End Session")
        self.btn_stop_session.setObjectName("DangerButton")
        self.btn_stop_session.setEnabled(False)
        self.btn_stop_session.clicked.connect(self._on_stop_session)

        s_row.addWidget(self.session_id_lbl)
        s_row.addWidget(self.session_start_lbl)
        s_row.addWidget(self.session_duration_lbl)
        s_row.addWidget(self.session_status_lbl)
        s_row.addWidget(self.session_observed_lbl)
        s_row.addStretch()
        s_row = QHBoxLayout()
        session_layout.addLayout(s_row)
        s_row.addWidget(self.overlay_chk)
        s_row.addStretch()
        s_row.addWidget(self.session_occ_ver_lbl)
        s_row.addWidget(self.btn_verify_occupancy)
        s_row.addWidget(self.btn_start_session)
        s_row.addWidget(self.btn_stop_session)
        root.addWidget(sess_card)

        # Compact 5 Summary KPI Cards
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self.card_inside = StatCard("Live Inside", "0", "Open visits: 0 | Unresolved: 0", "#22C55E", compact=True)
        self.card_arrivals = StatCard("Live Outside", "0", "Outside Room live", "#3B82F6", compact=True)
        self.card_entries = StatCard("Confirmed Entries", "0", "Doorway entries", "#22C55E", compact=True)
        self.card_exits = StatCard("Confirmed Exits", "0", "Doorway exits", "#FB923C", compact=True)
        for c in (self.card_inside, self.card_arrivals, self.card_entries, self.card_exits):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        self.person_cards = QListWidget(self)
        self.person_cards.setFlow(QListWidget.Flow.LeftToRight)
        self.person_cards.setIconSize(QSize(56, 76))
        self.person_cards.setSpacing(6)
        self.person_cards.setFixedHeight(92)
        self.person_cards.itemDoubleClicked.connect(self._open_event_snapshot)
        self.person_cards.hide()

        splitter = QSplitter(Qt.Vertical)

        self.cams_container = QWidget()
        self.cams_grid = QGridLayout(self.cams_container)
        self.cams_grid.setContentsMargins(0, 0, 0, 0)
        self.cams_grid.setSpacing(8)
        self.camera_scroll = QScrollArea()
        self.camera_scroll.setFrameShape(QFrame.NoFrame)
        self.camera_scroll.setWidgetResizable(True)
        self.camera_scroll.setWidget(self.cams_container)
        self.camera_scroll.setMinimumHeight(215)
        splitter.addWidget(self.camera_scroll)

        bottom_container = QWidget()
        bottom_row = QHBoxLayout(bottom_container)
        bottom_row.setContentsMargins(0, 0, 0, 0)
        bottom_row.setSpacing(8)

        entry_exit_card = QFrame()
        entry_exit_card.setObjectName("Card")
        ee_lay = QVBoxLayout(entry_exit_card)
        ee_lay.setContentsMargins(10, 6, 10, 6)
        ee_lay.setSpacing(4)
        ee_hdr = QHBoxLayout()
        self.crossing_title = QLabel("Vault entry and exit snapshots")
        self.crossing_title.setStyleSheet("font-weight: 700; font-size: 12px; color: #F8FAFC;")
        self.entry_exit_count_lbl = QLabel("Entries: 0 | Exits: 0")
        self.entry_exit_count_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")
        ee_hdr.addWidget(self.crossing_title)
        ee_hdr.addStretch()
        ee_hdr.addWidget(self.entry_exit_count_lbl)
        ee_lay.addLayout(ee_hdr)

        self.entry_exit_snaps_list = QListWidget()
        self.entry_exit_snaps_list.setIconSize(QSize(80, 48))
        self.entry_exit_snaps_list.setToolTip("Double-click any Entry / Exit snapshot to enlarge")
        self.entry_exit_snaps_list.itemDoubleClicked.connect(self._open_event_snapshot)
        ee_lay.addWidget(self.entry_exit_snaps_list, 1)

        activity_card = QFrame()
        activity_card.setObjectName("Card")
        act_lay = QVBoxLayout(activity_card)
        act_lay.setContentsMargins(10, 6, 10, 6)
        act_lay.setSpacing(4)
        act_hdr = QHBoxLayout()
        act_title = QLabel("Live Activity & Movement")
        act_title.setStyleSheet("font-weight: 700; font-size: 12px; color: #F8FAFC;")
        self.activity_filter = QComboBox()
        self.activity_filter.addItem("All Live Activity", "ALL")
        self.activity_filter.addItem("Entry / Exit & Arrivals Only", "EVENTS")
        self.activity_filter.addItem("System Alerts Only", "ALERTS")
        self.activity_filter.currentIndexChanged.connect(self._on_filter_changed)
        act_hdr.addWidget(act_title)
        act_hdr.addStretch()
        act_hdr.addWidget(self.activity_filter)
        act_lay.addLayout(act_hdr)

        self.live_movement_list = QListWidget()
        self.live_movement_list.setMaximumHeight(64)
        self.live_movement_list.setToolTip("Real-time person movement stage (Approaching, Entering, Exiting, Confirmed, Pending)")
        act_lay.addWidget(self.live_movement_list)

        self.activity_events_list = QListWidget()
        self.activity_events_list.setIconSize(QSize(56, 38))
        self.activity_events_list.itemDoubleClicked.connect(self._open_event_snapshot)
        act_lay.addWidget(self.activity_events_list, 1)

        tracking_card = QFrame(self)
        tracking_card.hide()
        self.tracking_table = QTableWidget(0, 5, tracking_card)
        self.tracking_table.setHorizontalHeaderLabels(["Cam", "Track ID", "Movement State", "Entry Time", "Time Inside"])
        self.tracking_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tracking_table.setEditTriggers(QTableWidget.NoEditTriggers)

        bottom_row.addWidget(entry_exit_card, 1)
        bottom_row.addWidget(activity_card, 1)

        self.person_monitoring_table = PersonMonitoringTableWidget(
            self.coordinator,
            on_preview=self._open_person_ref_preview,
        )
        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.addTab(self.person_monitoring_table, "Person Monitoring Table")
        self.bottom_tabs.addTab(bottom_container, "Snapshots && Live Activity")
        self.verification_tree = QTreeWidget()
        self.verification_tree.setHeaderLabels(["Process Verification", "Status / Time", "Camera / Reason"])
        self.verification_tree.setRootIsDecorated(True)
        self.bottom_tabs.addTab(self.verification_tree, "Process Verification")

        splitter.addWidget(self.bottom_tabs)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([430, 230])
        root.addWidget(splitter, 1)

    def _refresh_process_verification(self, run_id: int | None) -> None:
        """Render only persisted/live evidence; no synthetic completion is created."""
        tree = self.verification_tree
        collapsed = {tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())
                     if not tree.topLevelItem(i).isExpanded()}
        tree.clear()
        sessions = self.coordinator.db.get_active_sessions(run_id=run_id) if run_id else []
        records = self.coordinator.process_verification.list_for_run(run_id) if hasattr(self.coordinator, "process_verification") else []
        by_person = {}
        for rec in records:
            by_person.setdefault(rec.get("person_id"), {})[rec["step"]] = rec
        people = {}
        for session in sessions:
            pid = session.permanent_person_id
            if not pid:
                continue
            people[pid] = session.person_label or f"Person {pid}"
        for camera, worker in self.coordinator.workers.items():
            for person in worker.get_latest_view().tracked_persons:
                identity = self.coordinator.person_reid.get_person_for_track(camera, person.track_id)
                pid = identity.get("person_id") if identity else None
                key = pid if pid else (camera, person.track_id)
                people[key] = (self.coordinator.session_labels.label(run_id, pid, f"Person {pid}")
                               if pid else f"Identifying — Camera {camera}, Track {person.track_id}")
        for pid in by_person:
            if pid:
                people.setdefault(pid, self.coordinator.session_labels.label(run_id, pid, f"Person {pid}"))
        if not people:
            people[None] = "Workflow checklist — waiting for detections"
        for pid, label in people.items():
            root = QTreeWidgetItem([label, "", ""])
            tree.addTopLevelItem(root)
            person_records = by_person.get(pid, {})
            for group, steps in (("Entrance Process", ("approaching_detected", "entrance_count_updated", "before_id_snapshot", "id_presentation_detected", "id_card_snapshot", "id_ocr_completed", "entry_movement_detected", "entry_confirmed")),
                                 ("Vault Monitoring", ("inside_vault_detected", "person_identity_maintained", "occupancy_updated", "dwell_monitoring_started", "monitoring_active")),
                                 ("Exit Process", ("exit_movement_detected", "exit_line_crossed", "outside_region_confirmed", "exit_confirmed", "exit_snapshot", "exit_timestamp", "dwell_calculated", "occupancy_updated"))):
                group_item = QTreeWidgetItem([group, "", ""])
                root.addChild(group_item)
                for step in steps:
                    rec = person_records.get(step)
                    if rec:
                        when = rec["timestamp"].strftime("%Y-%m-%d %H:%M:%S") if rec.get("timestamp") else ""
                        reason = rec.get("failure_reason", "")
                        child = QTreeWidgetItem([step.replace("_", " ").title(), rec["status"] + (f" | {when}" if when else ""), f"Cam {rec.get('camera_id') or '-'}{(': ' + reason) if reason else ''}"])
                    else:
                        child = QTreeWidgetItem([step.replace("_", " ").title(), "PENDING", ""])
                    group_item.addChild(child)
                group_item.setExpanded(True)
            root.setExpanded(label not in collapsed)

    def open_gallery(self):
        from .snapshots_view import SnapshotsView
        dialog = QDialog(self)
        dialog.setWindowTitle("Snapshot Gallery")
        dialog.resize(1100, 760)
        QVBoxLayout(dialog).addWidget(SnapshotsView(self.coordinator))
        dialog.exec()
        dialog.deleteLater()

    def rebuild_camera_cards(self) -> None:
        while self.cams_grid.count():
            item = self.cams_grid.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(None)
        self.camera_cards.clear()

        cams = self.coordinator.camera_manager.get_all_camera_statuses(only_configured=True)
        visible_cams = cams
        selected = self.activity_filter.currentData()
        self.activity_filter.blockSignals(True)
        while self.activity_filter.count() > 3:
            self.activity_filter.removeItem(1)
        for index, camera in enumerate(cams, start=1):
            self.activity_filter.insertItem(index, f"{camera.id} | {camera.name}", f"CAM{camera.id}")
        self.activity_filter.setCurrentIndex(max(0, self.activity_filter.findData(selected)))
        self.activity_filter.blockSignals(False)

        show_overlays = self.overlay_chk.isChecked()
        for idx, cam in enumerate(visible_cams):
            card = _CameraPreviewCard(cam.id, cam.name, self.open_camera_fullscreen)
            card.canvas.set_show_ai_overlays(show_overlays)
            self.camera_cards[cam.id] = card
            cols = self._camera_columns()
            r, c = divmod(idx, cols)
            self.cams_grid.addWidget(card, r, c)

        # Keep cam1_canvas / cam2_canvas references safely bound for tests and helpers
        self._fallback_cam1_canvas = getattr(self, "_fallback_cam1_canvas", None) or VideoCanvas("Camera 1", interactive=False)
        self._fallback_cam2_canvas = getattr(self, "_fallback_cam2_canvas", None) or VideoCanvas("Camera 2", interactive=False)
        self.cam1_canvas = self.camera_cards[1].canvas if 1 in self.camera_cards else self._fallback_cam1_canvas
        self.cam2_canvas = self.camera_cards[2].canvas if 2 in self.camera_cards else self._fallback_cam2_canvas
        self.cam1_canvas.set_detailed_overlay(False)
        self.cam2_canvas.set_detailed_overlay(False)

        self.cam1_count_lbl = self.camera_cards[1].count_lbl if 1 in self.camera_cards else QLabel("Live Outside Count: 0")
        self.cam2_count_lbl = self.camera_cards[2].count_lbl if 2 in self.camera_cards else QLabel("Live Inside Count: 0")
        self.cam1_fps_lbl = self.camera_cards[1].fps_lbl if 1 in self.camera_cards else QLabel("0.0 FPS")
        self.cam2_fps_lbl = self.camera_cards[2].fps_lbl if 2 in self.camera_cards else QLabel("0.0 FPS")
        self.cam1_status_lbl = self.camera_cards[1].status_lbl if 1 in self.camera_cards else QLabel("UNCONFIGURED")
        self.cam2_status_lbl = self.camera_cards[2].status_lbl if 2 in self.camera_cards else QLabel("UNCONFIGURED")
        self.cam1_tamper_lbl = self.camera_cards[1].tamper_lbl if 1 in self.camera_cards else QLabel("Tamper: Standby")
        self.cam2_tamper_lbl = self.camera_cards[2].tamper_lbl if 2 in self.camera_cards else QLabel("Tamper: Standby")

    def _camera_columns(self):
        return max(1, min(3, (self.camera_scroll.width() - 16) // 400))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "camera_scroll"):
            return
        cols = self._camera_columns()
        for index, card in enumerate(self.camera_cards.values()):
            row, column = divmod(index, cols)
            if self.cams_grid.itemAtPosition(row, column) is None or self.cams_grid.itemAtPosition(row, column).widget() is not card:
                self.cams_grid.addWidget(card, row, column)

    def _on_filter_changed(self) -> None:
        self._last_activity_sig = None
        self.refresh_data()

    def _on_start_session(self) -> None:
        self.session_status_lbl.setText("Initializing")
        self.session_status_lbl.setStyleSheet(status_pill_style("INITIALIZING"))
        run = self.coordinator.start_monitoring_session()
        self._last_activity_sig = None
        self._last_ee_sig = None
        self._last_tracks_sig = None
        self.person_monitoring_table._last_sig = None
        self.refresh_data()
        self.person_monitoring_table.refresh()
        self.refresh_fullscreen_data()
        if run.occupancy_verification_status == "Verification Required" and self.isVisible():
            self._on_verify_occupancy()

    def _on_stop_session(self, *, skip_confirm: bool = False) -> None:
        st = self.coordinator.get_session_run_status()
        active_run = st.get("active_run")
        occ = self.coordinator.occupancy_engine.get_summary()
        rem_inside = int(occ.get("people_currently_inside", 0) or 0)
        if not skip_confirm and active_run is not None:
            dlg = EndSessionConfirmDialog(active_run, rem_inside, parent=self)
            if dlg.exec() != QDialog.Accepted:
                return
        self.coordinator.stop_monitoring_session()
        self._last_activity_sig = None
        self._last_ee_sig = None
        self._last_tracks_sig = None
        self.person_monitoring_table._last_sig = None
        self.refresh_data()
        self.person_monitoring_table.refresh()
        self.refresh_fullscreen_data()

    def _on_verify_occupancy(self) -> None:
        st = self.coordinator.get_session_run_status()
        run = st.get("active_run") or st.get("display_run")
        if run is None:
            return
        unresolved = self.coordinator.db.list_unfinished_prior_visits(exclude_run_id=run.id)
        if not unresolved:
            self.coordinator.db.set_run_occupancy_verification(run.id, "Verified (0 Inside)", initial_occupancy_count=0)
            self.refresh_data()
            return
        dlg = OccupancyVerificationDialog(self.coordinator, run.id, unresolved, parent=self)
        if dlg.exec() == QDialog.Accepted:
            self.refresh_data()

    def _toggle_overlays(self, checked: bool) -> None:
        for card in self.camera_cards.values():
            card.canvas.set_show_ai_overlays(checked)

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

    def _open_person_ref_preview(self, image_path: str, pixmap: QPixmap | None, metadata_text: str) -> None:
        if (image_path and Path(image_path).is_file()) or (pixmap is not None and not pixmap.isNull()):
            SnapshotPreviewDialog(image_path, metadata_text, self, pixmap=pixmap).exec()

    def _tamper_status_for_camera(self, cam_id: int, cam, view) -> str:
        ctrl = getattr(self.coordinator, "pipeline_controller", None)
        if ctrl is not None and not ctrl.is_enabled("camera_tampering"):
            return "Disabled"
        if hasattr(self.coordinator, "tamper_detector"):
            t_st = self.coordinator.tamper_detector.get_state(cam_id).status.value
            if cam and cam.connection_status == ConnectionStatus.CONNECTED and t_st == TamperingStatus.DISCONNECTED.value:
                return TamperingStatus.NORMAL.value
            return t_st
        if view is not None and getattr(view, "tamper_status", ""):
            return str(view.tamper_status)
        if cam and cam.connection_status == ConnectionStatus.CONNECTED:
            return TamperingStatus.NORMAL.value
        return TamperingStatus.DISCONNECTED.value

    def _refresh_tracking_table(self, occ: dict) -> None:
        rows: list[tuple[str, str, str, str, str]] = []
        seen_cam2_tids: set[tuple[int, int]] = set()
        for t in occ.get("live_tracks_details", []):
            cam_id = int(t.get("camera_id", 0))
            tid = int(t.get("track_id", 0))
            if cam_id in self.coordinator.vault_ids:
                seen_cam2_tids.add((cam_id, tid))
            sec = int(t.get("inside_seconds") or 0)
            dur_str = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}" if t.get("session_id") or sec > 0 else "—"
            reid_info = (
                self.coordinator.person_reid.get_person_for_track(cam_id, tid)
                if hasattr(self.coordinator, "person_reid")
                else None
            )
            id_txt = reid_info["person_label"] if reid_info and reid_info.get("person_id") else "Unknown"
            rows.append((
                f"Cam {cam_id}",
                id_txt,
                str(t.get("state", "—")),
                str(t.get("entry_time", "—")),
                dur_str,
            ))
        for sess in occ.get("active_sessions", []):
            if (sess.camera_id, sess.track_id) not in seen_cam2_tids:
                sec = int(sess.duration_seconds)
                dur_str = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
                rows.append((
                    f"Cam {sess.camera_id}",
                    sess.person_label or "Unknown",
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
        cameras = {c.id: c for c in self.coordinator.camera_manager.get_all_camera_statuses(only_configured=True)}
        visible_ids = list(cameras)
        if not visible_ids and cameras:
            visible_ids = [next(iter(cameras.keys()))]
        if list(self.camera_cards.keys()) != visible_ids:
            self.rebuild_camera_cards()

        for cid, card in self.camera_cards.items():
            cam = cameras.get(cid)
            pkt = self.coordinator.camera_manager.get_latest_frame(cid)
            worker = self.coordinator.workers.get(cid)
            view = worker.get_latest_view() if worker else None
            roi = self.coordinator.polygon_manager.get_polygon(cid)
            lines = self.coordinator.polygon_manager.get_camera_lines(cid)
            roi_cfg = self.coordinator.polygon_manager.get_roi_config(cid)

            if cam:
                card.status_lbl.setText(cam.connection_status.value)
                card.status_lbl.setStyleSheet(status_pill_style(cam.connection_status.value))
                inf_ms = view.inference_ms if view else 0.0
                card.fps_lbl.setText(f"{cam.actual_fps:.1f} FPS | AI {inf_ms:.0f} ms")
                banner = cam.last_error if cam.connection_status.value != "CONNECTED" else ""
                role = cam.role.value.replace("_", " ").title().replace("Outside Room", "Outside Vault")
                card.title_lbl.setText(f"{cid:02d} | {cam.name} | {role}")
                if not cam.enabled:
                    card.status_lbl.setText("Disabled")
                if worker:
                    policies = self.coordinator.policies.assigned(worker)
                    mode = self.coordinator.policies.mode(cid)
                    rules = f"{len(policies)} custom" if mode == "Custom" else "Default"
                    card.fps_lbl.setText(f"{cam.actual_fps:.1f} FPS | {worker.detection_status} | Rules {rules}")
                    card.fps_lbl.setToolTip(f"{worker.assignment} | {inf_ms:.1f} ms")
            else:
                banner = "Unconfigured"

            tamper_str = self._tamper_status_for_camera(cid, cam, view)
            if view and view.updated_at and (view.tamper_status == "Disabled" or view.tamper_detail == "Camera rules"):
                tamper_str = view.tamper_status
            card.tamper_lbl.setText(f"Tamper: {tamper_str}")
            card.tamper_lbl.setStyleSheet(status_pill_style(tamper_str))

            card.canvas.set_frame(
                pkt.frame if pkt else None,
                tracked=view.tracked_persons if view else [],
                roi=roi,
                lines_cfg=lines,
                roi_cfg=roi_cfg,
                status_banner=banner,
                frame_seq=pkt.sequence if pkt else -1,
                tracked_updated_at=view.updated_at if view else None,
            )

    def refresh_data(self) -> None:
        occ = self.coordinator.occupancy_engine.get_summary()
        running = bool(occ.get("session_running"))
        disp_run = occ.get("display_run")
        disp_run_id = occ.get("display_run_id")
        require_manual = self.coordinator.config.require_manual_session

        self.btn_start_session.setEnabled(not running)
        self.btn_stop_session.setEnabled(running)
        self.session_observed_lbl.setText(f"Observed: {occ.get('total_people_observed', 0)}")
        interrupted = getattr(self.coordinator, "interrupted_sessions_on_startup", []) or []

        if disp_run is not None:
            dur = int(disp_run.duration_seconds)
            hh, rem = divmod(dur, 3600)
            mm, ss = divmod(rem, 60)
            code = getattr(disp_run, "session_code", "") or f"SESS-{disp_run.id:04d}"
            self.session_id_lbl.setText(f"Session: {code}")
            self.session_start_lbl.setText(f"Start: {disp_run.started_at:%Y-%m-%d %H:%M:%S}")
            self.session_duration_lbl.setText(f"Duration: {hh:02d}:{mm:02d}:{ss:02d}")
            disp_st = getattr(disp_run, "display_status", None) or ("Active" if running else "Completed")
            self.session_status_lbl.setText(disp_st)
            self.session_status_lbl.setStyleSheet(status_pill_style(disp_st))
            occ_ver = getattr(disp_run, "occupancy_verification_status", "") or ""
            if occ_ver == "Verification Required":
                self.session_occ_ver_lbl.setText("Occupancy: Verification Required")
                self.session_occ_ver_lbl.setStyleSheet(status_pill_style("VERIFICATION REQUIRED"))
                self.session_occ_ver_lbl.show()
                self.btn_verify_occupancy.show()
            elif occ_ver:
                self.session_occ_ver_lbl.setText(f"Occupancy: {occ_ver}")
                self.session_occ_ver_lbl.setStyleSheet(status_pill_style("VERIFIED"))
                self.session_occ_ver_lbl.show()
                self.btn_verify_occupancy.hide()
        elif interrupted:
            last_int = interrupted[0]
            self.session_id_lbl.setText(f"Recovered: {last_int.session_code}")
            self.session_start_lbl.setText(f"Start: {last_int.started_at:%Y-%m-%d %H:%M:%S}")
            self.session_duration_lbl.setText("Duration: 00:00:00")
            self.session_status_lbl.setText("Interrupted")
            self.session_status_lbl.setStyleSheet(status_pill_style("INTERRUPTED"))
            self.session_occ_ver_lbl.setText("Previous session interrupted — review or start new session")
            self.session_occ_ver_lbl.setStyleSheet(status_pill_style("VERIFICATION REQUIRED"))
            self.session_occ_ver_lbl.show()
            self.btn_verify_occupancy.hide()
        elif require_manual:
            self.session_id_lbl.setText("Session: --")
            self.session_start_lbl.setText("Start: --")
            self.session_duration_lbl.setText("Duration: 00:00:00")
            self.session_status_lbl.setText("Not Started")
            self.session_status_lbl.setStyleSheet(status_pill_style("NOT STARTED"))
            self.session_occ_ver_lbl.hide()
            self.btn_verify_occupancy.hide()
        else:
            self.session_id_lbl.setText("Session: Continuous")
            self.session_start_lbl.setText("Start: Active")
            self.session_duration_lbl.setText("")
            self.session_status_lbl.setText("Active")
            self.session_status_lbl.setStyleSheet(status_pill_style("ACTIVE"))
            self.session_occ_ver_lbl.hide()
            self.btn_verify_occupancy.hide()

        inside = occ["people_currently_inside"]
        cards_data: list[tuple[int, str, str | None]] = []
        for s in occ["active_sessions"]:
            reid_person = (
                self.coordinator.person_reid.get_person_label_for_session(s.id)
                if hasattr(self.coordinator, "person_reid")
                else None
            )
            if reid_person:
                feat_sum = str((reid_person.get("appearance_features") or {}).get("summary") or "")
                sim_val = reid_person.get("last_similarity")
                sim_str = f" | Sim {sim_val:.2f}" if isinstance(sim_val, (int, float)) else ""
                p_lbl = str(reid_person.get("person_label") or s.person_label or f"Track {s.track_id}")
                card_txt = f"{p_lbl} (Track {s.track_id})\n{feat_sum}{sim_str} | {s.status}"
                ref_path = (
                    reid_person.get("isolated_image_path")
                    or reid_person.get("best_snapshot_path")
                    or reid_person.get("original_snapshot_path")
                    or self.coordinator.event_manager.get_person_reference_path(s.id)
                    or s.entry_snapshot_path
                    or s.outside_snapshot_path
                )
            else:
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
            self.person_cards.hide()

        self._refresh_process_verification(disp_run_id)

        last_en = occ.get("last_entry_timestamp")
        last_ex = occ.get("last_exit_timestamp")
        en_sub = f"Last: {last_en.strftime('%H:%M:%S') if hasattr(last_en, 'strftime') else last_en}" if last_en else "Complete doorway entries"
        ex_sub = f"Last: {last_ex.strftime('%H:%M:%S') if hasattr(last_ex, 'strftime') else last_ex}" if last_ex else "Complete doorway exits"

        self.card_inside.set_data(str(occ["vault_visual_count"]), f"Open visits: {inside} | Unresolved: {occ['unresolved_visits']}")
        self.card_arrivals.set_data(
            str(occ["outside_room_occupancy"]),
            f"Entries/Exits: {occ['outside_entries_today']}/{occ['outside_exits_today']} | Arrivals: {occ['outside_arrivals_today']}",
        )
        counts = occ.get("camera_counts", {})
        for cid, card in self.camera_cards.items():
            prefix = "Outside " if cid in self.coordinator.outside_ids else "Inside " if cid in self.coordinator.vault_ids else ""
            card.count_lbl.setText(f"Live {prefix}Count: {counts.get(cid, 0)}")
        cameras = self.coordinator.camera_manager.get_all_camera_statuses(only_configured=True)
        active = sum(c.enabled and c.connection_status.value == "CONNECTED" for c in cameras)
        offline = sum(c.enabled for c in cameras) - active
        active_alerts = self.coordinator.db.active_alert_count(disp_run_id) if running else 0
        self.camera_totals.setText(
            f"Cameras {len(cameras)} | Active {active} | Offline {offline} | "
            f"Live detections {sum(counts.values())} | Confirmed occupancy {inside} | New alerts {active_alerts}")

        self._refresh_tracking_table(occ)
        self.person_monitoring_table.refresh()

        filt = str(self.activity_filter.currentData() or "ALL")
        self._refresh_live_movement(filt)

        if require_manual and disp_run_id is None:
            events = []
            alerts = []
            crossings = []
        else:
            events = self.coordinator.db.list_events(run_id=disp_run_id, limit=30) if filt != "ALERTS" else []
            alerts = self.coordinator.alert_manager.list_alerts(run_id=disp_run_id, limit=20) if filt != "EVENTS" else []
            crossings = [
                ev for ev in self.coordinator.db.list_events(
                    event_status=EventStatus.CONFIRMED.value, run_id=disp_run_id, limit=25
                ) if ev.event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT)
            ]
        reports_by_event = reports_for_events(self.coordinator, (ev.id for ev in events + crossings))
        visits = _visit_lookup(self.coordinator, events + crossings, disp_run_id)
        names = {ev.id: event_person(reports_by_event.get(ev.id), visits.get(ev.session_id))
                 for ev in events + crossings}
        latest = {}
        for ev in crossings:
            latest.setdefault(ev.event_type, f"{names[ev.id]} at {ev.timestamp:%H:%M:%S}")
        self.card_entries.set_data(str(occ["vault_entries_today"]), latest.get(EventType.VAULT_ENTRY, en_sub))
        self.card_exits.set_data(str(occ["vault_exits_today"]), latest.get(EventType.VAULT_EXIT, ex_sub))
        self.entry_exit_count_lbl.setText(
            f"Entries: {occ['vault_entries_today']} | Exits: {occ['vault_exits_today']}"
        )
        self._refresh_entry_exit_snaps(disp_run_id, require_manual, crossings, names, visits)

        sig = (
            filt,
            disp_run_id,
            tuple((ev.id, ev.snapshot_path, ev.validation_notes, names[ev.id]) for ev in events),
            tuple((a.id, a.severity.value, a.title, a.message) for a in alerts),
            tuple((eid, rep.get("person_label"), rep.get("quality_score")) for eid, rep in sorted(reports_by_event.items())),
        )
        if sig == self._last_activity_sig:
            return
        self._last_activity_sig = sig

        if require_manual and disp_run_id is None:
            self.activity_events_list.clear()
            placeholder = QListWidgetItem("No active session — click 'Start Session' above to begin recording entries, exits & snapshots.")
            placeholder.setForeground(QColor("#94A3B8"))
            self.activity_events_list.addItem(placeholder)
            return

        label_map = {
            "OUTSIDE ARRIVAL": "Person Arrived (Outside Polygon)",
            "ENTRY_ATTEMPT": "Person Arrived (Outside Polygon)",
            "OUTSIDE ENTRY": "Outside Line Entry",
            "OUTSIDE_EXIT": "Outside Line Exit",
            "VAULT ENTRY": "Person Entered Vault",
            "VAULT_ENTRY": "Person Entered Vault",
            "VAULT EXIT": "Person Exited Vault",
            "VAULT_EXIT": "Person Exited Vault",
        }

        merged: list[tuple[object, str, object]] = []
        for ev in events:
            if filt.startswith("CAM") and filt != f"CAM{ev.camera_id}":
                continue
            merged.append((ev.timestamp, "event", ev))
        for al in alerts:
            if filt.startswith("CAM") and filt != f"CAM{al.camera_id}":
                continue
            merged.append((al.timestamp, "alert", al))

        merged.sort(key=lambda x: x[0], reverse=True)

        self.activity_events_list.clear()
        for _ts, kind, obj in merged[:40]:
            if kind == "event":
                ev = obj
                nice = label_map.get(ev.event_type.value, ev.event_type.value)
                sess_txt = f" | Session #{ev.session_id}" if ev.session_id else ""
                rep = reports_by_event.get(ev.id)
                reid_txt = ""
                is_vault_crossing = ev.event_status == EventStatus.CONFIRMED and ev.event_type in (
                    EventType.VAULT_ENTRY, EventType.VAULT_EXIT
                )
                if is_vault_crossing:
                    nice = _vault_movement(ev, names[ev.id])
                if rep:
                    person_text = "" if is_vault_crossing else f"{event_person(rep)} "
                    reid_txt = (
                        f" | {person_text}"
                        f"[{rep.get('identity_verification_status')} | Sim {float(rep.get('appearance_similarity') or 0.0):.2f}]"
                    )
                txt = (
                    f"{ev.timestamp.strftime('%H:%M:%S')} — {nice} | {ev.camera_name} "
                    f"(Track {ev.track_id}{sess_txt}){reid_txt}"
                )
                if rep and rep.get("quality_warning"):
                    txt += f"\nQuality Warning: {rep['quality_warning']}"
                elif " | " in ev.validation_notes:
                    txt += "\n" + ev.validation_notes.split(" | ", 1)[1]
                thumb_path = ev.snapshot_path
                item = QListWidgetItem(txt)
                icon = _get_cached_icon(self._icon_cache, thumb_path)
                if icon is not None:
                    item.setIcon(icon)
                if thumb_path:
                    item.setData(Qt.UserRole, thumb_path)
                if "EXIT" in ev.event_type.value:
                    item.setForeground(QColor("#60A5FA"))
                else:
                    item.setForeground(QColor("#4ADE80"))
                self.activity_events_list.addItem(item)
            else:
                al = obj
                txt = f"{al.timestamp.strftime('%H:%M:%S')} — [{al.severity.value}] {al.title}: {al.message}"
                item = QListWidgetItem(txt)
                if al.severity.value == "CRITICAL":
                    item.setForeground(QColor("#F87171"))
                elif al.severity.value == "WARNING":
                    item.setForeground(QColor("#FBBF24"))
                self.activity_events_list.addItem(item)

    @staticmethod
    def _movement_color(activity_status: str) -> QColor:
        if activity_status in ("APPROACHING_VAULT", "APPROACHING_EXIT"):
            return QColor("#60A5FA")
        if activity_status in ("NEAR_ENTRANCE", "NEAR_EXIT"):
            return QColor("#FBBF24")
        if activity_status in ("ENTERING_VAULT", "EXITING_VAULT"):
            return QColor("#FB923C")
        if activity_status in ("ENTERED_VAULT", "INSIDE_VAULT"):
            return QColor("#4ADE80")
        if activity_status in ("EXITED_VAULT", "OUTSIDE_VAULT"):
            return QColor("#94A3B8")
        if activity_status == "PENDING_VERIFICATION":
            return QColor("#FBBF24")
        return QColor("#F8FAFC")

    def _refresh_live_movement(self, filt: str) -> None:
        from vault_monitor.events.person_reid import format_activity_message

        rows: list[tuple[int, int, str, str, str]] = []
        workers = getattr(self.coordinator, "workers", {}) or {}
        for cid in sorted(workers.keys()):
            if filt.startswith("CAM") and filt != f"CAM{cid}":
                continue
            worker = workers.get(cid)
            if worker is None:
                continue
            view = worker.get_latest_view()
            if view is None:
                continue
            for p in view.tracked_persons:
                act = p.activity_status or "PERSON_DETECTED"
                loc = p.location_status or "OUTSIDE"
                msg = p.activity_message
                if not msg:
                    reid_info = (
                        self.coordinator.person_reid.get_person_for_track(cid, p.track_id)
                        if hasattr(self.coordinator, "person_reid")
                        else None
                    )
                    lbl = reid_info["person_label"] if reid_info else "UNCERTAIN"
                    msg = format_activity_message(lbl, act, cid)
                rows.append((cid, p.track_id, act, loc, msg))

        sig = tuple(rows)
        if sig == getattr(self, "_last_live_move_sig", None):
            return
        self._last_live_move_sig = sig
        self.live_movement_list.clear()
        if not rows:
            empty = QListWidgetItem("Live Movement: No people currently tracked in camera view.")
            empty.setForeground(QColor("#94A3B8"))
            self.live_movement_list.addItem(empty)
            return
        for cid, tid, act, _loc, msg in rows:
            item = QListWidgetItem(f"{msg}  [Cam {cid} | Track {tid}]")
            item.setForeground(self._movement_color(act))
            self.live_movement_list.addItem(item)

    def _refresh_entry_exit_snaps(
        self,
        disp_run_id: int | None,
        require_manual: bool,
        ee_events: list[EventOut],
        names: dict[int, str],
        sessions_by_id: dict[int, SessionOut],
    ) -> None:
        ee_sig = (
            disp_run_id,
            tuple((ev.id, ev.snapshot_path, ev.session_id, names[ev.id]) for ev in ee_events),
            tuple((s.id, s.duration_seconds) for s in sessions_by_id.values() if s.exit_time),
        )
        if ee_sig == self._last_ee_sig:
            return
        self._last_ee_sig = ee_sig

        self.entry_exit_snaps_list.clear()
        self.crossing_title.setText("Vault entry and exit snapshots")
        if require_manual and disp_run_id is None:
            placeholder = QListWidgetItem("Start a session to capture person Entry & Exit snapshots.")
            placeholder.setForeground(QColor("#94A3B8"))
            self.entry_exit_snaps_list.addItem(placeholder)
            return
        if not ee_events:
            placeholder = QListWidgetItem("No confirmed Entry or Exit person snapshots yet.")
            placeholder.setForeground(QColor("#94A3B8"))
            self.entry_exit_snaps_list.addItem(placeholder)
            return

        for idx, ev in enumerate(ee_events):
            session = sessions_by_id.get(ev.session_id)
            person = names[ev.id]
            exiting = ev.event_type == EventType.VAULT_EXIT
            icon = _get_cached_icon(self._icon_cache, ev.snapshot_path, size=(80, 48))
            saved = "Snapshot saved" if icon else ("Snapshot unavailable" if ev.snapshot_path else "Snapshot not saved")
            details = f"{saved} | Track {ev.track_id}"
            if exiting and session and session.exit_event_id == ev.id and session.exit_time:
                details += f" | Dwell {session.duration_seconds:.1f}s"
            elif exiting and ev.session_id is None:
                details += " | No paired entry"
            item = QListWidgetItem(f"{ev.timestamp:%H:%M:%S}  {_vault_movement(ev, person)}\n{details}")
            if idx == 0:
                self.crossing_title.setText(f"Latest · {_vault_movement(ev, person)}")
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            if icon is not None:
                item.setIcon(icon)
                item.setData(Qt.UserRole, ev.snapshot_path)
            item.setToolTip(f"{ev.camera_name} | {ev.timestamp:%Y-%m-%d %H:%M:%S} UTC\n{ev.snapshot_path or saved}")
            item.setForeground(QColor("#60A5FA") if exiting else QColor("#4ADE80"))
            self.entry_exit_snaps_list.addItem(item)
