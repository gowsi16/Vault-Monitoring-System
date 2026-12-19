"""Main PySide6 Desktop Window with 7-page persistent sidebar navigation."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.theme import DARK_QSS
from vault_monitor.ui.views import (
    CameraConfigView,
    DashboardView,
    PolygonROIView,
    RFIDView,
    ReportsView,
    SettingsView,
    SnapshotsView,
)


class VaultMainWindow(QMainWindow):
    """Primary desktop window hosting all 7 vault monitoring navigation pages."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self.setWindowTitle("VaultGuard AI — Dual Camera Vault Room Monitoring System")
        self.resize(1460, 900)
        self.setStyleSheet(DARK_QSS)

        self._build_ui()

        self._video_timer = QTimer(self)
        self._video_timer.timeout.connect(self._tick_video)
        self._video_timer.start(self.coordinator.config.preferences.ui_video_refresh_ms)

        self._data_timer = QTimer(self)
        self._data_timer.timeout.connect(self._tick_data)
        self._data_timer.start(self.coordinator.config.preferences.ui_data_refresh_ms)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_row = QHBoxLayout(central)
        main_row.setContentsMargins(0, 0, 0, 0)
        main_row.setSpacing(0)

        # Persistent Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(225)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(12, 16, 12, 16)
        sb_lay.setSpacing(6)

        brand = QLabel("VaultGuard AI")
        brand.setStyleSheet("font-size: 18px; font-weight: 800; color: #58a6ff; padding: 4px 6px;")
        sub = QLabel("Dual Camera CCTV System")
        sub.setStyleSheet("font-size: 11px; color: #8b949e; padding: 0px 6px 12px 6px;")
        sb_lay.addWidget(brand)
        sb_lay.addWidget(sub)

        self.stack = QStackedWidget()
        self.dashboard_view = DashboardView(self.coordinator)
        self.polygon_view = PolygonROIView(self.coordinator)
        self.camera_view = CameraConfigView(self.coordinator)
        self.snapshots_view = SnapshotsView(self.coordinator)
        self.rfid_view = RFIDView(self.coordinator)
        self.reports_view = ReportsView(self.coordinator)
        self.settings_view = SettingsView(self.coordinator)

        pages = [
            ("Live Dashboard", self.dashboard_view),
            ("ROI & Zone Setup", self.polygon_view),
            ("Camera Configuration", self.camera_view),
            ("Snapshot Gallery", self.snapshots_view),
            ("RFID Integration", self.rfid_view),
            ("Reports & History", self.reports_view),
            ("Settings", self.settings_view),
        ]

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        for idx, (label, widget) in enumerate(pages):
            self.stack.addWidget(widget)
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda _chk=False, i=idx: self._switch_page(i))
            self._nav_group.addButton(btn, idx)
            sb_lay.addWidget(btn)

        sb_lay.addStretch()

        self.sys_badge = QLabel("Engine: Initializing")
        self.sys_badge.setWordWrap(True)
        self.sys_badge.setStyleSheet("color: #8b949e; font-size: 11px; padding: 8px; background: #0d1117; border-radius: 6px;")
        sb_lay.addWidget(self.sys_badge)

        main_row.addWidget(sidebar)

        # Right Pane: Top Bar + Stacked Views
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(44)
        tb_lay = QHBoxLayout(top_bar)
        tb_lay.setContentsMargins(16, 0, 16, 0)
        self.top_status_lbl = QLabel("People Inside Vault: 0  |  Outside Count: 0")
        self.top_status_lbl.setStyleSheet("font-weight: 600;")
        self.api_lbl = QLabel(
            f"API: http://{self.coordinator.config.api_host}:{self.coordinator.config.api_port}/docs"
        )
        self.api_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        tb_lay.addWidget(self.top_status_lbl)
        tb_lay.addStretch()
        tb_lay.addWidget(self.api_lbl)

        right_col.addWidget(top_bar)
        right_col.addWidget(self.stack, 1)
        main_row.addLayout(right_col, 1)

    def _switch_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        widget = self.stack.currentWidget()
        if widget is self.snapshots_view:
            self.snapshots_view.refresh_gallery()
        elif widget is self.reports_view:
            self.reports_view.refresh_data()
        elif widget is self.camera_view:
            self.camera_view.refresh_statuses()
        elif widget is self.settings_view:
            self.settings_view.load_settings()

    def _tick_video(self) -> None:
        current = self.stack.currentWidget()
        if current is self.dashboard_view:
            self.dashboard_view.refresh_video_frames()
        elif current is self.polygon_view:
            self.polygon_view.refresh_video()
        self.dashboard_view.refresh_fullscreen_video()

    def _tick_data(self) -> None:
        s = self.coordinator.get_settings_dict(include_db_stats=False)
        occ = self.coordinator.occupancy_engine.get_summary()
        disp_run = occ.get("display_run")
        if occ.get("session_running") and disp_run is not None:
            run_tag = f"{disp_run.name} RUNNING"
        elif disp_run is not None:
            run_tag = f"{disp_run.name} STOPPED"
        elif self.coordinator.config.require_manual_session:
            run_tag = "Session Stopped"
        else:
            run_tag = "Continuous"
        self.top_status_lbl.setText(
            f"[{run_tag}]  |  Inside visible: {occ['vault_visual_count']}  |  Open visits: {occ['people_currently_inside']}  |  "
            f"Outside Count: {occ['outside_room_occupancy']}  |  "
            f"Arrivals: {occ['outside_arrivals_today']}"
        )
        model_info = "YOLO Ready" if s["model_loaded"] else "Weights Missing"
        self.sys_badge.setText(
            f"Device: {s['active_device']}\n"
            f"Tracker: {s['ai']['tracker_type']}\n"
            f"AI: {model_info}"
        )

        # Sync refresh timer if updated in Settings
        want_ms = int(s["preferences"]["ui_video_refresh_ms"])
        if self._video_timer.interval() != want_ms:
            self._video_timer.setInterval(want_ms)

        current = self.stack.currentWidget()
        if current is self.dashboard_view:
            self.dashboard_view.refresh_data()
        elif current is self.snapshots_view:
            self.snapshots_view.refresh_if_changed()
        elif current is self.camera_view:
            self.camera_view.refresh_statuses()
        self.dashboard_view.refresh_fullscreen_data()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._video_timer.stop()
        self._data_timer.stop()
        self.dashboard_view.close_fullscreen()
        self.coordinator.stop()
        super().closeEvent(event)
