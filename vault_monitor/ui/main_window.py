"""Main PySide6 Desktop Window with 7-page persistent sidebar navigation."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QCursor, QResizeEvent, QShowEvent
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
        central.setMouseTracking(True)
        self.setCentralWidget(central)
        main_row = QHBoxLayout(central)
        main_row.setContentsMargins(0, 0, 0, 0)
        main_row.setSpacing(0)

        # Slim Left-Edge Hover Trigger Rail (sidebar stays hidden until cursor hovers left edge)
        self.sidebar_rail = QFrame()
        self.sidebar_rail.setObjectName("Sidebar")
        self.sidebar_rail.setFixedWidth(12)
        self.sidebar_rail.setMouseTracking(True)
        self.sidebar_rail.setToolTip("Hover left edge to open navigation menu")
        rail_lay = QVBoxLayout(self.sidebar_rail)
        rail_lay.setContentsMargins(0, 0, 0, 0)
        rail_lbl = QLabel("›")
        rail_lbl.setAlignment(Qt.AlignCenter)
        rail_lbl.setStyleSheet("color: #58a6ff; font-weight: 700; font-size: 12px; border: none;")
        rail_lay.addStretch()
        rail_lay.addWidget(rail_lbl)
        rail_lay.addStretch()
        main_row.addWidget(self.sidebar_rail)

        # Auto-Hiding Hover Overlay Sidebar
        self.sidebar = QFrame(central)
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(225)
        self.sidebar.setMouseTracking(True)
        sb_lay = QVBoxLayout(self.sidebar)
        sb_lay.setContentsMargins(12, 14, 12, 14)
        sb_lay.setSpacing(6)

        brand = QLabel("VaultGuard AI")
        brand.setStyleSheet("font-size: 18px; font-weight: 800; color: #58a6ff; padding: 4px 6px;")
        sub = QLabel("Dual Camera CCTV System")
        sub.setStyleSheet("font-size: 11px; color: #8b949e; padding: 0px 6px 10px 6px;")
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
            btn.setMouseTracking(True)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda _chk=False, i=idx: self._on_nav_clicked(i))
            self._nav_group.addButton(btn, idx)
            sb_lay.addWidget(btn)

        sb_lay.addStretch()

        self.sys_badge = QLabel("Engine: Initializing")
        self.sys_badge.setWordWrap(True)
        self.sys_badge.setStyleSheet("color: #8b949e; font-size: 11px; padding: 8px; background: #0d1117; border-radius: 6px;")
        sb_lay.addWidget(self.sys_badge)

        main_row.addWidget(self.stack, 1)

        self._sb_hide_timer = QTimer(self)
        self._sb_hide_timer.setSingleShot(True)
        self._sb_hide_timer.setInterval(150)
        self._sb_hide_timer.timeout.connect(self._check_hide_sidebar)

        self.sidebar.hide()
        central.installEventFilter(self)
        self.sidebar_rail.installEventFilter(self)
        self.sidebar.installEventFilter(self)

    def _on_nav_clicked(self, index: int) -> None:
        self._switch_page(index)
        self._hide_sidebar()

    def _show_sidebar(self) -> None:
        self._sb_hide_timer.stop()
        c = self.centralWidget()
        if c is not None:
            self.sidebar.setGeometry(0, 0, 225, max(100, c.height()))
        self.sidebar.show()
        self.sidebar.raise_()

    def _hide_sidebar(self) -> None:
        self._sb_hide_timer.stop()
        self.sidebar.hide()

    def _check_hide_sidebar(self) -> None:
        c = self.centralWidget()
        if c is None:
            self.sidebar.hide()
            return
        local_pos = c.mapFromGlobal(QCursor.pos())
        inside_drawer = self.sidebar.isVisible() and self.sidebar.geometry().contains(local_pos)
        inside_rail = self.sidebar_rail.geometry().contains(local_pos)
        if not (inside_drawer or inside_rail):
            self.sidebar.hide()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        rail = getattr(self, "sidebar_rail", None)
        sidebar = getattr(self, "sidebar", None)
        if rail is None or sidebar is None:
            return super().eventFilter(watched, event)
        if watched is rail:
            if event.type() in (QEvent.Type.Enter, QEvent.Type.HoverEnter, QEvent.Type.MouseMove):
                self._show_sidebar()
            elif event.type() == QEvent.Type.Leave:
                self._sb_hide_timer.start()
        elif watched is sidebar:
            if event.type() in (QEvent.Type.Enter, QEvent.Type.HoverEnter):
                self._sb_hide_timer.stop()
            elif event.type() == QEvent.Type.Leave:
                self._sb_hide_timer.start()
        elif watched is self.centralWidget():
            if event.type() == QEvent.Type.MouseMove:
                pos = event.position() if hasattr(event, "position") else event.pos()
                if pos.x() <= 14:
                    self._show_sidebar()
            elif event.type() == QEvent.Type.Resize and sidebar.isVisible():
                c = self.centralWidget()
                if c is not None:
                    sidebar.setGeometry(0, 0, 225, max(100, c.height()))
        return super().eventFilter(watched, event)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        QTimer.singleShot(0, self._hide_sidebar)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        c = self.centralWidget()
        sidebar = getattr(self, "sidebar", None)
        if c is not None and sidebar is not None and sidebar.isVisible():
            sidebar.setGeometry(0, 0, 225, max(100, c.height()))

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
        elif current is self.reports_view:
            self.reports_view.refresh_if_changed()
        elif current is self.camera_view:
            self.camera_view.refresh_statuses()
        self.dashboard_view.refresh_fullscreen_data()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._video_timer.stop()
        self._data_timer.stop()
        self.dashboard_view.close_fullscreen()
        self.coordinator.stop()
        super().closeEvent(event)
