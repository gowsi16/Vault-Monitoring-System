"""VaultGuard AI Main Desktop Window — dark navy theme and streamlined 4-page sidebar navigation."""

from __future__ import annotations

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QCloseEvent, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import (
    APP_NAME,
    APP_ORGANIZATION_SHORT,
    APP_SUBTITLE_UPPER,
    APP_WINDOW_TITLE,
    VaultGuardLogoWidget,
    get_vaultguard_icon,
)
from vault_monitor.ui.dialogs import AboutVaultGuardDialog
from vault_monitor.ui.theme import APP_QSS
from vault_monitor.ui.views.camera_config_view import CameraConfigView
from vault_monitor.ui.views.dashboard_view import DashboardView
from vault_monitor.ui.views.model_view import ModelView
from vault_monitor.ui.views.polygon_roi_view import PolygonROIView
from vault_monitor.ui.views.reports_view import ReportsView
from vault_monitor.ui.views.rules_view import RulesView


class _PageStack(QStackedWidget):
    """Keep hidden configuration pages from widening the live dashboard."""

    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint().expandedTo(page.minimumSize()) if page else super().minimumSizeHint()


class VaultMainWindow(QMainWindow):
    """Primary desktop window hosting Live Monitoring, System Configuration (Cameras, ROI, Models, Rule Engine), and Reports & Analytics."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self.setWindowTitle(APP_WINDOW_TITLE)
        self.setWindowIcon(get_vaultguard_icon())
        self.resize(self.screen().availableGeometry().size() * 0.9)
        self.setStyleSheet(APP_QSS)

        self._build_ui()
        QShortcut("F11", self, activated=self._toggle_fullscreen)
        QShortcut("Escape", self, activated=self._leave_fullscreen)

        self._video_timer = QTimer(self)
        self._video_timer.timeout.connect(self._tick_video)
        self._video_timer.start(self.coordinator.config.preferences.ui_video_refresh_ms)

        self._data_timer = QTimer(self)
        self._data_timer.timeout.connect(self._tick_data)
        self._data_timer.start(self.coordinator.config.preferences.ui_data_refresh_ms)

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def _leave_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()

    @staticmethod
    def _sidebar_section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(
            "color: #60A5FA; font-size: 10px; font-weight: 700; "
            "letter-spacing: 0.9px; padding: 10px 6px 3px 6px;"
        )
        return lbl

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_row = QHBoxLayout(central)
        main_row.setContentsMargins(0, 0, 0, 0)
        main_row.setSpacing(0)

        # Persistent Dark Blue-Grey Sidebar (#111C2E)
        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        sb_lay = QVBoxLayout(self.sidebar)
        sb_lay.setContentsMargins(12, 14, 12, 12)
        sb_lay.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(4, 2, 4, 8)
        brand_row.setSpacing(10)
        brand_logo = VaultGuardLogoWidget(size=36, dark_surface=True)
        brand_text_col = QVBoxLayout()
        brand_text_col.setContentsMargins(0, 0, 0, 0)
        brand_text_col.setSpacing(1)
        brand = QLabel(APP_NAME)
        brand.setStyleSheet("font-size: 17px; font-weight: 800; color: #F8FAFC;")
        sub = QLabel(APP_SUBTITLE_UPPER)
        sub.setWordWrap(True)
        sub.setStyleSheet("font-size: 8.5px; font-weight: 700; color: #60A5FA; letter-spacing: 0.6px;")
        brand_text_col.addWidget(brand)
        brand_text_col.addWidget(sub)
        brand_row.addWidget(brand_logo)
        brand_row.addLayout(brand_text_col, 1)
        sb_lay.addLayout(brand_row)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet("background-color: #2A3F5F;")
        sb_lay.addWidget(divider)

        self.stack = _PageStack()
        self.stack.layout().setSizeConstraint(QLayout.SetNoConstraint)
        self.dashboard_view = DashboardView(self.coordinator)
        self.camera_view = CameraConfigView(self.coordinator)
        self.polygon_view = PolygonROIView(self.coordinator)
        self.model_view = ModelView(
            getattr(self.coordinator, "model_manager", None),
            coordinator=self.coordinator,
        )
        self.rules_view = RulesView(self.coordinator)
        self.reports_view = ReportsView(self.coordinator)

        # Synchronize camera count & edits automatically across views
        self.camera_view.cameras_changed.connect(self._on_cameras_changed)

        for page_widget in (
            self.dashboard_view,  # 0: Live Monitoring (default landing page)
            self.camera_view,     # 1: Camera Configuration
            self.polygon_view,    # 2: ROI Configuration
            self.model_view,      # 3: Model Manager
            self.rules_view,      # 4: Rule Engine
            self.reports_view,    # 5: Reports & Analytics
        ):
            self.stack.addWidget(page_widget)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: dict[str, QPushButton] = {}

        def add_nav_btn(label: str, page_idx: int, checked: bool = False) -> QPushButton:
            btn = QPushButton(label.replace("&", "&&"))
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            self._nav_group.addButton(btn, page_idx)
            if checked:
                btn.setChecked(True)
            btn.clicked.connect(lambda _chk=False, idx=page_idx: self._switch_page(idx))
            sb_lay.addWidget(btn)
            self._nav_buttons[label] = btn
            return btn

        # Final Navigation: MAIN + SYSTEM CONFIGURATION + REPORTS
        sb_lay.addWidget(self._sidebar_section_label("MAIN"))
        add_nav_btn("Live Monitoring", 0, checked=True)

        sb_lay.addWidget(self._sidebar_section_label("SYSTEM CONFIGURATION"))
        add_nav_btn("Camera Configuration", 1)
        add_nav_btn("ROI Configuration", 2)
        add_nav_btn("Model Manager", 3)
        add_nav_btn("Rule Engine", 4)

        sb_lay.addWidget(self._sidebar_section_label("REPORTS"))
        add_nav_btn("Reports & Analytics", 5)

        sb_lay.addStretch()

        about_btn = QPushButton(f"About {APP_NAME}")
        about_btn.setObjectName("NavButton")
        about_btn.clicked.connect(self._show_about)
        sb_lay.addWidget(about_btn)

        org_footer = QLabel(APP_ORGANIZATION_SHORT)
        org_footer.setAlignment(Qt.AlignCenter)
        org_footer.setStyleSheet("color: #94A3B8; font-size: 10px; padding-top: 2px;")
        sb_lay.addWidget(org_footer)

        fullscreen = QPushButton("Full screen (F11)")
        fullscreen.setObjectName("NavButton")
        fullscreen.clicked.connect(self._toggle_fullscreen)
        sb_lay.insertWidget(sb_lay.indexOf(about_btn), fullscreen)
        self.navigation = QScrollArea()
        self.navigation.setFixedWidth(222)
        self.content = QScrollArea()
        for area, widget in ((self.navigation, self.sidebar), (self.content, self.stack)):
            area.setFrameShape(QFrame.NoFrame)
            area.setWidgetResizable(True)
            area.setWidget(widget)
        main_row.addWidget(self.navigation)
        main_row.addWidget(self.content, 1)

        # Explicitly land on Live Monitoring on launch
        self._switch_page(0)

    def _on_cameras_changed(self) -> None:
        self.dashboard_view.rebuild_camera_cards()
        self.polygon_view.refresh_camera_list()

    def _show_about(self) -> None:
        AboutVaultGuardDialog(self.coordinator, parent=self).exec()

    def _switch_page(self, index: int) -> None:
        if 0 <= index < self.stack.count():
            self.stack.setCurrentIndex(index)
            self.stack.updateGeometry()
            self.content.horizontalScrollBar().setValue(0)
            self.content.verticalScrollBar().setValue(0)
            btn = self._nav_group.button(index)
            if btn is not None and not btn.isChecked():
                btn.setChecked(True)
        widget = self.stack.currentWidget()
        if widget is self.camera_view:
            self.camera_view.refresh_statuses()
        elif widget is self.polygon_view:
            self.polygon_view.refresh_camera_list()
        elif widget is self.model_view:
            self.model_view.refresh_pipeline_stages()
            self.model_view.refresh()
        elif widget is self.rules_view:
            self.rules_view.load()
        elif widget is self.reports_view:
            self.reports_view.refresh_data()

    def _tick_video(self) -> None:
        current = self.stack.currentWidget()
        if current is self.dashboard_view:
            self.dashboard_view.refresh_video_frames()
        elif current is self.polygon_view:
            self.polygon_view.refresh_video()
        self.dashboard_view.refresh_fullscreen_video()

    def _tick_data(self) -> None:
        s = self.coordinator.get_settings_dict(include_db_stats=False)
        want_ms = int(s["preferences"]["ui_video_refresh_ms"])
        if self._video_timer.interval() != want_ms:
            self._video_timer.setInterval(want_ms)

        current = self.stack.currentWidget()
        if current is self.dashboard_view:
            self.dashboard_view.refresh_data()
        elif current is self.camera_view:
            self.camera_view.refresh_statuses()
        elif current is self.model_view:
            self.model_view.refresh()
        elif current is self.reports_view:
            self.reports_view.refresh_if_changed()
        self.dashboard_view.refresh_fullscreen_data()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._video_timer.stop()
        self._data_timer.stop()
        self.dashboard_view.close_fullscreen()
        self.model_view.shutdown()
        self.reports_view.close()
        self.coordinator.stop()
        super().closeEvent(event)
