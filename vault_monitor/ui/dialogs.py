"""VaultGuard AI branded dialogs: Splash Screen, About, Security Alert & Tamper Monitor, and Login UI."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.config import get_hardware_summary
from vault_monitor.models.schemas import ConnectionStatus, SettingsUpdate
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import (
    APP_DEVELOPED_BY,
    APP_FULL_TITLE,
    APP_NAME,
    APP_ORGANIZATION,
    APP_SUBTITLE,
    APP_SUBTITLE_UPPER,
    APP_VERSION,
    VaultGuardLogoWidget,
    get_vaultguard_icon,
)
from vault_monitor.ui.theme import APP_QSS
from vault_monitor.ui.widgets.stat_card import status_pill_style


class VaultGuardSplashScreen(QFrame):
    """Frameless branded loading screen displayed during application startup."""

    def __init__(self, status_text: str = "Initializing AI surveillance & security modules...") -> None:
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setFixedSize(460, 260)
        self.setStyleSheet(
            """
            QFrame {
                background-color: #17243A;
                border: 2px solid #3B82F6;
                border-radius: 12px;
                color: #FFFFFF;
            }
            QLabel {
                background: transparent;
            }
            """
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 22)
        lay.setSpacing(10)
        lay.setAlignment(Qt.AlignCenter)

        logo = VaultGuardLogoWidget(size=68, dark_surface=True)
        lay.addWidget(logo, 0, Qt.AlignCenter)

        title = QLabel(APP_NAME)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 24px; font-weight: 800; color: #FFFFFF; letter-spacing: 0.5px;")
        lay.addWidget(title)

        sub = QLabel(APP_SUBTITLE_UPPER)
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("font-size: 10px; font-weight: 700; color: #93C5FD; letter-spacing: 1.4px;")
        lay.addWidget(sub)

        self.status_lbl = QLabel(status_text)
        self.status_lbl.setAlignment(Qt.AlignCenter)
        self.status_lbl.setStyleSheet("font-size: 12px; color: #CBD5E1; margin-top: 8px;")
        lay.addWidget(self.status_lbl)

        org = QLabel(APP_DEVELOPED_BY)
        org.setAlignment(Qt.AlignCenter)
        org.setStyleSheet("font-size: 11px; color: #94A3B8; margin-top: 6px;")
        lay.addWidget(org)

    def set_status(self, message: str) -> None:
        self.status_lbl.setText(message)


class AboutVaultGuardDialog(QDialog):
    """Application About dialog displaying VaultGuard AI identity, organization, and runtime specs."""

    def __init__(self, coordinator: VaultSystemCoordinator | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setWindowIcon(get_vaultguard_icon())
        self.setMinimumWidth(500)
        self.setStyleSheet(APP_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 18)
        root.setSpacing(14)

        hero = QFrame()
        hero.setObjectName("BrandBanner")
        h_lay = QHBoxLayout(hero)
        h_lay.setContentsMargins(18, 16, 18, 16)
        h_lay.setSpacing(16)
        h_lay.addWidget(VaultGuardLogoWidget(size=64, dark_surface=True))

        t_col = QVBoxLayout()
        t_col.setSpacing(3)
        name_lbl = QLabel(APP_NAME)
        name_lbl.setStyleSheet("font-size: 21px; font-weight: 800; color: #FFFFFF;")
        sub_lbl = QLabel(APP_SUBTITLE)
        sub_lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #93C5FD;")
        ver_lbl = QLabel(f"Platform Release v{APP_VERSION}")
        ver_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        t_col.addWidget(name_lbl)
        t_col.addWidget(sub_lbl)
        t_col.addWidget(ver_lbl)
        h_lay.addLayout(t_col, 1)
        root.addWidget(hero)

        info_card = QFrame()
        info_card.setObjectName("Card")
        i_lay = QVBoxLayout(info_card)
        i_lay.setContentsMargins(16, 14, 16, 14)
        i_lay.setSpacing(8)

        org_lbl = QLabel(APP_FULL_TITLE)
        org_lbl.setStyleSheet("font-weight: 700; font-size: 14px; color: #F8FAFC;")
        dev_lbl = QLabel(APP_DEVELOPED_BY)
        dev_lbl.setStyleSheet("font-weight: 600; font-size: 13px; color: #60A5FA;")

        hw = get_hardware_summary()
        engine_lines = [
            f"Organization: {APP_ORGANIZATION}",
            f"Compute Runtime: PyTorch {hw['torch_version']} ({hw['active_default_device']})",
            f"GPU Acceleration: {hw['gpu_name'] or 'CPU Mode'}",
        ]
        if coordinator is not None:
            s = coordinator.get_settings_dict(include_db_stats=False)
            engine_lines.append(f"Active AI Engine: {s['active_model']} ({s['active_device']})")
            engine_lines.append(f"Tracking Engine: {s['ai']['tracker_type']} | OSNet Re-ID Enabled")

        spec_lbl = QLabel("\n".join(engine_lines))
        spec_lbl.setWordWrap(True)
        spec_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px; line-height: 1.5;")

        i_lay.addWidget(org_lbl)
        i_lay.addWidget(dev_lbl)
        i_lay.addWidget(spec_lbl)
        root.addWidget(info_card)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setObjectName("PrimaryButton")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)


class AlertManagementDialog(QDialog):
    """Unified Security Alert Management & Camera Tampering / Health Monitor using live backend data."""

    def __init__(self, coordinator: VaultSystemCoordinator, parent: QWidget | None = None, mode: str = "alerts") -> None:
        super().__init__(parent)
        self.coordinator = coordinator
        self.mode = mode
        if mode == "tampering":
            self.setWindowTitle(f"{APP_NAME} — Camera Tampering Monitor")
        else:
            self.setWindowTitle(f"{APP_NAME} — Alert Management")
        self.setWindowIcon(get_vaultguard_icon())
        self.resize(920, 560)
        self.setStyleSheet(APP_QSS)
        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Branded Banner
        banner = QFrame()
        banner.setObjectName("BrandBanner")
        b_lay = QHBoxLayout(banner)
        b_lay.setContentsMargins(14, 10, 14, 10)
        b_lay.setSpacing(12)
        b_lay.addWidget(VaultGuardLogoWidget(size=32, dark_surface=True))
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        hdr_title = (
            f"{APP_NAME} — Camera Tampering & Feed Health Monitor"
            if self.mode == "tampering"
            else f"{APP_NAME} — Security Alert Management"
        )
        t_lbl = QLabel(hdr_title)
        t_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #FFFFFF;")
        s_lbl = QLabel(f"{APP_SUBTITLE} | Live Feed Health, Tamper Signals & Security Alerts")
        s_lbl.setStyleSheet("font-size: 11px; color: #93C5FD;")
        title_col.addWidget(t_lbl)
        title_col.addWidget(s_lbl)
        b_lay.addLayout(title_col, 1)
        root.addWidget(banner)

        # Camera Health & Tampering Status Cards
        cam_card = QFrame()
        cam_card.setObjectName("Card")
        c_lay = QHBoxLayout(cam_card)
        c_lay.setContentsMargins(14, 10, 14, 10)
        c_lay.setSpacing(16)
        self.cam1_health_lbl = QLabel("Camera 1: Checking...")
        self.cam2_health_lbl = QLabel("Camera 2: Checking...")
        self.tamper_summary_lbl = QLabel("Tampering Status: Checking...")
        c_lay.addWidget(self.cam1_health_lbl)
        c_lay.addWidget(self.cam2_health_lbl)
        c_lay.addStretch()
        c_lay.addWidget(self.tamper_summary_lbl)
        root.addWidget(cam_card)

        # Alerts Table
        table_card = QFrame()
        table_card.setObjectName("Card")
        t_lay = QVBoxLayout(table_card)
        t_lay.setContentsMargins(12, 10, 12, 10)
        t_lay.setSpacing(8)

        hdr = QHBoxLayout()
        self.alert_count_lbl = QLabel("Security Alerts (0)")
        self.alert_count_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #F8FAFC;")
        btn_refresh = QPushButton("Refresh")
        btn_refresh.setObjectName("PrimaryButton")
        btn_refresh.clicked.connect(self.refresh_data)
        btn_ack = QPushButton("Acknowledge Selected")
        btn_ack.setObjectName("SuccessButton")
        btn_ack.clicked.connect(self._ack_selected)
        hdr.addWidget(self.alert_count_lbl)
        hdr.addStretch()
        hdr.addWidget(btn_refresh)
        hdr.addWidget(btn_ack)
        t_lay.addLayout(hdr)

        self.alerts_table = QTableWidget(0, 6)
        self.alerts_table.setHorizontalHeaderLabels(
            ["Time", "Severity", "Category", "Camera", "Title & Details", "State"]
        )
        self.alerts_table.setAlternatingRowColors(True)
        self.alerts_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.alerts_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.alerts_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.Stretch)
        hh.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        t_lay.addWidget(self.alerts_table, 1)
        root.addWidget(table_card, 1)

    @staticmethod
    def _camera_pill(cam_num: int, cam: Any) -> tuple[str, str]:
        if cam is None or cam.connection_status == ConnectionStatus.UNCONFIGURED:
            return f"Cam {cam_num}: Unconfigured", status_pill_style("UNCONFIGURED")
        st = cam.connection_status
        if st == ConnectionStatus.CONNECTED:
            return f"Cam {cam_num}: Online ({cam.actual_fps:.1f} FPS)", status_pill_style("CONNECTED")
        if st in (ConnectionStatus.CONNECTING, ConnectionStatus.RECONNECTING):
            return f"Cam {cam_num}: Signal Warning ({st.value})", status_pill_style("WARNING")
        if st == ConnectionStatus.DISCONNECTED:
            return f"Cam {cam_num}: Disabled / Offline", status_pill_style("DISCONNECTED")
        return f"Cam {cam_num}: Tamper / Signal Loss", status_pill_style("ERROR")

    def refresh_data(self) -> None:
        cams = {c.id: c for c in self.coordinator.camera_manager.get_all_camera_statuses()}
        t1, s1 = self._camera_pill(1, cams.get(1))
        t2, s2 = self._camera_pill(2, cams.get(2))
        self.cam1_health_lbl.setText(t1)
        self.cam1_health_lbl.setStyleSheet(s1)
        self.cam2_health_lbl.setText(t2)
        self.cam2_health_lbl.setStyleSheet(s2)

        has_error = any(
            c.connection_status == ConnectionStatus.ERROR for c in cams.values()
        )
        has_warn = any(
            c.connection_status in (ConnectionStatus.RECONNECTING, ConnectionStatus.CONNECTING)
            for c in cams.values()
        )
        if has_error:
            self.tamper_summary_lbl.setText("Camera Tampering / Signal Alert")
            self.tamper_summary_lbl.setStyleSheet(status_pill_style("CRITICAL"))
        elif has_warn:
            self.tamper_summary_lbl.setText("Camera Signal Warning")
            self.tamper_summary_lbl.setStyleSheet(status_pill_style("WARNING"))
        elif any(c.connection_status == ConnectionStatus.CONNECTED for c in cams.values()):
            self.tamper_summary_lbl.setText("Camera Integrity: Normal")
            self.tamper_summary_lbl.setStyleSheet(status_pill_style("CONNECTED"))
        else:
            self.tamper_summary_lbl.setText("Camera Integrity: Standby")
            self.tamper_summary_lbl.setStyleSheet(status_pill_style("UNCONFIGURED"))

        occ = self.coordinator.occupancy_engine.get_summary()
        disp_run_id = occ.get("display_run_id")
        alerts = self.coordinator.alert_manager.list_alerts(run_id=disp_run_id, limit=200)
        unack = sum(1 for a in alerts if not a.acknowledged)
        self.alert_count_lbl.setText(f"Security Alerts ({len(alerts)} total | {unack} unacknowledged)")

        self.alerts_table.setRowCount(len(alerts))
        for r, al in enumerate(alerts):
            vals = [
                al.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                al.severity.value,
                al.category.value,
                f"Cam {al.camera_id}" if al.camera_id else "System",
                f"{al.title} — {al.message}",
                "Acknowledged" if al.acknowledged else "Active",
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.UserRole, al.id)
                if c == 1:
                    if al.severity.value == "CRITICAL":
                        item.setForeground(QColor("#DC2626"))
                    elif al.severity.value in ("WARNING", "UNCERTAIN"):
                        item.setForeground(QColor("#D97706"))
                    else:
                        item.setForeground(QColor("#16A34A"))
                elif c == 5:
                    item.setForeground(QColor("#64748B") if al.acknowledged else QColor("#DC2626"))
                self.alerts_table.setItem(r, c, item)

    def _ack_selected(self) -> None:
        row = self.alerts_table.currentRow()
        if row < 0:
            return
        item = self.alerts_table.item(row, 0)
        if not item:
            return
        aid = item.data(Qt.UserRole)
        if aid:
            self.coordinator.alert_manager.acknowledge(int(aid))
            self.refresh_data()


class VaultGuardLoginDialog(QDialog):
    """Branded VaultGuard AI operator login dialog (preserving auth flexibility)."""

    def __init__(self, on_authenticate=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._on_authenticate = on_authenticate
        self.setWindowTitle(f"{APP_NAME} — Operator Sign In")
        self.setWindowIcon(get_vaultguard_icon())
        self.setFixedWidth(420)
        self.setStyleSheet(APP_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 22, 22, 18)
        root.setSpacing(14)

        hero = QFrame()
        hero.setObjectName("BrandBanner")
        h_lay = QVBoxLayout(hero)
        h_lay.setContentsMargins(16, 16, 16, 14)
        h_lay.setSpacing(6)
        h_lay.setAlignment(Qt.AlignCenter)
        h_lay.addWidget(VaultGuardLogoWidget(size=52, dark_surface=True), 0, Qt.AlignCenter)
        name_lbl = QLabel(APP_NAME)
        name_lbl.setAlignment(Qt.AlignCenter)
        name_lbl.setStyleSheet("font-size: 20px; font-weight: 800; color: #FFFFFF;")
        sub_lbl = QLabel(APP_SUBTITLE)
        sub_lbl.setAlignment(Qt.AlignCenter)
        sub_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #93C5FD;")
        h_lay.addWidget(name_lbl)
        h_lay.addWidget(sub_lbl)
        root.addWidget(hero)

        form_card = QFrame()
        form_card.setObjectName("Card")
        f_lay = QVBoxLayout(form_card)
        f_lay.setContentsMargins(16, 14, 16, 14)
        f_lay.setSpacing(10)
        form = QFormLayout()
        self.username_edit = QLineEdit()
        self.username_edit.setPlaceholderText("Enter operator username")
        self.password_edit = QLineEdit()
        self.password_edit.setEchoMode(QLineEdit.Password)
        self.password_edit.setPlaceholderText("Enter password")
        form.addRow("Username:", self.username_edit)
        form.addRow("Password:", self.password_edit)
        f_lay.addLayout(form)

        self.error_lbl = QLabel("")
        self.error_lbl.setStyleSheet("color: #F87171; font-size: 11px;")
        self.error_lbl.hide()
        f_lay.addWidget(self.error_lbl)

        self.login_btn = QPushButton("Login to VaultGuard AI")
        self.login_btn.setObjectName("PrimaryButton")
        self.login_btn.setMinimumHeight(36)
        self.login_btn.clicked.connect(self._submit)
        f_lay.addWidget(self.login_btn)
        root.addWidget(form_card)

        org_lbl = QLabel(APP_ORGANIZATION)
        org_lbl.setAlignment(Qt.AlignCenter)
        org_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")
        root.addWidget(org_lbl)

    def _submit(self) -> None:
        user = self.username_edit.text().strip()
        pwd = self.password_edit.text()
        if self._on_authenticate is not None:
            ok, msg = self._on_authenticate(user, pwd)
            if not ok:
                self.error_lbl.setText(msg or "Invalid credentials")
                self.error_lbl.show()
                return
        self.accept()


class SecurityOverviewDialog(QDialog):
    """Real-time Security Overview consolidating occupancy, camera integrity, rule policies, and alerts."""

    def __init__(
        self,
        coordinator: VaultSystemCoordinator,
        parent: QWidget | None = None,
        on_open_rules=None,
        on_open_alerts=None,
    ) -> None:
        super().__init__(parent)
        self.coordinator = coordinator
        self._on_open_rules = on_open_rules
        self._on_open_alerts = on_open_alerts
        self.setWindowTitle(f"{APP_NAME} — Security Overview")
        self.setWindowIcon(get_vaultguard_icon())
        self.resize(700, 460)
        self.setStyleSheet(APP_QSS)
        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        banner = QFrame()
        banner.setObjectName("BrandBanner")
        b_lay = QHBoxLayout(banner)
        b_lay.setContentsMargins(14, 10, 14, 10)
        b_lay.setSpacing(12)
        b_lay.addWidget(VaultGuardLogoWidget(size=34, dark_surface=True))
        col = QVBoxLayout()
        col.setSpacing(1)
        t_lbl = QLabel(f"{APP_NAME} — Security Overview")
        t_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #FFFFFF;")
        s_lbl = QLabel(f"{APP_SUBTITLE} | Live Vault Posture, Rule Policies & Feed Health")
        s_lbl.setStyleSheet("font-size: 11px; color: #93C5FD;")
        col.addWidget(t_lbl)
        col.addWidget(s_lbl)
        b_lay.addLayout(col, 1)
        root.addWidget(banner)

        status_card = QFrame()
        status_card.setObjectName("Card")
        s_lay = QVBoxLayout(status_card)
        s_lay.setContentsMargins(16, 12, 16, 12)
        s_lay.setSpacing(8)
        hdr = QLabel("Live Security Posture")
        hdr.setStyleSheet("font-weight: 700; font-size: 13px; color: #17243A;")
        self.posture_lbl = QLabel("")
        self.posture_lbl.setWordWrap(True)
        self.posture_lbl.setStyleSheet("color: #1E293B; font-size: 12px; line-height: 1.5;")
        s_lay.addWidget(hdr)
        s_lay.addWidget(self.posture_lbl)
        root.addWidget(status_card)

        policy_card = QFrame()
        policy_card.setObjectName("Card")
        p_lay = QVBoxLayout(policy_card)
        p_lay.setContentsMargins(16, 12, 16, 12)
        p_lay.setSpacing(8)
        phdr = QLabel("Active Security Policies (Rule Engine & Tamper Watchdog)")
        phdr.setStyleSheet("font-weight: 700; font-size: 13px; color: #17243A;")
        self.policy_lbl = QLabel("")
        self.policy_lbl.setWordWrap(True)
        self.policy_lbl.setStyleSheet("color: #475569; font-size: 12px; line-height: 1.5;")
        p_lay.addWidget(phdr)
        p_lay.addWidget(self.policy_lbl)
        root.addWidget(policy_card)

        btn_row = QHBoxLayout()
        btn_rules = QPushButton("Rule Engine Configuration")
        btn_alerts = QPushButton("Alert Management")
        btn_alerts.setObjectName("PrimaryButton")
        btn_close = QPushButton("Close")
        if self._on_open_rules is not None:
            btn_rules.clicked.connect(lambda: (self.accept(), self._on_open_rules()))
        else:
            btn_rules.setEnabled(False)
        if self._on_open_alerts is not None:
            btn_alerts.clicked.connect(lambda: (self.accept(), self._on_open_alerts()))
        else:
            btn_alerts.setEnabled(False)
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_rules)
        btn_row.addWidget(btn_alerts)
        btn_row.addStretch()
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

    def refresh_data(self) -> None:
        occ = self.coordinator.occupancy_engine.get_summary()
        cams = {c.id: c for c in self.coordinator.camera_manager.get_all_camera_statuses()}
        c1 = cams.get(1)
        c2 = cams.get(2)
        disp_run_id = occ.get("display_run_id")
        unack = self.coordinator.alert_manager.list_alerts(acknowledged=False, run_id=disp_run_id, limit=100)
        self.posture_lbl.setText(
            f"Inside Vault Occupancy: {occ.get('people_currently_inside', 0)}  |  "
            f"Outside Live Count: {occ.get('outside_waiting_count', 0)}\n"
            f"Camera 1 (Outside): {c1.connection_status.value if c1 else 'unconfigured'}  |  "
            f"Camera 2 (Inside): {c2.connection_status.value if c2 else 'unconfigured'}\n"
            f"Unacknowledged Security Alerts: {len(unack)}"
        )
        rules = self.coordinator.rule_engine.settings
        al_cfg = self.coordinator.config.alerts
        self.policy_lbl.setText(
            f"Maximum Occupancy Limit: {rules.maximum_occupancy or 'Disabled'}  |  "
            f"Crowd Threshold: {rules.crowd_threshold} persons ({rules.crowd_duration_seconds:.0f}s)\n"
            f"Excessive Dwell Alert: {rules.excessive_dwell_seconds:.0f}s  |  "
            f"Unknown Exit Alert: {'Enabled' if rules.unknown_exit_enabled else 'Disabled'}\n"
            f"Camera Tamper / Disconnect Watchdog: {'Enabled' if rules.camera_offline_enabled else 'Disabled'} "
            f"(Grace: {al_cfg.camera_disconnect_grace_seconds:.1f}s)"
        )


class TamperingConfigDialog(QDialog):
    """Camera Tampering, Signal Loss & Watchdog configuration persisted via RuleEngine and coordinator settings."""

    def __init__(
        self,
        coordinator: VaultSystemCoordinator,
        parent: QWidget | None = None,
        on_open_system_settings=None,
    ) -> None:
        super().__init__(parent)
        self.coordinator = coordinator
        self._on_open_system_settings = on_open_system_settings
        self.setWindowTitle(f"{APP_NAME} — Tampering Configuration")
        self.setWindowIcon(get_vaultguard_icon())
        self.setMinimumWidth(520)
        self.setStyleSheet(APP_QSS)
        self._build_ui()
        self.load()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        banner = QFrame()
        banner.setObjectName("BrandBanner")
        b_lay = QHBoxLayout(banner)
        b_lay.setContentsMargins(14, 10, 14, 10)
        b_lay.setSpacing(12)
        b_lay.addWidget(VaultGuardLogoWidget(size=32, dark_surface=True))
        col = QVBoxLayout()
        col.setSpacing(1)
        t_lbl = QLabel(f"{APP_NAME} — Tampering Configuration")
        t_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #FFFFFF;")
        s_lbl = QLabel(f"{APP_SUBTITLE} | Camera Feed Integrity & Disconnect Watchdogs")
        s_lbl.setStyleSheet("font-size: 11px; color: #93C5FD;")
        col.addWidget(t_lbl)
        col.addWidget(s_lbl)
        b_lay.addLayout(col, 1)
        root.addWidget(banner)

        card = QFrame()
        card.setObjectName("Card")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(16, 14, 16, 14)
        c_lay.setSpacing(10)

        form = QFormLayout()
        self.cam_offline_rule_chk = QCheckBox("Enable Camera Offline / Tamper Policy (Rule Engine)")
        self.cam_events_chk = QCheckBox("Generate Alerts on Camera Disconnect / Signal Loss")
        self.incomp_chk = QCheckBox("Alert on Tracking Interruption / Incomplete Session")
        self.grace_spin = QDoubleSpinBox()
        self.grace_spin.setRange(1.0, 60.0)
        self.grace_spin.setSuffix(" sec")
        self.interruption_spin = QDoubleSpinBox()
        self.interruption_spin.setRange(1.0, 120.0)
        self.interruption_spin.setSuffix(" sec")

        form.addRow("", self.cam_offline_rule_chk)
        form.addRow("", self.cam_events_chk)
        form.addRow("", self.incomp_chk)
        form.addRow("Camera Disconnect Grace Period:", self.grace_spin)
        form.addRow("Track Interruption Timeout:", self.interruption_spin)
        c_lay.addLayout(form)
        root.addWidget(card)

        btn_row = QHBoxLayout()
        if self._on_open_system_settings is not None:
            btn_sys = QPushButton("Open System Settings")
            btn_sys.clicked.connect(lambda: (self.accept(), self._on_open_system_settings()))
            btn_row.addWidget(btn_sys)
        btn_row.addStretch()
        self.save_btn = QPushButton("Save Tampering Settings")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.clicked.connect(self.save)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.save_btn)
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

    def load(self) -> None:
        rules = self.coordinator.rule_engine.settings
        al = self.coordinator.config.alerts
        self.cam_offline_rule_chk.setChecked(bool(rules.camera_offline_enabled))
        self.cam_events_chk.setChecked(bool(al.alert_on_camera_events))
        self.incomp_chk.setChecked(bool(al.alert_on_incomplete_session))
        self.grace_spin.setValue(float(al.camera_disconnect_grace_seconds))
        self.interruption_spin.setValue(float(al.tracking_interruption_seconds))

    def save(self) -> None:
        self.coordinator.rule_engine.save({"camera_offline_enabled": self.cam_offline_rule_chk.isChecked()})
        self.coordinator.update_settings(
            SettingsUpdate(
                alert_on_camera_events=self.cam_events_chk.isChecked(),
                alert_on_incomplete_session=self.incomp_chk.isChecked(),
                camera_disconnect_grace_seconds=self.grace_spin.value(),
                tracking_interruption_seconds=self.interruption_spin.value(),
            )
        )
        self.accept()
