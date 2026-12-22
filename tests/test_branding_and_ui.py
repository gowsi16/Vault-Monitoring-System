"""Tests covering VaultGuard AI branding, dark navy theme, simplified sidebar navigation, dialogs & exports."""

from __future__ import annotations

from pathlib import Path

from vault_monitor.config import RuntimeConfig
from vault_monitor.events.export_utils import records_to_excel_xml_bytes
from vault_monitor.models.schemas import AlertCategory, AlertSeverity, ConnectionStatus
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator


def _make_coord(tmp_path: Path) -> VaultSystemCoordinator:
    cfg = RuntimeConfig()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    return VaultSystemCoordinator(config=cfg)


def test_branding_constants_logo_and_theme_colors() -> None:
    from PySide6.QtWidgets import QApplication

    from vault_monitor.ui.branding import (
        APP_FULL_TITLE,
        APP_NAME,
        APP_ORGANIZATION,
        APP_SHORT_NAME,
        APP_SUBTITLE,
        VaultGuardLogoWidget,
        get_vaultguard_icon,
        render_vaultguard_pixmap,
    )
    from vault_monitor.ui.theme import APP_QSS, THEME_COLORS

    qt_app = QApplication.instance() or QApplication([])
    _ = qt_app

    assert APP_NAME == "VaultGuard AI"
    assert APP_SHORT_NAME == "VaultGuard"
    assert APP_SUBTITLE == "Intelligent Vault Security System"
    assert APP_ORGANIZATION == "Embsys Intelligence Private Limited"
    assert APP_FULL_TITLE == "VaultGuard AI – Intelligent Vault Security System"

    # SVG logo asset exists and contains shield/vault vector geometry & brand colors
    svg_path = Path(__file__).resolve().parents[1] / "vault_monitor" / "ui" / "assets" / "vaultguard_logo.svg"
    assert svg_path.is_file()
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "shieldBg" in svg_text
    assert "#17243A" in svg_text
    assert "#3B82F6" in svg_text

    for sz in (16, 32, 64, 128):
        pix_dark = render_vaultguard_pixmap(size=sz, dark_surface=True)
        assert not pix_dark.isNull() and pix_dark.width() == sz and pix_dark.height() == sz

    icon = get_vaultguard_icon()
    assert not icon.isNull()
    assert not icon.pixmap(32, 32).isNull()

    widget = VaultGuardLogoWidget(size=44, dark_surface=True)
    assert not widget.grab().isNull()
    widget.close()

    # Dark navy + blue accent theme tokens
    assert THEME_COLORS["primary_bg"] == "#0B1220"
    assert THEME_COLORS["secondary_bg"] == "#111C2E"
    assert THEME_COLORS["card_bg"] == "#17243A"
    assert THEME_COLORS["accent_blue"] == "#3B82F6"
    assert THEME_COLORS["text"] == "#F8FAFC"
    for hex_code in ("#0B1220", "#111C2E", "#17243A", "#3B82F6", "#F8FAFC"):
        assert hex_code in APP_QSS


def test_mainwindow_dashboard_and_dialogs_branding(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication, QLabel

    from vault_monitor.ui.branding import VaultGuardLogoWidget
    from vault_monitor.ui.dialogs import (
        AboutVaultGuardDialog,
        AlertManagementDialog,
        VaultGuardLoginDialog,
        VaultGuardSplashScreen,
    )
    from vault_monitor.ui.main_window import VaultMainWindow

    qt_app = QApplication.instance() or QApplication([])
    coord = _make_coord(tmp_path)
    win = VaultMainWindow(coord)
    win.resize(1366, 860)
    win.show()
    qt_app.processEvents()

    try:
        assert "VaultGuard AI" in win.windowTitle()
        assert "Intelligent Vault Security System" in win.windowTitle()
        assert not win.windowIcon().isNull()

        # Final sidebar sections and 6 required pages with Live Monitoring default
        sidebar_texts = [lbl.text() for lbl in win.sidebar.findChildren(QLabel)]
        assert "VaultGuard AI" in sidebar_texts
        assert "INTELLIGENT VAULT SECURITY SYSTEM" in sidebar_texts
        assert "MAIN" in sidebar_texts
        assert "SYSTEM CONFIGURATION" in sidebar_texts
        assert "REPORTS" in sidebar_texts
        assert list(win._nav_buttons.keys()) == [
            "Live Monitoring",
            "Camera Configuration",
            "ROI Configuration",
            "Model Manager",
            "Rule Engine",
            "Reports & Analytics",
        ]
        assert win.stack.count() == 6
        assert win.stack.currentWidget() is win.dashboard_view

        win._tick_data()
        assert not hasattr(win, "sys_badge")
        assert len(win.findChildren(VaultGuardLogoWidget)) == 1

        # Live Monitoring header & live status / tamper pills (no duplicate logo/brand title)
        dash = win.dashboard_view
        assert dash.welcome_title_lbl.text() == "Live Monitoring"
        assert dash.welcome_sub_lbl.text() == "Intelligent Vault Security Monitoring"

        h1 = coord.camera_manager._handlers[1]
        h2 = coord.camera_manager._handlers[2]
        with h1._lock:
            h1._status = ConnectionStatus.CONNECTED
            h1._actual_fps = 14.8
        with h2._lock:
            h2._status = ConnectionStatus.ERROR
            h2._last_error = "Signal Lost"

        alert = coord.alert_manager.emit_alert(
            category=AlertCategory.CAMERA_DISCONNECTED,
            severity=AlertSeverity.CRITICAL,
            title="Camera 2 Signal Lost",
            message="Video feed interrupted",
            camera_id=2,
        )
        assert alert is not None

        dash.refresh_data()
        dash.refresh_video_frames()
        qt_app.processEvents()

        assert not hasattr(dash, "dash_cam_summary_pill")
        assert not hasattr(dash, "dash_tamper_pill")
        assert not hasattr(dash, "dash_alerts_pill")
        assert "Normal" in dash.cam1_tamper_lbl.text()
        assert "Camera Disconnected" in dash.cam2_tamper_lbl.text()

        # About, Splash, and Login dialogs preserve VaultGuard AI branding
        about_dlg = AboutVaultGuardDialog(coord, parent=win)
        joined = "\n".join(lbl.text() for lbl in about_dlg.findChildren(QLabel))
        assert "VaultGuard AI" in joined
        assert "Embsys Intelligence Private Limited" in joined
        about_dlg.close()

        splash = VaultGuardSplashScreen()
        splash.set_status("Loading YOLO11n-Seg...")
        splash_texts = "\n".join(lbl.text() for lbl in splash.findChildren(QLabel))
        assert "VaultGuard AI" in splash_texts
        assert "Loading YOLO11n-Seg..." in splash_texts
        splash.close()

        login_dlg = VaultGuardLoginDialog()
        login_texts = "\n".join(lbl.text() for lbl in login_dlg.findChildren(QLabel))
        assert "VaultGuard AI" in login_texts
        assert "Embsys Intelligence Private Limited" in login_texts
        login_dlg.close()
    finally:
        win.close()
        qt_app.processEvents()


def test_excel_export_branding_metadata() -> None:
    xml_bytes = records_to_excel_xml_bytes([{"Person": "Person 1", "Status": "Inside"}])
    xml_str = xml_bytes.decode("utf-8")
    assert "<Title>VaultGuard AI — Intelligent Vault Security System Report</Title>" in xml_str
    assert "<Author>VaultGuard AI</Author>" in xml_str
    assert "<Company>Embsys Intelligence Private Limited</Company>" in xml_str
