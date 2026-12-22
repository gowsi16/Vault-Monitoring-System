"""Main entry point for the AI-Based Vault Room Access Monitoring & Security Surveillance System."""

from __future__ import annotations

import argparse
import logging
import sys
import threading

import uvicorn

from vault_monitor.api.app import create_app
from vault_monitor.config import RuntimeConfig
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator


def _configure_logging(log_file_dir) -> None:
    log_file_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file_dir / "vault_monitor.log", encoding="utf-8"),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-Based Vault Room Monitoring Application")
    parser.add_argument("--headless", action="store_true", help="Run FastAPI backend only without desktop UI")
    parser.add_argument("--host", default="127.0.0.1", help="FastAPI host address")
    parser.add_argument("--port", type=int, default=8765, help="FastAPI port")
    args = parser.parse_args()

    cfg = RuntimeConfig(api_host=args.host, api_port=args.port, require_manual_session=True)
    _configure_logging(cfg.paths.logs_dir)

    coordinator = VaultSystemCoordinator(config=cfg)
    coordinator.enable_cross_camera_identity()
    from vault_monitor.model_manager.manager import ModelManager
    coordinator.model_manager = ModelManager(coordinator)

    if args.headless:
        app = create_app(coordinator=coordinator, auto_start_workers=True)
        try:
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        finally:
            coordinator.model_manager.close()
        return 0

    # Desktop mode: run FastAPI in background daemon thread + PySide6 UI on main thread
    coordinator.start()
    app = create_app(coordinator=coordinator, auto_start_workers=False)

    uv_config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    uv_server = uvicorn.Server(uv_config)
    api_thread = threading.Thread(target=uv_server.run, name="FastAPIServer", daemon=True)
    api_thread.start()

    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.branding import (
        APP_NAME,
        APP_ORGANIZATION,
        APP_WINDOW_TITLE,
        get_vaultguard_icon,
    )
    from vault_monitor.ui.dialogs import VaultGuardSplashScreen
    from vault_monitor.ui.main_window import VaultMainWindow

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName(APP_NAME)
    qt_app.setApplicationDisplayName(APP_WINDOW_TITLE)
    qt_app.setOrganizationName(APP_ORGANIZATION)
    qt_app.setWindowIcon(get_vaultguard_icon())

    splash = VaultGuardSplashScreen("Loading AI detection, tracking & security console...")
    splash.show()
    qt_app.processEvents()

    window = VaultMainWindow(coordinator=coordinator)
    window.showFullScreen()
    splash.close()
    splash.deleteLater()
    exit_code = qt_app.exec()

    uv_server.should_exit = True
    coordinator.stop()
    coordinator.model_manager.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
