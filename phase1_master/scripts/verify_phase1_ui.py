"""Headless Chromium smoke check against an isolated API/database. No camera claims."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

import json
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import uvicorn
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineCore import QWebEnginePage
from vault_monitor.config import AppPaths, RuntimeConfig
from vault_monitor.phase1.runtime import Phase1Runtime
from vault_monitor.phase1.api import create_app


def main():
    app = QApplication([])
    errors = []

    class Page(QWebEnginePage):
        def javaScriptConsoleMessage(self, level, text, line, source):
            if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
                errors.append(f"{line}: {text}")

    with tempfile.TemporaryDirectory(prefix="vault-phase1-ui-") as folder:
        runtime = Phase1Runtime(RuntimeConfig(paths=AppPaths(root=Path(folder))))
        server_socket = socket.socket()
        server_socket.bind(("127.0.0.1", 0))
        port = server_socket.getsockname()[1]
        server_socket.close()
        server = uvicorn.Server(uvicorn.Config(create_app(runtime, auto_start=True, tokens={"admin":"test-admin-"+"x"*32}),
                                              host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic()+15
        while not server.started and time.monotonic()<deadline:
            time.sleep(.05)
        if not server.started:
            raise RuntimeError("Smoke-test API failed to start")
        page = Page()
        results = {}

        def finish(value):
            results.update(json.loads(value))
            app.quit()

        def check_session():
            page.runJavaScript("JSON.stringify({session:document.getElementById('sessionId').textContent, timeline:document.getElementById('timeline').textContent, signedIn:!document.getElementById('workspace').hidden, settings:document.getElementById('settingsJson').value})", finish)

        def start_session():
            with runtime.sessions.lock:
                runtime.sessions._start("UI integration check")
            page.runJavaScript("document.querySelector('[data-page=settings]').click()")
            QTimer.singleShot(1600, check_session)

        def loaded(ok):
            print("Browser load:", ok, flush=True)
            if not ok:
                errors.append("Page failed to load")
                app.quit()
                return
            page.runJavaScript("document.getElementById('token').value='test-admin-"+"x"*32+"'; document.getElementById('loginForm').requestSubmit()")
            QTimer.singleShot(1800, start_session)

        page.loadFinished.connect(loaded)
        page.load(QUrl(f"http://127.0.0.1:{port}/"))
        QTimer.singleShot(45000, app.quit)
        app.exec()
        page.deleteLater()
        app.processEvents()
        server.should_exit = True
        thread.join(timeout=10)
        runtime.stop()
        # 401 from initial anonymous probe is expected browser network output.
        errors = [e for e in errors if "401" not in e and "503" not in e and "favicon" not in e]
        assert results.get("signedIn"), results
        assert results.get("session", "").startswith("VLT-"), results
        assert "Session created" in results.get("timeline", ""), results
        assert "branch_id" in results.get("settings", ""), results
        assert not errors, errors
        print("PASS: Chromium frontend parse/render, login, SSE session/timeline update, settings page")


if __name__ == "__main__":
    main()
