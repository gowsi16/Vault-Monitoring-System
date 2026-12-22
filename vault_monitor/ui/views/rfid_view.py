"""Page 5: Optional RFID Integration placeholder — Coming Soon."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import APP_NAME, APP_SUBTITLE


class RFIDView(QWidget):
    """Placeholder page preserving navigation & modular readiness for future RFID hardware phase."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(40, 40, 40, 40)
        root.setAlignment(Qt.AlignCenter)

        card = QFrame()
        card.setObjectName("Card")
        card.setMaximumWidth(620)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(36, 36, 36, 36)
        lay.setSpacing(12)
        lay.setAlignment(Qt.AlignCenter)

        title = QLabel(f"{APP_NAME} — RFID Integration (Coming Soon)")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 20px; font-weight: 700; color: #17243A;")

        subtitle = QLabel(
            f"{APP_SUBTITLE} — Optional Hardware Access Verification.\n"
            "Core camera monitoring, polygon arrival detection, directional line crossing, "
            "snapshot capture, and session stay-duration tracking operate independently."
        )
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #64748B; font-size: 13px; line-height: 1.4;")

        lay.addWidget(title)
        lay.addWidget(subtitle)
        root.addWidget(card)

    def refresh_data(self) -> None:
        return
