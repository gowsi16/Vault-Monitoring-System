"""Reusable KPI stat card and status badge widgets."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class StatCard(QFrame):
    """Dashboard KPI card displaying title, prominent metric, and secondary detail."""

    def __init__(
        self,
        title: str,
        initial_value: str = "0",
        subtitle: str = "",
        accent: str = "#388bfd",
        compact: bool = False,
    ) -> None:
        super().__init__()
        self._compact = compact
        self.setObjectName("Card")
        self.setMinimumHeight(56 if compact else 88)
        layout = QVBoxLayout(self)
        if compact:
            layout.setContentsMargins(10, 5, 10, 5)
            layout.setSpacing(1)
        else:
            layout.setContentsMargins(14, 10, 14, 10)
            layout.setSpacing(2)

        self.title_label = QLabel(title)
        t_sz = "10px" if compact else "11px"
        self.title_label.setStyleSheet(f"color: #8b949e; font-size: {t_sz}; font-weight: 600; text-transform: uppercase;")

        self.value_label = QLabel(initial_value)
        self._val_sz = "18px" if compact else "22px"
        self.value_label.setStyleSheet(f"color: {accent}; font-size: {self._val_sz}; font-weight: 700;")

        self.subtitle_label = QLabel(subtitle)
        s_sz = "10px" if compact else "11px"
        self.subtitle_label.setStyleSheet(f"color: #8b949e; font-size: {s_sz};")
        self.subtitle_label.setWordWrap(True)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)

    def set_data(self, value: str, subtitle: str | None = None, accent: str | None = None) -> None:
        self.value_label.setText(value)
        if accent:
            sz = getattr(self, "_val_sz", "22px")
            self.value_label.setStyleSheet(f"color: {accent}; font-size: {sz}; font-weight: 700;")
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)


def status_pill_style(status_text: str) -> str:
    s = status_text.upper()
    if s in ("CONNECTED", "VERIFIED", "CONFIRMED", "LOCKED"):
        bg, fg = "#122d1e", "#3fb950"
    elif s in ("RECONNECTING", "CONNECTING", "PENDING", "UNCERTAIN", "WARNING", "NEEDS_RECONCILIATION"):
        bg, fg = "#2d220a", "#d29922"
    elif s in ("ERROR", "DISCONNECTED", "CRITICAL", "MISSING_RFID", "UNAUTHORIZED", "MISMATCH"):
        bg, fg = "#331418", "#f85149"
    else:
        bg, fg = "#21262d", "#8b949e"
    return f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; border-radius: 10px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
