"""Reusable KPI stat card and status badge widgets for VaultGuard AI dark theme."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class StatCard(QFrame):
    """Dashboard KPI card displaying title, prominent metric, and secondary detail."""

    def __init__(
        self,
        title: str,
        initial_value: str = "0",
        subtitle: str = "",
        accent: str = "#3B82F6",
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
        self.title_label.setStyleSheet(
            f"color: #94A3B8; font-size: {t_sz}; font-weight: 700; text-transform: uppercase;"
        )

        self.value_label = QLabel(initial_value)
        self._val_sz = "18px" if compact else "22px"
        self.value_label.setStyleSheet(f"color: {accent}; font-size: {self._val_sz}; font-weight: 700;")

        self.subtitle_label = QLabel(subtitle)
        s_sz = "10px" if compact else "11px"
        self.subtitle_label.setStyleSheet(f"color: #CBD5E1; font-size: {s_sz};")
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
    """Return consistent dark-surface Green / Yellow / Red / Blue / Grey status pill CSS."""
    s = status_text.strip().upper()
    if s in (
        "CONNECTED",
        "CONNECTION SUCCESSFUL",
        "VERIFIED",
        "CONFIRMED",
        "LOCKED",
        "NORMAL",
        "ONLINE",
        "RUNNING",
        "ACTIVE",
        "LOADED",
        "ENABLED",
    ):
        bg, fg = "#132E24", "#4ADE80"
    elif s in (
        "RECONNECTING",
        "CONNECTING",
        "TESTING",
        "LOADING",
        "RECOVERING",
        "PENDING",
        "UNCERTAIN",
        "WARNING",
        "SUSPECTED",
        "SUSPECTED TAMPERING",
        "VALIDATION REQUIRED",
        "NEEDS_RECONCILIATION",
        "INTERRUPTED",
        "VERIFICATION REQUIRED",
    ):
        bg, fg = "#2E2412", "#F59E0B"
    elif s in (
        "ERROR",
        "FAILED",
        "INITIALIZATION FAILED",
        "CONNECTION FAILED",
        "TAMPERING CONFIRMED",
        "CAMERA DISCONNECTED",
        "DISCONNECTED",
        "CRITICAL",
        "MISSING_RFID",
        "UNAUTHORIZED",
        "MISMATCH",
        "ALERT",
    ):
        bg, fg = "#33171D", "#F87171"
    elif s in ("NOT LOADED", "INFO", "READY", "INITIALIZING", "STOPPING"):
        bg, fg = "#172A46", "#60A5FA"
    else:
        bg, fg = "#1E293B", "#94A3B8"
    return (
        f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; "
        f"border-radius: 10px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
    )
