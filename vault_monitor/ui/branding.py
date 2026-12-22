"""Centralized VaultGuard AI application branding constants, vector logo renderer, and page headers."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

APP_NAME = "VaultGuard AI"
APP_SHORT_NAME = "VaultGuard"
APP_SUBTITLE = "Intelligent Vault Security System"
APP_SUBTITLE_UPPER = "INTELLIGENT VAULT SECURITY SYSTEM"
APP_ORGANIZATION = "Embsys Intelligence Private Limited"
APP_ORGANIZATION_SHORT = "Embsys Intelligence Pvt. Ltd."
APP_FULL_TITLE = f"{APP_NAME} – {APP_SUBTITLE}"
APP_WINDOW_TITLE = f"{APP_NAME} — {APP_SUBTITLE}"
APP_DEVELOPED_BY = f"Developed by {APP_ORGANIZATION}"
APP_VERSION = "2.4"


def paint_vaultguard_logo(painter: QPainter, rect: QRectF, dark_surface: bool = True) -> None:
    """Paint the VaultGuard AI shield + geometric vault dial + minimal AI circuit logo."""
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing, True)

    side = min(rect.width(), rect.height())
    ox = rect.left() + (rect.width() - side) * 0.5
    oy = rect.top() + (rect.height() - side) * 0.5
    s = side / 128.0

    def pt(x: float, y: float) -> QPointF:
        return QPointF(ox + x * s, oy + y * s)

    # Modern shield silhouette
    shield = QPainterPath()
    shield.moveTo(pt(64, 8))
    shield.lineTo(pt(108, 24))
    shield.lineTo(pt(108, 60))
    shield.cubicTo(pt(108, 89), pt(88, 110), pt(64, 120))
    shield.cubicTo(pt(40, 110), pt(20, 89), pt(20, 60))
    shield.lineTo(pt(20, 24))
    shield.closeSubpath()

    bg_grad = QLinearGradient(pt(20, 8), pt(108, 120))
    bg_grad.setColorAt(0.0, QColor("#203653"))
    bg_grad.setColorAt(1.0, QColor("#17243A"))
    painter.setBrush(bg_grad)
    outline_color = QColor("#3B82F6") if dark_surface else QColor("#2563EB")
    painter.setPen(QPen(outline_color, max(1.6, 5.0 * s), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.drawPath(shield)

    # Subtle geometric inner shield border
    inner = QPainterPath()
    inner.moveTo(pt(64, 18))
    inner.lineTo(pt(98, 31))
    inner.lineTo(pt(98, 59))
    inner.cubicTo(pt(98, 82), pt(83, 99), pt(64, 108))
    inner.cubicTo(pt(45, 99), pt(30, 82), pt(30, 59))
    inner.lineTo(pt(30, 31))
    inner.closeSubpath()
    painter.setBrush(Qt.NoBrush)
    painter.setPen(QPen(QColor(59, 130, 246, 110), max(1.0, 2.0 * s)))
    painter.drawPath(inner)

    # Geometric vault lock ring
    center = pt(64, 61)
    painter.setPen(QPen(QColor("#93C5FD"), max(1.2, 3.2 * s)))
    painter.drawEllipse(center, 22.0 * s, 22.0 * s)

    dashed_pen = QPen(QColor("#3B82F6"), max(1.0, 2.0 * s), Qt.DashLine)
    painter.setPen(dashed_pen)
    painter.drawEllipse(center, 14.0 * s, 14.0 * s)

    # Minimal AI circuit traces
    trace_pen = QPen(QColor("#60A5FA"), max(1.1, 2.3 * s), Qt.SolidLine, Qt.RoundCap)
    painter.setPen(trace_pen)
    for x1, y1, x2, y2 in (
        (64, 39, 64, 47),
        (64, 75, 64, 83),
        (42, 61, 50, 61),
        (78, 61, 86, 61),
    ):
        painter.drawLine(pt(x1, y1), pt(x2, y2))

    diag_pen = QPen(QColor("#3B82F6"), max(1.0, 2.0 * s), Qt.SolidLine, Qt.RoundCap)
    painter.setPen(diag_pen)
    for x1, y1, x2, y2 in (
        (48, 45, 55, 52),
        (80, 45, 73, 52),
        (48, 77, 55, 70),
        (80, 77, 73, 70),
    ):
        painter.drawLine(pt(x1, y1), pt(x2, y2))

    # AI neural core + circuit nodes
    painter.setBrush(QColor("#3B82F6"))
    painter.setPen(QPen(QColor("#FFFFFF"), max(1.0, 1.8 * s)))
    painter.drawEllipse(center, 5.5 * s, 5.5 * s)

    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor("#60A5FA"))
    painter.drawEllipse(pt(64, 34), 3.0 * s, 3.0 * s)
    painter.setBrush(QColor("#93C5FD"))
    painter.drawEllipse(pt(44, 43), 2.6 * s, 2.6 * s)
    painter.drawEllipse(pt(84, 43), 2.6 * s, 2.6 * s)
    painter.restore()


def render_vaultguard_pixmap(size: int = 48, dark_surface: bool = True) -> QPixmap:
    """Render the VaultGuard AI vector logo cleanly to a high-DPI QPixmap."""
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    paint_vaultguard_logo(painter, QRectF(0, 0, size, size), dark_surface=dark_surface)
    painter.end()
    return pix


def get_vaultguard_icon(size: int = 64) -> QIcon:
    """Build a multi-resolution QIcon for window titles, taskbars, and dialogs."""
    icon = QIcon()
    for s in (16, 24, 32, 48, size):
        icon.addPixmap(render_vaultguard_pixmap(s))
    return icon


class VaultGuardLogoWidget(QWidget):
    """Scalable vector logo widget for sidebar, headers, splash, login, and About dialog."""

    def __init__(self, size: int = 40, dark_surface: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dark_surface = dark_surface
        self.setFixedSize(size, size)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        paint_vaultguard_logo(painter, QRectF(self.rect()), dark_surface=self._dark_surface)


def build_page_header(page_title: str, subtitle: str = "") -> QFrame:
    """Create a consistent dark-navy section header for pages without duplicating the sidebar logo."""
    banner = QFrame()
    banner.setObjectName("BrandBanner")
    lay = QHBoxLayout(banner)
    lay.setContentsMargins(14, 10, 14, 10)
    lay.setSpacing(12)

    txt_col = QVBoxLayout()
    txt_col.setContentsMargins(0, 0, 0, 0)
    txt_col.setSpacing(1)
    title_lbl = QLabel(page_title)
    title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC; background: transparent;")
    txt_col.addWidget(title_lbl)
    if subtitle:
        sub_lbl = QLabel(subtitle)
        sub_lbl.setStyleSheet("font-size: 11px; color: #60A5FA; background: transparent;")
        txt_col.addWidget(sub_lbl)
    lay.addLayout(txt_col, 1)
    return banner
