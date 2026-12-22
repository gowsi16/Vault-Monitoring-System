"""Centralized VaultGuard AI professional dark security dashboard palette and PySide6 stylesheet."""

from __future__ import annotations

THEME_COLORS: dict[str, str] = {
    "primary_bg": "#0B1220",      # Dark navy
    "secondary_bg": "#111C2E",    # Dark blue-grey
    "card_bg": "#17243A",         # Slightly lighter navy
    "input_bg": "#0F1A2C",        # Input / table surface
    "hover_bg": "#1E2E4A",        # Subtle hover / header
    "border": "#2A3F5F",          # Subtle structural border
    "border_subtle": "#1E304D",
    "accent_blue": "#3B82F6",     # Primary blue accent
    "accent_blue_hover": "#2563EB",
    "text": "#F8FAFC",            # White primary text
    "text_secondary": "#CBD5E1",  # Light grey secondary text
    "text_muted": "#94A3B8",      # Muted slate grey
    # Semantic status colors
    "status_green": "#22C55E",
    "status_green_bg": "#132E24",
    "status_yellow": "#F59E0B",
    "status_yellow_bg": "#2E2412",
    "status_red": "#EF4444",
    "status_red_bg": "#33171D",
    "status_grey": "#94A3B8",
    "status_grey_bg": "#1E293B",
    # Compatibility keys preserved
    "dark_navy": "#0B1220",
    "deep_blue": "#111C2E",
    "background": "#0B1220",
    "white": "#FFFFFF",
}

APP_QSS = """
QMainWindow, QWidget, QDialog {
    background-color: #0B1220;
    color: #F8FAFC;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#Sidebar {
    background-color: #111C2E;
    border-right: 1px solid #2A3F5F;
    color: #F8FAFC;
}
QFrame#Sidebar QLabel {
    background-color: transparent;
}

QFrame#BrandBanner {
    background-color: #111C2E;
    border: 1px solid #2A3F5F;
    border-radius: 8px;
    color: #F8FAFC;
}
QFrame#BrandBanner QLabel {
    background-color: transparent;
}

QFrame#TopBar {
    background-color: #111C2E;
    border-bottom: 1px solid #2A3F5F;
}

QFrame#Card {
    background-color: #17243A;
    border: 1px solid #2A3F5F;
    border-radius: 8px;
}
QFrame#Card QLabel {
    background-color: transparent;
    color: #CBD5E1;
}

QLabel {
    color: #F8FAFC;
}

QCheckBox {
    background-color: transparent;
    color: #F8FAFC;
    spacing: 6px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #475569;
    border-radius: 3px;
    background-color: #0F1A2C;
}
QCheckBox::indicator:checked {
    background-color: #3B82F6;
    border-color: #3B82F6;
}

QPushButton {
    background-color: #1E2E4A;
    color: #F8FAFC;
    border: 1px solid #2A3F5F;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #263B5E;
    border-color: #3B82F6;
}
QPushButton:pressed {
    background-color: #17243A;
}
QPushButton:checked {
    background-color: #3B82F6;
    border-color: #3B82F6;
    color: #FFFFFF;
}
QPushButton:disabled {
    color: #64748B;
    background-color: #111C2E;
    border-color: #1E293B;
}

QPushButton#PrimaryButton {
    background-color: #3B82F6;
    border-color: #2563EB;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#PrimaryButton:hover {
    background-color: #2563EB;
}
QPushButton#PrimaryButton:disabled {
    background-color: #1E3A5F;
    border-color: #1E3A5F;
    color: #94A3B8;
}

QPushButton#SuccessButton {
    background-color: #16A34A;
    border-color: #15803D;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#SuccessButton:hover {
    background-color: #15803D;
}
QPushButton#SuccessButton:disabled {
    background-color: #143322;
    border-color: #14532D;
    color: #64748B;
}

QPushButton#DangerButton {
    background-color: #DC2626;
    border-color: #B91C1C;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#DangerButton:hover {
    background-color: #B91C1C;
}
QPushButton#DangerButton:disabled {
    background-color: #3B181E;
    border-color: #7F1D1D;
    color: #64748B;
}

QPushButton#NavButton {
    text-align: left;
    padding: 7px 12px;
    border: none;
    border-radius: 6px;
    background-color: transparent;
    color: #CBD5E1;
    font-size: 13px;
    font-weight: 500;
}
QPushButton#NavButton:hover {
    background-color: #1E2E4A;
    color: #FFFFFF;
}
QPushButton#NavButton:checked {
    background-color: #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit, QPlainTextEdit {
    background-color: #0F1A2C;
    border: 1px solid #2A3F5F;
    border-radius: 6px;
    padding: 5px 8px;
    color: #F8FAFC;
    selection-background-color: #3B82F6;
    selection-color: #FFFFFF;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    background-color: #111C2E;
    color: #64748B;
    border-color: #1E2E4A;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QDateEdit:focus, QPlainTextEdit:focus {
    border-color: #3B82F6;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #111C2E;
    color: #F8FAFC;
    border: 1px solid #2A3F5F;
    selection-background-color: #3B82F6;
    selection-color: #FFFFFF;
}

QTableWidget, QListWidget {
    background-color: #111C2E;
    alternate-background-color: #152238;
    border: 1px solid #2A3F5F;
    border-radius: 6px;
    gridline-color: #243754;
    color: #F8FAFC;
    selection-background-color: #1E3A5F;
    selection-color: #FFFFFF;
}
QHeaderView::section {
    background-color: #17243A;
    color: #CBD5E1;
    border: none;
    border-bottom: 1px solid #2A3F5F;
    border-right: 1px solid #1E2E4A;
    padding: 6px 8px;
    font-weight: 600;
}

QTabWidget::pane {
    border: 1px solid #2A3F5F;
    border-radius: 6px;
    background-color: #17243A;
}
QTabBar::tab {
    background-color: #111C2E;
    color: #94A3B8;
    padding: 7px 14px;
    border: 1px solid #2A3F5F;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 3px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #17243A;
    color: #FFFFFF;
    border-top: 2px solid #3B82F6;
    font-weight: 700;
}

QMessageBox {
    background-color: #111C2E;
    color: #F8FAFC;
}

QScrollBar:vertical {
    background: #0B1220;
    width: 10px;
}
QScrollBar::handle:vertical {
    background: #2A3F5F;
    border-radius: 5px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #3B82F6;
}
QScrollBar:horizontal {
    background: #0B1220;
    height: 10px;
}
QScrollBar::handle:horizontal {
    background: #2A3F5F;
    border-radius: 5px;
    min-width: 24px;
}
"""

DARK_QSS = APP_QSS
