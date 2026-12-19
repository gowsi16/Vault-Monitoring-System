"""Clean dark security-surveillance stylesheet for PySide6 desktop UI."""

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#Sidebar {
    background-color: #161b22;
    border-right: 1px solid #21262d;
}

QFrame#TopBar {
    background-color: #161b22;
    border-bottom: 1px solid #21262d;
}

QFrame#Card {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
}

QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #8b949e;
}
QPushButton:pressed {
    background-color: #1f6feb;
}
QPushButton:disabled {
    color: #6e7681;
    background-color: #161b22;
}

QPushButton#PrimaryButton {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#PrimaryButton:hover {
    background-color: #388bfd;
}

QPushButton#SuccessButton {
    background-color: #238636;
    border-color: #2ea043;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#SuccessButton:hover {
    background-color: #2ea043;
}

QPushButton#DangerButton {
    background-color: #b62324;
    border-color: #f85149;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#DangerButton:hover {
    background-color: #da3633;
}

QPushButton#NavButton {
    text-align: left;
    padding: 10px 14px;
    border: none;
    border-radius: 6px;
    background-color: transparent;
    color: #8b949e;
    font-size: 13px;
}
QPushButton#NavButton:hover {
    background-color: #21262d;
    color: #e6edf3;
}
QPushButton#NavButton:checked {
    background-color: #1f6feb;
    color: #ffffff;
    font-weight: 600;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 8px;
    color: #e6edf3;
    selection-background-color: #1f6feb;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #388bfd;
}

QTableWidget {
    background-color: #0d1117;
    alternate-background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    gridline-color: #21262d;
    selection-background-color: #1f6feb;
}
QHeaderView::section {
    background-color: #161b22;
    color: #8b949e;
    border: none;
    border-bottom: 1px solid #30363d;
    padding: 6px 8px;
    font-weight: 600;
}

QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 6px;
    background-color: #161b22;
}
QTabBar::tab {
    background-color: #0d1117;
    color: #8b949e;
    padding: 8px 14px;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #161b22;
    color: #e6edf3;
    font-weight: 600;
}

QScrollBar:vertical {
    background: #0d1117;
    width: 10px;
}
QScrollBar::handle:vertical {
    background: #30363d;
    border-radius: 5px;
}
"""
