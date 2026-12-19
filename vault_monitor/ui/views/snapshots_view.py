"""Page 4: Snapshot Gallery — card-based gallery with date range, camera, event type, and track ID filters."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QDate, QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.views.dashboard_view import SnapshotPreviewDialog


class SnapshotsView(QWidget):
    """Centralized visual gallery of captured event snapshots with card view and inspector modal."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._build_ui()
        self.refresh_gallery()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Filters Bar
        bar = QFrame()
        bar.setObjectName("Card")
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(12, 8, 12, 8)
        bar_lay.setSpacing(8)

        self.use_dates_chk = QCheckBox("Date Range:")
        self.use_dates_chk.toggled.connect(self.refresh_gallery)
        bar_lay.addWidget(self.use_dates_chk)

        self.date_from = QDateEdit()
        self.date_from.setCalendarPopup(True)
        self.date_from.setDate(QDate.currentDate().addDays(-7))
        self.date_from.dateChanged.connect(lambda: self.refresh_gallery() if self.use_dates_chk.isChecked() else None)
        bar_lay.addWidget(self.date_from)

        bar_lay.addWidget(QLabel("to"))
        self.date_to = QDateEdit()
        self.date_to.setCalendarPopup(True)
        self.date_to.setDate(QDate.currentDate())
        self.date_to.dateChanged.connect(lambda: self.refresh_gallery() if self.use_dates_chk.isChecked() else None)
        bar_lay.addWidget(self.date_to)

        bar_lay.addWidget(QLabel("Camera:"))
        self.cam_combo = QComboBox()
        self.cam_combo.addItem("All Cameras", None)
        self.cam_combo.addItem("Camera 1 — Outside Room", 1)
        self.cam_combo.addItem("Camera 2 — Inside Vault", 2)
        self.cam_combo.currentIndexChanged.connect(self.refresh_gallery)
        bar_lay.addWidget(self.cam_combo)

        bar_lay.addWidget(QLabel("Event:"))
        self.event_combo = QComboBox()
        self.event_combo.addItem("All Events", None)
        self.event_combo.addItem("OUTSIDE ARRIVAL", "OUTSIDE ARRIVAL")
        self.event_combo.addItem("OUTSIDE ENTRY", "OUTSIDE ENTRY")
        self.event_combo.addItem("OUTSIDE EXIT", "OUTSIDE_EXIT")
        self.event_combo.addItem("VAULT ENTRY", "VAULT ENTRY")
        self.event_combo.addItem("VAULT EXIT", "VAULT EXIT")
        self.event_combo.currentIndexChanged.connect(self.refresh_gallery)
        bar_lay.addWidget(self.event_combo)

        bar_lay.addWidget(QLabel("Track ID:"))
        self.track_edit = QLineEdit()
        self.track_edit.setPlaceholderText("Any")
        self.track_edit.setMaximumWidth(80)
        self.track_edit.returnPressed.connect(self.refresh_gallery)
        bar_lay.addWidget(self.track_edit)

        bar_lay.addWidget(QLabel("Session:"))
        self.run_combo = QComboBox()
        self.run_combo.addItem("All Sessions", None)
        self.run_combo.currentIndexChanged.connect(self.refresh_gallery)
        bar_lay.addWidget(self.run_combo)

        refresh_btn = QPushButton("Filter / Refresh")
        refresh_btn.setObjectName("PrimaryButton")
        refresh_btn.clicked.connect(self.refresh_gallery)
        bar_lay.addWidget(refresh_btn)
        bar_lay.addStretch()
        root.addWidget(bar)

        self.count_lbl = QLabel("Showing 0 snapshots (Double-click any card to inspect full resolution)")
        self.count_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        root.addWidget(self.count_lbl)

        # Snapshot Card Grid
        self.gallery_list = QListWidget()
        self.gallery_list.setViewMode(QListView.IconMode)
        self.gallery_list.setResizeMode(QListView.Adjust)
        self.gallery_list.setMovement(QListView.Static)
        self.gallery_list.setSpacing(12)
        self.gallery_list.setIconSize(QSize(260, 155))
        self.gallery_list.setGridSize(QSize(290, 245))
        self.gallery_list.setWordWrap(True)
        self.gallery_list.itemDoubleClicked.connect(self._open_card_detail)
        root.addWidget(self.gallery_list, 1)

    def _sync_runs_combo(self) -> None:
        cur_run = self.run_combo.currentData()
        runs = self.coordinator.db.list_monitoring_runs(limit=100)
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        self.run_combo.addItem("All Sessions", None)
        sel_idx = 0
        for idx, r in enumerate(runs, start=1):
            self.run_combo.addItem(f"{r.name} ({r.status})", r.id)
            if cur_run == r.id:
                sel_idx = idx
        self.run_combo.setCurrentIndex(sel_idx)
        self.run_combo.blockSignals(False)

    def refresh_if_changed(self) -> None:
        newest = self.coordinator.db.list_snapshots(limit=1)
        if newest and newest[0].id != self._latest_id:
            self.refresh_gallery()

    def refresh_gallery(self) -> None:
        newest = self.coordinator.db.list_snapshots(limit=1)
        self._latest_id = newest[0].id if newest else None
        self._sync_runs_combo()
        date_from = self.date_from.date().toString("yyyy-MM-dd") if self.use_dates_chk.isChecked() else None
        date_to = self.date_to.date().toString("yyyy-MM-dd") if self.use_dates_chk.isChecked() else None
        cam_id = self.cam_combo.currentData()
        ev_type = self.event_combo.currentData()
        track_txt = self.track_edit.text().strip()
        track_id = int(track_txt) if track_txt.isdigit() else None
        run_id = self.run_combo.currentData()

        snaps = self.coordinator.db.list_snapshots(
            date_from=date_from,
            date_to=date_to,
            camera_id=cam_id,
            event_type=ev_type,
            track_id=track_id,
            run_id=run_id,
            limit=300,
        )
        previous = {}
        for index in range(self.gallery_list.count()):
            item = self.gallery_list.item(index)
            previous[item.data(Qt.UserRole)[0]] = item.icon()
        self.gallery_list.clear()
        shown = 0
        for s in snaps:
            p = Path(s.file_path)
            if not p.is_file():
                continue
            icon = previous.get(str(p))
            if icon is None:
                pix = QPixmap(str(p))
                if pix.isNull():
                    continue
                icon = QIcon(pix.scaled(260, 155, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            sess_txt = f"Session #{s.session_id}" if s.session_id else "Session —"
            caption = (
                f"{s.event_type.value}\n"
                f"{s.camera_name}\n"
                f"{s.timestamp.strftime('%Y-%m-%d %H:%M:%S')} | Track {s.track_id} | {sess_txt}"
            )
            item = QListWidgetItem(icon, caption)
            item.setData(Qt.UserRole, (str(p), caption))
            self.gallery_list.addItem(item)
            shown += 1
        self.count_lbl.setText(f"Showing {shown} snapshot(s) (Double-click any card to inspect full resolution)")

    def _open_card_detail(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.UserRole)
        if not data:
            return
        path, caption = data
        if Path(path).is_file():
            SnapshotPreviewDialog(path, f"{caption}\nFile: {path}", self).exec()
