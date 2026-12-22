"""Page 4: Snapshot Gallery — `All Snapshots` tab & `Persons` tab with Person Cards, Detail Profile & Side-by-Side Image Comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QDate, QEvent, QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.database.person_db import compare_observation_dicts
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import build_page_header
from vault_monitor.ui.views.dashboard_view import SnapshotPreviewDialog, event_person, reports_for_events
from vault_monitor.ui.widgets.stat_card import status_pill_style


class _ClickableImageTile(QFrame):
    """Framed image preview tile with caption, subtitle, and double-click full-resolution dialog."""

    def __init__(
        self,
        caption: str,
        subtitle: str = "",
        thumb_size: tuple[int, int] = (170, 145),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._thumb_size = thumb_size
        self.setMinimumSize(thumb_size[0] + 16, thumb_size[1] + 55)
        self.setStyleSheet("background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px;")
        self._path: str = ""
        self._meta: str = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        self.cap_lbl = QLabel(caption)
        self.cap_lbl.setAlignment(Qt.AlignCenter)
        self.cap_lbl.setStyleSheet("color: #2563EB; font-size: 11px; font-weight: 700; border: none;")

        self.img_lbl = QLabel("No image")
        self.img_lbl.setAlignment(Qt.AlignCenter)
        self.img_lbl.setStyleSheet("color: #94A3B8; border: none;")

        self.sub_lbl = QLabel(subtitle)
        self.sub_lbl.setAlignment(Qt.AlignCenter)
        self.sub_lbl.setWordWrap(True)
        self.sub_lbl.setStyleSheet("color: #64748B; font-size: 10px; border: none;")

        lay.addWidget(self.cap_lbl)
        lay.addWidget(self.img_lbl, 1)
        lay.addWidget(self.sub_lbl)

    def set_image(self, path: str | None, subtitle: str = "", meta: str = "") -> None:
        self._path = str(path or "")
        self._meta = meta
        self.sub_lbl.setText(subtitle)
        if self._path and Path(self._path).is_file():
            pix = QPixmap(self._path)
            if not pix.isNull():
                self.img_lbl.setPixmap(
                    pix.scaled(self._thumb_size[0], self._thumb_size[1], Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
                self.setToolTip(f"Double-click to enlarge\n{self._path}")
                return
        self.img_lbl.setPixmap(QPixmap())
        self.img_lbl.setText("No image")
        self.setToolTip("")

    def mouseDoubleClickEvent(self, event: QEvent) -> None:  # noqa: N802
        if self._path and Path(self._path).is_file():
            SnapshotPreviewDialog(self._path, self._meta or self._path, self).exec()
        super().mouseDoubleClickEvent(event)


class _PersonSummaryCard(QFrame):
    """Individual clickable Person Card inside Snapshot Gallery -> Persons tab."""

    def __init__(
        self,
        person: dict[str, Any],
        on_open: Callable[[int], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.person_id = int(person["person_id"])
        self._on_open = on_open
        self.setObjectName("Card")
        self.setFixedSize(330, 345)
        self.setCursor(Qt.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        lbl = QLabel(person["person_label"])
        lbl.setStyleSheet("font-size: 15px; font-weight: 800; color: #17243A; border: none;")
        status = str(person.get("location_status") or person.get("vault_status") or "UNKNOWN")
        pill = QLabel(status)
        pill_key = "CONNECTED" if status == "INSIDE" else ("RECONNECTING" if status == "UNKNOWN" else "DISCONNECTED")
        pill.setStyleSheet(status_pill_style(pill_key))
        hdr.addWidget(lbl)
        hdr.addStretch()
        hdr.addWidget(pill)
        lay.addLayout(hdr)

        imgs = QHBoxLayout()
        imgs.setSpacing(8)
        best_tile = _ClickableImageTile("Best Reference", "", thumb_size=(132, 110))
        latest_tile = _ClickableImageTile("Latest Snapshot", "", thumb_size=(132, 110))
        best_tile.set_image(person.get("best_snapshot_path") or person.get("original_snapshot_path"), "")
        latest_tile.set_image(person.get("latest_snapshot_path") or person.get("best_snapshot_path"), "")
        best_tile.setMinimumSize(142, 145)
        latest_tile.setMinimumSize(142, 145)
        imgs.addWidget(best_tile)
        imgs.addWidget(latest_tile)
        lay.addLayout(imgs)

        f_dt = person.get("first_detected_at")
        l_dt = person.get("last_detected_at")
        a_dt = person.get("last_activity_at") or l_dt
        f_str = f_dt.strftime("%Y-%m-%d %H:%M:%S") if hasattr(f_dt, "strftime") else str(f_dt)
        a_str = a_dt.strftime("%Y-%m-%d %H:%M:%S") if hasattr(a_dt, "strftime") else str(a_dt)
        act_msg = str(person.get("activity_message") or person.get("activity_status") or "—")
        obs_cnt = int(person.get("total_observations") or 0)
        en_cnt = int(person.get("entry_count") or 0)
        ex_cnt = int(person.get("exit_count") or 0)

        meta = QLabel(
            f"Location: {status} | {act_msg}\n"
            f"Latest Activity: {a_str} | First: {f_str}\n"
            f"Observations: {obs_cnt}  |  Entries: {en_cnt}  |  Exits: {ex_cnt}"
        )
        meta.setWordWrap(True)
        meta.setStyleSheet("color: #475569; font-size: 11px; border: none;")
        lay.addWidget(meta)

        btn = QPushButton("Open Profile && Compare Images")
        btn.setObjectName("PrimaryButton")
        btn.clicked.connect(lambda: self._on_open(self.person_id))
        lay.addWidget(btn)

    def mousePressEvent(self, event: QEvent) -> None:  # noqa: N802
        self._on_open(self.person_id)
        super().mousePressEvent(event)


class SnapshotsView(QWidget):
    """Snapshot Gallery (`All Snapshots` tab) and Persistent Identity Explorer (`Persons` tab)."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._selected_person_id: int | None = None
        self._latest_sig: object = None
        self._person_cards: list[_PersonSummaryCard] = []
        self._all_obs_cache: dict[int, dict[str, Any]] = {}
        self._build_ui()
        self.refresh_gallery()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        root.addWidget(build_page_header("Person Gallery & Snapshots", "Identity Profiles, Cross-Camera Comparison & Captured Snapshots"))

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_gallery_tab(), "All Snapshots")
        self.tabs.addTab(self._build_persons_tab(), "Persons")
        root.addWidget(self.tabs, 1)

    # ---------- Tab 1: All Snapshots ----------

    def _build_gallery_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(10)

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
        for camera in self.coordinator.db.get_cameras():
            self.cam_combo.addItem(f"{camera.id} | {camera.name}", camera.id)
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
        self.event_combo.addItem("PERSON DETECTED", "PERSON DETECTED")
        self.event_combo.currentIndexChanged.connect(self.refresh_gallery)
        bar_lay.addWidget(self.event_combo)

        self.include_detections_chk = QCheckBox("Person Detections")
        self.include_detections_chk.setChecked(True)
        self.include_detections_chk.toggled.connect(self.refresh_gallery)
        bar_lay.addWidget(self.include_detections_chk)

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
        lay.addWidget(bar)

        self.count_lbl = QLabel("Showing 0 snapshots (Double-click any card to inspect full resolution)")
        self.count_lbl.setStyleSheet("color: #64748B; font-size: 12px;")
        lay.addWidget(self.count_lbl)

        self.gallery_list = QListWidget()
        self.gallery_list.setViewMode(QListView.IconMode)
        self.gallery_list.setResizeMode(QListView.Adjust)
        self.gallery_list.setMovement(QListView.Static)
        self.gallery_list.setSpacing(12)
        self.gallery_list.setIconSize(QSize(260, 155))
        self.gallery_list.setGridSize(QSize(290, 245))
        self.gallery_list.setWordWrap(True)
        self.gallery_list.itemDoubleClicked.connect(self._open_card_detail)
        lay.addWidget(self.gallery_list, 1)
        return tab

    # ---------- Tab 2: Persons (Cards Grid + Detailed Profile & Side-by-Side Comparison) ----------

    def _build_persons_tab(self) -> QWidget:
        wrapper = QWidget()
        w_lay = QVBoxLayout(wrapper)
        w_lay.setContentsMargins(6, 6, 6, 6)

        self.persons_stack = QStackedWidget()
        self.persons_stack.addWidget(self._build_person_cards_page())
        self.persons_stack.addWidget(self._build_person_detail_page())
        w_lay.addWidget(self.persons_stack, 1)
        return wrapper

    def _build_person_cards_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        hdr = QFrame()
        hdr.setObjectName("Card")
        h_lay = QHBoxLayout(hdr)
        h_lay.setContentsMargins(12, 8, 12, 8)
        h_lay.setSpacing(8)

        title = QLabel("Registered Persons (Click any person card for full profile & image comparison)")
        title.setStyleSheet("font-weight: 700;")
        h_lay.addWidget(title)

        self.person_search_edit = QLineEdit()
        self.person_search_edit.setPlaceholderText("Search Person ID, Status, Shirt/Pant Colour...")
        self.person_search_edit.textChanged.connect(self._refresh_person_cards)
        h_lay.addWidget(self.person_search_edit, 1)

        btn_resolve = QPushButton("Resolve Pending Unknowns")
        btn_resolve.clicked.connect(self._resolve_pending_dialog)
        btn_ref = QPushButton("Refresh Persons")
        btn_ref.setObjectName("PrimaryButton")
        btn_ref.clicked.connect(self.refresh_gallery)
        h_lay.addWidget(btn_resolve)
        h_lay.addWidget(btn_ref)
        lay.addWidget(hdr)

        self.persons_empty_lbl = QLabel("No persons registered yet. Start a session to capture and register detected people.")
        self.persons_empty_lbl.setStyleSheet("color: #64748B; padding: 12px;")
        lay.addWidget(self.persons_empty_lbl)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border: none; background: transparent;")
        self.cards_container = QWidget()
        self.cards_grid = QGridLayout(self.cards_container)
        self.cards_grid.setSpacing(12)
        self.cards_grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll.setWidget(self.cards_container)
        lay.addWidget(scroll, 1)
        return page

    def _build_person_detail_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border: none; background: transparent;")
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 6, 8)
        lay.setSpacing(10)

        # Navigation & C. Person Information Header
        top_card = QFrame()
        top_card.setObjectName("Card")
        t_lay = QHBoxLayout(top_card)
        t_lay.setContentsMargins(12, 8, 12, 8)
        t_lay.setSpacing(10)

        btn_back = QPushButton("<- Back to Persons")
        btn_back.clicked.connect(lambda: self.persons_stack.setCurrentIndex(0))
        t_lay.addWidget(btn_back)

        self.detail_title_lbl = QLabel("Person Profile")
        self.detail_title_lbl.setStyleSheet("font-size: 16px; font-weight: 800; color: #17243A;")
        self.detail_info_lbl = QLabel("")
        self.detail_info_lbl.setWordWrap(True)
        self.detail_info_lbl.setStyleSheet("color: #475569; font-size: 12px;")
        t_lay.addWidget(self.detail_title_lbl)
        t_lay.addWidget(self.detail_info_lbl, 1)
        lay.addWidget(top_card)

        # A. Person Images (Original Reference, Best, Latest, Segmented, Mask + Previous Snapshots strip)
        imgs_card = QFrame()
        imgs_card.setObjectName("Card")
        i_lay = QVBoxLayout(imgs_card)
        i_lay.setContentsMargins(12, 10, 12, 10)
        i_hdr = QLabel("A. Person Images (Reference, Latest, Segmented Cutout & Previous Snapshots)")
        i_hdr.setStyleSheet("font-weight: 700; font-size: 13px;")
        i_lay.addWidget(i_hdr)

        row_tiles = QHBoxLayout()
        row_tiles.setSpacing(10)
        self.tile_original = _ClickableImageTile("Original Reference", "", thumb_size=(165, 130))
        self.tile_best = _ClickableImageTile("Best Reference", "", thumb_size=(165, 130))
        self.tile_latest = _ClickableImageTile("Latest Snapshot", "", thumb_size=(165, 130))
        self.tile_isolated = _ClickableImageTile("Segmented Person", "", thumb_size=(165, 130))
        self.tile_mask = _ClickableImageTile("Segmentation Mask", "", thumb_size=(165, 130))
        for tile in (self.tile_original, self.tile_best, self.tile_latest, self.tile_isolated, self.tile_mask):
            row_tiles.addWidget(tile, 1)
        i_lay.addLayout(row_tiles)

        prev_hdr = QLabel("Previous Captured Snapshots (Double-click to view)")
        prev_hdr.setStyleSheet("color: #64748B; font-size: 11px;")
        i_lay.addWidget(prev_hdr)
        self.prev_snaps_list = QListWidget()
        self.prev_snaps_list.setFlow(QListWidget.Flow.LeftToRight)
        self.prev_snaps_list.setIconSize(QSize(96, 68))
        self.prev_snaps_list.setFixedHeight(104)
        self.prev_snaps_list.setSpacing(6)
        self.prev_snaps_list.itemDoubleClicked.connect(self._open_card_detail)
        i_lay.addWidget(self.prev_snaps_list)
        lay.addWidget(imgs_card)

        # B. Side-by-Side Image Comparison Tool
        cmp_card = QFrame()
        cmp_card.setObjectName("Card")
        c_lay = QVBoxLayout(cmp_card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(8)

        cmp_hdr_row = QHBoxLayout()
        cmp_title = QLabel("B. Side-by-Side Image Comparison")
        cmp_title.setStyleSheet("font-weight: 700; font-size: 13px;")
        cmp_hdr_row.addWidget(cmp_title)
        cmp_hdr_row.addStretch()

        btn_ref_latest = QPushButton("Reference vs Latest")
        btn_ref_latest.clicked.connect(lambda: self._apply_cmp_preset("ref_latest"))
        btn_in_out = QPushButton("Inside Cam vs Outside Cam")
        btn_in_out.clicked.connect(lambda: self._apply_cmp_preset("in_out"))
        btn_prev_latest = QPushButton("Previous vs Latest")
        btn_prev_latest.clicked.connect(lambda: self._apply_cmp_preset("prev_latest"))
        for b in (btn_ref_latest, btn_in_out, btn_prev_latest):
            cmp_hdr_row.addWidget(b)
        c_lay.addLayout(cmp_hdr_row)

        sel_row = QHBoxLayout()
        sel_row.setSpacing(8)
        sel_row.addWidget(QLabel("Left Image:"))
        self.cmp_left_combo = QComboBox()
        self.cmp_left_combo.currentIndexChanged.connect(self._run_selected_comparison)
        sel_row.addWidget(self.cmp_left_combo, 1)

        sel_row.addWidget(QLabel("Right Image:"))
        self.cmp_right_combo = QComboBox()
        self.cmp_right_combo.currentIndexChanged.connect(self._run_selected_comparison)
        sel_row.addWidget(self.cmp_right_combo, 1)
        c_lay.addLayout(sel_row)

        cmp_body = QHBoxLayout()
        cmp_body.setSpacing(12)
        self.cmp_left_tile = _ClickableImageTile("Left Snapshot", "", thumb_size=(235, 185))
        self.cmp_right_tile = _ClickableImageTile("Right Snapshot", "", thumb_size=(235, 185))
        cmp_body.addWidget(self.cmp_left_tile, 1)

        res_panel = QFrame()
        res_panel.setStyleSheet("background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 8px;")
        rp_lay = QVBoxLayout(res_panel)
        rp_lay.setSpacing(6)
        self.cmp_verdict_lbl = QLabel("PENDING VERIFICATION")
        self.cmp_verdict_lbl.setAlignment(Qt.AlignCenter)
        self.cmp_verdict_lbl.setStyleSheet(status_pill_style("RECONNECTING"))
        self.cmp_scores_lbl = QLabel("Select two snapshots to compare OSNet similarity & visual features.")
        self.cmp_scores_lbl.setWordWrap(True)
        self.cmp_scores_lbl.setStyleSheet("color: #1E293B; font-size: 12px; border: none;")
        rp_lay.addWidget(self.cmp_verdict_lbl)
        rp_lay.addWidget(self.cmp_scores_lbl, 1)

        cmp_body.addWidget(res_panel, 1)
        cmp_body.addWidget(self.cmp_right_tile, 1)
        c_lay.addLayout(cmp_body)
        lay.addWidget(cmp_card)

        # C. Person Appearance Details, Observation History & Entry/Exit Verification History
        info_card = QFrame()
        info_card.setObjectName("Card")
        in_lay = QVBoxLayout(info_card)
        in_lay.setContentsMargins(12, 10, 12, 10)
        in_lay.setSpacing(8)

        c_hdr = QLabel("C. Person Information, Camera Observation History & Entry/Exit Verification")
        c_hdr.setStyleSheet("font-weight: 700; font-size: 13px;")
        in_lay.addWidget(c_hdr)

        self.person_features_lbl = QLabel("Upper Body: —\nLower Body: —\nOther Characteristics: —")
        self.person_features_lbl.setWordWrap(True)
        self.person_features_lbl.setStyleSheet(
            "color: #1E293B; font-size: 12px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 8px;"
        )
        in_lay.addWidget(self.person_features_lbl)

        sub_tabs = QTabWidget()
        self.obs_history_table = QTableWidget(0, 8)
        self.obs_history_table.setHorizontalHeaderLabels(
            ["Obs ID", "Timestamp", "Camera", "Track ID", "Quality", "Re-ID Sim", "Verification", "BBox"]
        )
        self.obs_history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.obs_history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.obs_history_table.setMinimumHeight(170)

        self.person_history_table = QTableWidget(0, 8)
        self.person_history_table.setHorizontalHeaderLabels(
            ["Timestamp", "Camera", "Event Type", "Track ID", "Segmentation", "Similarity", "Verification", "Vault Status"]
        )
        self.person_history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.person_history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.person_history_table.setMinimumHeight(170)

        self.activity_timeline_table = QTableWidget(0, 6)
        self.activity_timeline_table.setHorizontalHeaderLabels(
            ["Timestamp", "Camera", "Track ID", "Location", "Activity Stage", "Movement Description"]
        )
        self.activity_timeline_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.activity_timeline_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.activity_timeline_table.setMinimumHeight(170)

        sub_tabs.addTab(self.obs_history_table, "Camera Observations")
        sub_tabs.addTab(self.person_history_table, "Entry / Exit && Verification History")
        sub_tabs.addTab(self.activity_timeline_table, "Activity Timeline")
        in_lay.addWidget(sub_tabs)
        lay.addWidget(info_card)

        scroll.setWidget(page)
        return scroll

    # ---------- Data Refresh & Interactions ----------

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
        latest_id = newest[0].id if newest else None
        det_newest = self.coordinator.person_db.list_identity_reports(limit=1) if hasattr(self.coordinator, "person_db") else []
        det_id = det_newest[0]["id"] if det_newest else None
        persons = self.coordinator.person_db.list_persons(include_embeddings=False) if hasattr(self.coordinator, "person_db") else []
        p_sig = tuple(
            (
                p["person_id"],
                p["vault_status"],
                p.get("activity_status", ""),
                p.get("last_activity_at"),
                p["last_detected_at"],
                p.get("total_observations", 0),
            )
            for p in persons
        )
        sig = (latest_id, det_id, p_sig)
        if sig != self._latest_sig:
            self.refresh_gallery()

    def refresh_gallery(self) -> None:
        newest = self.coordinator.db.list_snapshots(limit=1)
        latest_id = newest[0].id if newest else None
        det_newest = self.coordinator.person_db.list_identity_reports(limit=1) if hasattr(self.coordinator, "person_db") else []
        det_id = det_newest[0]["id"] if det_newest else None
        persons = self.coordinator.person_db.list_persons(include_embeddings=False) if hasattr(self.coordinator, "person_db") else []
        p_sig = tuple(
            (
                p["person_id"],
                p["vault_status"],
                p.get("activity_status", ""),
                p.get("last_activity_at"),
                p["last_detected_at"],
                p.get("total_observations", 0),
            )
            for p in persons
        )
        self._latest_sig = (latest_id, det_id, p_sig)
        self._sync_runs_combo()

        date_from = self.date_from.date().toString("yyyy-MM-dd") if self.use_dates_chk.isChecked() else None
        date_to = self.date_to.date().toString("yyyy-MM-dd") if self.use_dates_chk.isChecked() else None
        cam_id = self.cam_combo.currentData()
        ev_type = self.event_combo.currentData()
        track_txt = self.track_edit.text().strip()
        track_id = int(track_txt) if track_txt.isdigit() else None
        run_id = self.run_combo.currentData()

        cards: list[tuple[object, str, str]] = []
        seen_paths: set[str] = set()

        if ev_type != "PERSON DETECTED":
            snaps = self.coordinator.db.list_snapshots(
                date_from=date_from,
                date_to=date_to,
                camera_id=cam_id,
                event_type=ev_type,
                track_id=track_id,
                run_id=run_id,
                limit=300,
            )
            reports = reports_for_events(self.coordinator, (s.event_id for s in snaps))
            sessions = {}
            if any(s.session_id and s.event_id not in reports for s in snaps):
                sessions = {s.id: s for s in self.coordinator.db.list_sessions(run_id=run_id, limit=300)}
            for s in snaps:
                person = event_person(reports.get(s.event_id), sessions.get(s.session_id))
                sess_txt = f"Session #{s.session_id}" if s.session_id else "Session —"
                caption = (
                    f"Run {s.run_id or '--'} | {person} | {s.event_type.value}\n"
                    f"{s.camera_name}\n"
                    f"{s.timestamp.strftime('%Y-%m-%d %H:%M:%S')} | Track {s.track_id} | {sess_txt}"
                )
                cards.append((s.timestamp, s.file_path, caption))
                seen_paths.add(s.file_path)

        if self.include_detections_chk.isChecked() and hasattr(self.coordinator, "person_db"):
            if ev_type in (None, "PERSON DETECTED"):
                reps = self.coordinator.person_db.list_identity_reports(
                    event_type="PERSON DETECTED",
                    run_id=run_id,
                    limit=200,
                )
                for rep in reps:
                    spath = rep.get("snapshot_path")
                    if not spath or spath in seen_paths:
                        continue
                    if cam_id is not None and int(rep["camera_id"]) != int(cam_id):
                        continue
                    if track_id is not None and int(rep["track_id"]) != track_id:
                        continue
                    ts = rep["timestamp"]
                    d_str = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)[:10]
                    if date_from and d_str < date_from:
                        continue
                    if date_to and d_str > date_to:
                        continue
                    person = self.coordinator.session_labels.label(
                        rep.get("run_id"), rep.get("permanent_person_id"), rep["person_label"])
                    caption = (
                        f"Run {rep.get('run_id') or '--'} | {person} | PERSON DETECTED\n"
                        f"{rep['camera_name']}\n"
                        f"{ts.strftime('%Y-%m-%d %H:%M:%S') if hasattr(ts, 'strftime') else ts} | "
                        f"Track {rep['track_id']} | Sim {float(rep['appearance_similarity']):.2f}"
                    )
                    cards.append((ts, spath, caption))
                    seen_paths.add(spath)

        # Keep the latest visit first, with each identified person's photos together.
        cards.sort(key=lambda c: c[0], reverse=True)
        groups = {}
        for card in cards:
            group = card[2].splitlines()[0].rsplit(" | ", 1)[0]
            groups.setdefault(group if "Unknown" not in group else card[1], []).append(card)
        cards = [card for group in groups.values() for card in group]

        previous = {}
        for index in range(self.gallery_list.count()):
            item = self.gallery_list.item(index)
            previous[item.data(Qt.UserRole)[0]] = item.icon()
        self.gallery_list.clear()
        shown = 0
        for _ts, file_path, caption in cards:
            p = Path(file_path)
            if not p.is_file():
                continue
            icon = previous.get(str(p))
            if icon is None:
                pix = QPixmap(str(p))
                if pix.isNull():
                    continue
                icon = QIcon(pix.scaled(260, 155, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            item = QListWidgetItem(icon, caption)
            item.setData(Qt.UserRole, (str(p), caption))
            item.setToolTip(f"{caption}\n{p}")
            self.gallery_list.addItem(item)
            shown += 1
        self.count_lbl.setText(f"Showing {shown} snapshot(s) (Double-click any card to inspect full resolution)")

        self._refresh_person_cards()
        if self.persons_stack.currentIndex() == 1 and self._selected_person_id is not None:
            self.open_person_profile(self._selected_person_id, switch_page=False)

    def _refresh_person_cards(self) -> None:
        if not hasattr(self.coordinator, "person_db"):
            return
        while self.cards_grid.count():
            item = self.cards_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._person_cards.clear()

        persons = self.coordinator.person_db.list_persons(include_embeddings=False)
        q = self.person_search_edit.text().strip().lower()
        if q:
            persons = [
                p
                for p in persons
                if q in str(p["person_label"]).lower()
                or q in str(p["vault_status"]).lower()
                or q in str((p.get("appearance_features") or {}).get("summary", "")).lower()
            ]
        self.persons_empty_lbl.setVisible(not bool(persons))
        cols = 3
        for idx, person in enumerate(persons):
            card = _PersonSummaryCard(person, on_open=self.open_person_profile)
            self._person_cards.append(card)
            self.cards_grid.addWidget(card, idx // cols, idx % cols)

    def open_person_profile(self, person_id: int, switch_page: bool = True) -> None:
        if not hasattr(self.coordinator, "person_db"):
            return
        person = self.coordinator.person_db.get_person(person_id)
        if not person:
            return
        self._selected_person_id = person_id
        if switch_page:
            self.persons_stack.setCurrentIndex(1)

        f_dt = person.get("first_detected_at")
        l_dt = person.get("last_detected_at")
        a_dt = person.get("last_activity_at") or l_dt
        f_str = f_dt.strftime("%Y-%m-%d %H:%M:%S") if hasattr(f_dt, "strftime") else str(f_dt)
        l_str = l_dt.strftime("%Y-%m-%d %H:%M:%S") if hasattr(l_dt, "strftime") else str(l_dt)
        a_str = a_dt.strftime("%Y-%m-%d %H:%M:%S") if hasattr(a_dt, "strftime") else str(a_dt)
        loc_st = str(person.get("location_status") or person.get("vault_status") or "UNKNOWN")
        act_st = str(person.get("activity_status") or "PERSON_DETECTED")
        act_msg = str(person.get("activity_message") or act_st)

        self.detail_title_lbl.setText(f"{person['person_label']}  [{loc_st}]")
        self.detail_info_lbl.setText(
            f"Movement: {act_msg} ({act_st})  |  Latest Activity: {a_str}\n"
            f"First Seen: {f_str}  |  Last Seen: {l_str}  |  "
            f"Observations: {person.get('total_observations', 0)}  |  "
            f"Entries: {person['entry_count']}  |  Exits: {person['exit_count']}  |  "
            f"Visits: {person.get('total_visits', 0)}  |  "
            f"Total Dwell: {float(person.get('total_dwell_seconds') or 0.0) / 3600.0:.2f} h  |  "
            f"Last Similarity: {float(person.get('last_similarity') or 0.0):.2f}"
        )

        # A. Images
        orig = person.get("entry_snapshot_path") or person.get("original_snapshot_path")
        best = person.get("best_snapshot_path") or orig
        latest = person.get("exit_snapshot_path") or person.get("latest_snapshot_path") or best
        self.tile_original.set_image(orig, f"First: {f_str}", f"{person['person_label']} — Original Reference")
        self.tile_best.set_image(best, f"Quality: {float(person.get('best_quality_score') or 0.0):.2f}", f"{person['person_label']} — Best Reference")
        self.tile_latest.set_image(latest, f"Latest: {l_str}", f"{person['person_label']} — Latest Snapshot")
        self.tile_isolated.set_image(person.get("isolated_image_path"), "Segmented cutout", f"{person['person_label']} — Segmented Body")
        self.tile_mask.set_image(person.get("mask_path"), "Mask", f"{person['person_label']} — Segmentation Mask")

        # Previous captured snapshots + observations
        person_obs = self.coordinator.person_db.list_person_observations(person_id=person_id, include_embedding=True, limit=150)
        all_obs = self.coordinator.person_db.list_person_observations(person_id=None, include_embedding=True, limit=250)
        self._all_obs_cache = {int(o["observation_id"]): o for o in all_obs}

        self.prev_snaps_list.clear()
        for o in person_obs:
            spath = o.get("original_snapshot") or o.get("segmented_image")
            if not spath or not Path(spath).is_file():
                continue
            pix = QPixmap(spath)
            if pix.isNull():
                continue
            ts_s = o["timestamp"].strftime("%H:%M:%S") if hasattr(o["timestamp"], "strftime") else str(o["timestamp"])
            cap = f"{o['camera_name']} @ {ts_s}\nSim {float(o['similarity_score']):.2f}"
            it = QListWidgetItem(QIcon(pix.scaled(96, 68, Qt.KeepAspectRatio, Qt.SmoothTransformation)), cap)
            it.setData(Qt.UserRole, (spath, f"{person['person_label']} | Obs #{o['observation_id']} | {cap}"))
            self.prev_snaps_list.addItem(it)

        # Populate manual comparison combos (current person's obs first, then all others so NO MATCH can also be tested)
        person_labels = {p["person_id"]: p["person_label"] for p in self.coordinator.person_db.list_persons(include_embeddings=False)}
        cur_left = self.cmp_left_combo.currentData()
        cur_right = self.cmp_right_combo.currentData()
        for combo in (self.cmp_left_combo, self.cmp_right_combo):
            combo.blockSignals(True)
            combo.clear()
        ordered_obs = person_obs + [o for o in all_obs if o.get("person_id") != person_id]
        for o in ordered_obs:
            oid = int(o["observation_id"])
            plbl = person_labels.get(o.get("person_id"), "Unknown")
            ts_s = o["timestamp"].strftime("%m-%d %H:%M:%S") if hasattr(o["timestamp"], "strftime") else str(o["timestamp"])
            txt = f"Obs #{oid} — {plbl} | {o['camera_name']} @ {ts_s}"
            self.cmp_left_combo.addItem(txt, oid)
            self.cmp_right_combo.addItem(txt, oid)

        if cur_left in self._all_obs_cache and cur_right in self._all_obs_cache and not switch_page:
            l_idx = self.cmp_left_combo.findData(cur_left)
            r_idx = self.cmp_right_combo.findData(cur_right)
            if l_idx >= 0:
                self.cmp_left_combo.setCurrentIndex(l_idx)
            if r_idx >= 0:
                self.cmp_right_combo.setCurrentIndex(r_idx)
        else:
            # Default: compare earliest/reference vs latest for this person
            if len(person_obs) >= 2:
                l_idx = self.cmp_left_combo.findData(person_obs[-1]["observation_id"])
                r_idx = self.cmp_right_combo.findData(person_obs[0]["observation_id"])
                if l_idx >= 0:
                    self.cmp_left_combo.setCurrentIndex(l_idx)
                if r_idx >= 0:
                    self.cmp_right_combo.setCurrentIndex(r_idx)
            elif len(person_obs) == 1:
                self.cmp_left_combo.setCurrentIndex(0)
                self.cmp_right_combo.setCurrentIndex(0)

        for combo in (self.cmp_left_combo, self.cmp_right_combo):
            combo.blockSignals(False)
        self._run_selected_comparison()

        # C. Appearance features + Camera Observation History + Entry/Exit Verification History
        feats = person.get("appearance_features") or {}
        up = feats.get("upper_body") or {}
        lo = feats.get("lower_body") or {}
        oth = feats.get("other") or {}
        self.person_features_lbl.setText(
            f"Upper Body: Shirt {up.get('shirt_colour', 'Unknown')} — {up.get('clothing_type', '—')} ({up.get('pattern', '—')})\n"
            f"Lower Body: Pant {lo.get('pant_colour', 'Unknown')} — {lo.get('clothing_type', '—')} ({lo.get('pattern', '—')})\n"
            f"Hair & Other Characteristics: {oth.get('hair_appearance', '—')} | Build: {oth.get('body_proportions', '—')} | "
            f"Shoes: {oth.get('shoes', '—')} | Accessories: {oth.get('accessories', '—')} | Details: {oth.get('distinctive_details', '—')}"
        )

        self.obs_history_table.setRowCount(len(person_obs))
        for r, o in enumerate(person_obs):
            ts_str = o["timestamp"].strftime("%Y-%m-%d %H:%M:%S") if hasattr(o["timestamp"], "strftime") else str(o["timestamp"])
            vals = [
                str(o["observation_id"]),
                ts_str,
                o["camera_name"],
                str(o["track_id"]),
                f"{float(o['quality_score']):.2f}",
                f"{float(o['similarity_score']):.2f}",
                o["verification_status"],
                str(o.get("bbox") or []),
            ]
            for c, v in enumerate(vals):
                self.obs_history_table.setItem(r, c, QTableWidgetItem(v))

        hist = self.coordinator.person_db.list_identity_reports(person_id=person_id, limit=100)
        self.person_history_table.setRowCount(len(hist))
        for r, h in enumerate(hist):
            ts_str = h["timestamp"].strftime("%Y-%m-%d %H:%M:%S") if hasattr(h["timestamp"], "strftime") else str(h["timestamp"])
            vals = [
                ts_str,
                h["camera_name"],
                h["event_type"],
                str(h["track_id"]),
                h["segmentation_status"],
                f"{float(h['appearance_similarity']):.2f}",
                h["identity_verification_status"],
                f"{h['previous_vault_status']} -> {h['updated_vault_status']}",
            ]
            for c, v in enumerate(vals):
                self.person_history_table.setItem(r, c, QTableWidgetItem(v))

        acts = self.coordinator.person_db.list_person_activities(person_id=person_id, limit=200)
        chrono_acts = list(reversed(acts))
        self.activity_timeline_table.setRowCount(len(chrono_acts))
        for r, a in enumerate(chrono_acts):
            ts_str = a["timestamp"].strftime("%Y-%m-%d %H:%M:%S") if hasattr(a["timestamp"], "strftime") else str(a["timestamp"])
            vals = [
                ts_str,
                a["camera_name"],
                str(a["track_id"]),
                a["location_status"],
                a["activity_status"],
                a["description"],
            ]
            for c, v in enumerate(vals):
                self.activity_timeline_table.setItem(r, c, QTableWidgetItem(v))

    def _apply_cmp_preset(self, mode: str) -> None:
        if self._selected_person_id is None:
            return
        person_obs = self.coordinator.person_db.list_person_observations(
            person_id=self._selected_person_id, include_embedding=False, limit=150
        )
        if not person_obs:
            return
        left_id = person_obs[-1]["observation_id"]
        right_id = person_obs[0]["observation_id"]
        if mode == "ref_latest":
            best = max(person_obs, key=lambda o: float(o.get("quality_score") or 0.0))
            left_id = best["observation_id"]
            right_id = person_obs[0]["observation_id"]
        elif mode == "in_out":
            cam2 = [o for o in person_obs if int(o["camera_id"]) == 2]
            cam1 = [o for o in person_obs if int(o["camera_id"]) == 1]
            if cam2 and cam1:
                left_id = cam2[0]["observation_id"]
                right_id = cam1[0]["observation_id"]
        elif mode == "prev_latest" and len(person_obs) >= 2:
            left_id = person_obs[1]["observation_id"]
            right_id = person_obs[0]["observation_id"]

        for combo, target_id in ((self.cmp_left_combo, left_id), (self.cmp_right_combo, right_id)):
            combo.blockSignals(True)
            idx = combo.findData(target_id)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.blockSignals(False)
        self._run_selected_comparison()

    def _run_selected_comparison(self) -> None:
        lid = self.cmp_left_combo.currentData()
        rid = self.cmp_right_combo.currentData()
        if lid is None or rid is None:
            self.cmp_left_tile.set_image(None, "No observation")
            self.cmp_right_tile.set_image(None, "No observation")
            self.cmp_verdict_lbl.setText("PENDING VERIFICATION")
            self.cmp_scores_lbl.setText("Capture at least one person observation to compare.")
            return

        obs_a = self._all_obs_cache.get(int(lid))
        obs_b = self._all_obs_cache.get(int(rid))
        if not obs_a or not obs_b:
            return

        res = compare_observation_dicts(
            obs_a,
            obs_b,
            match_threshold=float(self.coordinator.config.ai.reid_match_threshold),
            uncertain_threshold=float(self.coordinator.config.ai.reid_uncertain_threshold),
        )

        def _lbl(o: dict[str, Any]) -> str:
            ts_s = o["timestamp"].strftime("%H:%M:%S") if hasattr(o["timestamp"], "strftime") else str(o["timestamp"])
            return f"Obs #{o['observation_id']} | {o['camera_name']} @ {ts_s} (Track {o['track_id']})"

        self.cmp_left_tile.set_image(obs_a.get("original_snapshot") or obs_a.get("segmented_image"), _lbl(obs_a))
        self.cmp_right_tile.set_image(obs_b.get("original_snapshot") or obs_b.get("segmented_image"), _lbl(obs_b))

        verdict = res["verdict"]
        pill_key = "CONNECTED" if verdict == "MATCH" else ("RECONNECTING" if "PENDING" in verdict else "DISCONNECTED")
        self.cmp_verdict_lbl.setText(verdict)
        self.cmp_verdict_lbl.setStyleSheet(status_pill_style(pill_key))
        self.cmp_scores_lbl.setText(
            f"OSNet Cosine Similarity: {res['osnet_similarity']:.2f}  |  Combined Score: {res['combined_score']:.2f}\n\n"
            f"Clothing Comparison:\n{res['clothing_comparison']}\n\n"
            f"Upper Body:\n{res['upper_comparison']}\n\n"
            f"Lower Body:\n{res['lower_comparison']}\n\n"
            f"Visual Consistency:\n{res['visual_consistency']}"
        )

    def _resolve_pending_dialog(self) -> None:
        if not hasattr(self.coordinator, "person_db"):
            return
        pending = [
            r
            for r in self.coordinator.person_db.list_identity_reports(limit=200)
            if "UNKNOWN" in str(r.get("identity_verification_status", ""))
        ]
        if not pending:
            QMessageBox.information(self, "Resolve Pending", "No pending uncertain detections or events to resolve.")
            return
        persons = self.coordinator.person_db.list_persons(include_embeddings=False)
        if not persons:
            QMessageBox.information(self, "Resolve Pending", "No registered permanent people yet.")
            return
        p_opts = [
            f"Report #{r['id']} ({r['event_type']} @ {r['camera_name']} Track {r['track_id']})"
            for r in pending
        ]
        rep_choice, ok = QInputDialog.getItem(self, "Select Pending Event", "Pending Verification Event:", p_opts, 0, False)
        if not ok or not rep_choice:
            return
        rep_id = int(rep_choice.split("#", 1)[1].split(" ", 1)[0])
        person_opts = [f"{p['person_id']}: {p['person_label']} ({p['vault_status']})" for p in persons]
        p_choice, ok2 = QInputDialog.getItem(self, "Assign Person ID", "Assign to Registered Person:", person_opts, 0, False)
        if not ok2 or not p_choice:
            return
        target_pid = int(p_choice.split(":", 1)[0])
        self.coordinator.person_db.resolve_pending_report(rep_id, target_pid)
        self.refresh_gallery()

    def _open_card_detail(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.UserRole)
        if not data:
            return
        path, caption = data
        if Path(path).is_file():
            SnapshotPreviewDialog(path, f"{caption}\nFile: {path}", self).exec()
