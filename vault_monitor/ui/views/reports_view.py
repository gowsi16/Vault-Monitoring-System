"""Page 6: Reports & History — searchable sessions, CSV/Excel export, snapshots, and incomplete reconciliation."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.events.export_utils import records_to_csv_bytes, records_to_excel_xml_bytes
from vault_monitor.models.schemas import SessionStatus
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.views.dashboard_view import SnapshotPreviewDialog


class ReportsView(QWidget):
    """Searchable session history, CSV/Excel export, and dedicated incomplete-session reconciliation."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._selected_run_id: int | None = None
        self._last_reports_sig: object = None
        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Search, Date Filters & Export Bar
        bar = QFrame()
        bar.setObjectName("Card")
        b_lay = QHBoxLayout(bar)
        b_lay.setContentsMargins(12, 8, 12, 8)
        b_lay.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search Session ID, Track ID, or Status...")
        self.search_edit.textChanged.connect(self.refresh_data)
        b_lay.addWidget(self.search_edit, 1)

        self.use_dates_chk = QCheckBox("Date:")
        self.use_dates_chk.toggled.connect(self.refresh_data)
        b_lay.addWidget(self.use_dates_chk)

        self.date_from = QDateEdit()
        self.date_from.setCalendarPopup(True)
        self.date_from.setDate(QDate.currentDate().addDays(-7))
        b_lay.addWidget(self.date_from)
        b_lay.addWidget(QLabel("to"))
        self.date_to = QDateEdit()
        self.date_to.setCalendarPopup(True)
        self.date_to.setDate(QDate.currentDate())
        b_lay.addWidget(self.date_to)

        btn_refresh = QPushButton("Refresh")
        btn_refresh.setObjectName("PrimaryButton")
        btn_refresh.clicked.connect(self.refresh_data)
        btn_csv = QPushButton("Export CSV")
        btn_csv.clicked.connect(self._export_csv)
        btn_excel = QPushButton("Export Excel (.xls)")
        btn_excel.setObjectName("SuccessButton")
        btn_excel.clicked.connect(self._export_excel)
        for b in (btn_refresh, btn_csv, btn_excel):
            b_lay.addWidget(b)

        splitter = QSplitter(Qt.Vertical)

        # Monitoring Runs Table (Each Start -> Stop Session kept completely separate)
        runs_card = QFrame()
        runs_card.setObjectName("Card")
        r_lay = QVBoxLayout(runs_card)
        r_hdr = QHBoxLayout()
        r_title = QLabel("Monitoring Sessions (Start / Stop Runs — Click Row to Filter Visits Below)")
        r_title.setStyleSheet("font-weight: 700;")
        self.run_filter_lbl = QLabel("Showing: All Sessions")
        self.run_filter_lbl.setStyleSheet("color: #58a6ff; font-size: 12px;")
        btn_all_runs = QPushButton("Show All Sessions")
        btn_all_runs.clicked.connect(self._clear_run_filter)
        r_hdr.addWidget(r_title)
        r_hdr.addSpacing(10)
        r_hdr.addWidget(self.run_filter_lbl)
        r_hdr.addStretch()
        r_hdr.addWidget(btn_all_runs)
        r_lay.addLayout(r_hdr)

        self.runs_table = QTableWidget(0, 10)
        self.runs_table.setHorizontalHeaderLabels(
            [
                "Session #",
                "Name",
                "Start Time",
                "Stop Time",
                "Duration",
                "Status",
                "Outside Arrivals",
                "Outside In/Out",
                "Vault Entries",
                "Vault Exits",
            ]
        )
        self.runs_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.runs_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.runs_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.runs_table.cellClicked.connect(self._on_run_clicked)
        r_lay.addWidget(self.runs_table)
        splitter.addWidget(runs_card)

        # Main Session History Table (Person Visits inside Vault)
        hist_card = QFrame()
        hist_card.setObjectName("Card")
        h_lay = QVBoxLayout(hist_card)
        hdr_row = QHBoxLayout()
        hdr_row.addWidget(QLabel("Vault Monitoring Sessions History (Double-Click Row to View Snapshots)"))
        hdr_row.addStretch()
        btn_view_entry_snap = QPushButton("View Entry Snapshot")
        btn_view_entry_snap.clicked.connect(lambda: self._view_snapshot("entry"))
        btn_view_exit_snap = QPushButton("View Exit Snapshot")
        btn_view_exit_snap.clicked.connect(lambda: self._view_snapshot("exit"))
        hdr_row.addWidget(btn_view_entry_snap)
        hdr_row.addWidget(btn_view_exit_snap)
        h_lay.addLayout(hdr_row)

        self.sessions_table = QTableWidget(0, 8)
        self.sessions_table.setHorizontalHeaderLabels(
            [
                "Session ID",
                "Outside Arrival Time",
                "Vault Entry Time",
                "Vault Exit Time",
                "Dwell Time",
                "Session Status",
                "Related Snapshots",
                "Person",
            ]
        )
        self.sessions_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.sessions_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.sessions_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.sessions_table.itemDoubleClicked.connect(lambda _: self._view_snapshot("entry"))
        h_lay.addWidget(self.sessions_table)
        splitter.addWidget(hist_card)

        # Separate Incomplete / Flagged Sessions Section
        inc_card = QFrame()
        inc_card.setObjectName("Card")
        i_lay = QVBoxLayout(inc_card)
        i_hdr = QHBoxLayout()
        i_title = QLabel("Incomplete & Flagged Sessions (Reconcile Before Adjusting Inside Count)")
        i_title.setStyleSheet("font-weight: 700; color: #d29922;")
        i_hdr.addWidget(i_title)
        i_hdr.addStretch()
        btn_reconcile = QPushButton("Reconcile / Mark Selected Exited")
        btn_reconcile.setObjectName("PrimaryButton")
        btn_reconcile.clicked.connect(self._reconcile_selected)
        i_hdr.addWidget(btn_reconcile)
        i_lay.addLayout(i_hdr)

        self.incomplete_table = QTableWidget(0, 6)
        self.incomplete_table.setHorizontalHeaderLabels(
            ["Session ID", "Track ID", "Vault Entry Time", "Elapsed (s)", "Status", "Notes"]
        )
        self.incomplete_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.incomplete_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.incomplete_table.setSelectionBehavior(QTableWidget.SelectRows)
        i_lay.addWidget(self.incomplete_table)
        splitter.addWidget(inc_card)
        splitter.setSizes([210, 310, 180])

        self.tabs = QTabWidget()

        # Tab 1: Existing Monitoring Sessions, Visits & Reconciliation
        sessions_tab = QWidget()
        s_tab_lay = QVBoxLayout(sessions_tab)
        s_tab_lay.setContentsMargins(6, 6, 6, 6)
        s_tab_lay.setSpacing(8)
        s_tab_lay.addWidget(bar)
        s_tab_lay.addWidget(splitter, 1)
        self.tabs.addTab(sessions_tab, "Sessions & Reports")

        # Tab 2: Final Entry/Exit Event Report (Section 10)
        self.tabs.addTab(self._build_identity_report_tab(), "Final Event Report")

        root.addWidget(self.tabs, 1)

    def _build_identity_report_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(8)

        bar = QFrame()
        bar.setObjectName("Card")
        b_lay = QHBoxLayout(bar)
        b_lay.setContentsMargins(12, 8, 12, 8)
        b_lay.setSpacing(8)

        self.report_search_edit = QLineEdit()
        self.report_search_edit.setPlaceholderText("Filter by Person ID, Event Type, Verification Status...")
        self.report_search_edit.textChanged.connect(self._refresh_identity_reports)
        b_lay.addWidget(self.report_search_edit, 1)

        self.report_type_combo = QComboBox()
        self.report_type_combo.addItem("All Entry & Exit Events", "")
        for et in ("VAULT ENTRY", "VAULT EXIT", "OUTSIDE ENTRY", "OUTSIDE EXIT"):
            self.report_type_combo.addItem(et, et)
        self.report_type_combo.currentIndexChanged.connect(self._refresh_identity_reports)
        b_lay.addWidget(self.report_type_combo)

        btn_view = QPushButton("View Snapshot")
        btn_view.setObjectName("PrimaryButton")
        btn_view.clicked.connect(self._view_selected_report_snapshot)
        btn_csv = QPushButton("Export CSV")
        btn_csv.clicked.connect(self._export_identity_csv)
        btn_xls = QPushButton("Export Excel (.xls)")
        btn_xls.setObjectName("SuccessButton")
        btn_xls.clicked.connect(self._export_identity_excel)
        for w in (btn_view, btn_csv, btn_xls):
            b_lay.addWidget(w)
        lay.addWidget(bar)

        card = QFrame()
        card.setObjectName("Card")
        c_lay = QVBoxLayout(card)
        self.identity_report_table = QTableWidget(0, 12)
        self.identity_report_table.setHorizontalHeaderLabels(
            [
                "Event ID",
                "Timestamp",
                "Camera",
                "Event Type",
                "Permanent Person ID",
                "Temp Tracker ID",
                "Snapshot",
                "Segmentation",
                "Similarity",
                "Verification Status",
                "Prev Vault Status",
                "Updated Vault Status",
            ]
        )
        self.identity_report_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.identity_report_table.horizontalHeader().setStretchLastSection(True)
        self.identity_report_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.identity_report_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.identity_report_table.cellDoubleClicked.connect(lambda _r, _c: self._view_selected_report_snapshot())
        c_lay.addWidget(self.identity_report_table)
        lay.addWidget(card, 1)
        return tab

    def _clear_run_filter(self) -> None:
        self._selected_run_id = None
        self.runs_table.clearSelection()
        self.run_filter_lbl.setText("Showing: All Sessions")
        self.refresh_data()

    def _on_run_clicked(self, row: int, _col: int) -> None:
        item = self.runs_table.item(row, 0)
        if not item:
            return
        self._selected_run_id = int(item.text())
        self.run_filter_lbl.setText(f"Filtered to Session #{self._selected_run_id}")
        self.refresh_data()

    def _filtered_sessions(self):
        d_from = self.date_from.date().toString("yyyy-MM-dd") if self.use_dates_chk.isChecked() else None
        d_to = self.date_to.date().toString("yyyy-MM-dd") if self.use_dates_chk.isChecked() else None
        sessions = self.coordinator.db.list_sessions(
            date_from=d_from,
            date_to=d_to,
            run_id=self._selected_run_id,
            limit=500,
        )
        q = self.search_edit.text().strip().lower()
        if not q:
            return sessions
        return [
            s
            for s in sessions
            if q in str(s.id) or q in str(s.track_id) or q in s.status.lower() or q in s.notes.lower()
        ]

    def _view_snapshot(self, which: str) -> None:
        row = self.sessions_table.currentRow()
        if row < 0:
            return
        sid = int(self.sessions_table.item(row, 0).text())
        match = next((s for s in self.coordinator.db.list_sessions(limit=500) if s.id == sid), None)
        if not match:
            return
        path = match.entry_snapshot_path if which == "entry" else match.exit_snapshot_path
        if not path or not Path(path).is_file():
            QMessageBox.information(self, "Snapshot", f"No {which} snapshot stored for Session #{sid}.")
            return
        meta = f"Session #{sid} | Track {match.track_id} | {which.upper()} | Status: {match.status}"
        SnapshotPreviewDialog(path, meta, self).exec()

    def _reconcile_selected(self) -> None:
        row = self.incomplete_table.currentRow()
        if row < 0:
            return
        sid = int(self.incomplete_table.item(row, 0).text())
        self.coordinator.db.reconcile_session(sid, target_status=SessionStatus.RECONCILED.value)
        self.refresh_data()

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Sessions CSV", "vault_sessions_report.csv", "CSV Files (*.csv)")
        if not path:
            return
        records = [s.model_dump(mode="json") for s in self._filtered_sessions()]
        Path(path).write_bytes(records_to_csv_bytes(records))
        QMessageBox.information(self, "Exported", f"Exported {len(records)} session(s) to {path}")

    def _export_excel(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Sessions Excel", "vault_sessions_report.xls", "Excel Spreadsheet (*.xls)"
        )
        if not path:
            return
        records = [s.model_dump(mode="json") for s in self._filtered_sessions()]
        Path(path).write_bytes(records_to_excel_xml_bytes(records, sheet_name="VaultSessions"))
        QMessageBox.information(self, "Exported", f"Exported {len(records)} session(s) to {path}")

    def refresh_data(self) -> None:
        d_from = self.date_from.date().toString("yyyy-MM-dd") if self.use_dates_chk.isChecked() else None
        d_to = self.date_to.date().toString("yyyy-MM-dd") if self.use_dates_chk.isChecked() else None
        runs = self.coordinator.db.list_monitoring_runs(date_from=d_from, date_to=d_to, limit=200)
        self.runs_table.setRowCount(len(runs))
        for r, run in enumerate(runs):
            dur_s = int(run.duration_seconds)
            dur_txt = f"{dur_s // 60}m {dur_s % 60}s"
            vals = [
                str(run.id),
                run.name,
                run.started_at.strftime("%Y-%m-%d %H:%M:%S"),
                run.stopped_at.strftime("%Y-%m-%d %H:%M:%S") if run.stopped_at else "ACTIVE",
                dur_txt,
                run.status,
                str(run.outside_arrivals_count),
                f"{run.outside_entries_count} / {run.outside_exits_count}",
                str(run.vault_entries_count),
                str(run.vault_exits_count),
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 5:
                    item.setForeground(Qt.green if run.status == "RUNNING" else Qt.cyan)
                self.runs_table.setItem(r, c, item)

        sessions = self._filtered_sessions()
        self.sessions_table.setRowCount(len(sessions))
        incomplete_rows = []
        for r, s in enumerate(sessions):
            snaps = []
            if s.outside_snapshot_path:
                snaps.append("Outside")
            if s.entry_snapshot_path:
                snaps.append("Entry")
            if s.exit_snapshot_path:
                snaps.append("Exit")
            dur_s = int(s.duration_seconds)
            dur_str = f"{dur_s // 60}m {dur_s % 60}s ({s.duration_seconds:.1f}s)"
            vals = [
                str(s.id),
                s.outside_arrival_time.strftime("%Y-%m-%d %H:%M:%S") if s.outside_arrival_time else "—",
                s.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
                s.exit_time.strftime("%Y-%m-%d %H:%M:%S") if s.exit_time else "INSIDE",
                dur_str,
                s.status + (" | " + s.notes.split(" | ")[0] if s.notes.startswith("PERSON ") else ""),
                ", ".join(snaps) or "None",
                s.person_label or "Unknown",
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 5:
                    if s.status == SessionStatus.INSIDE.value:
                        item.setForeground(Qt.green)
                    elif s.status in (SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value):
                        item.setForeground(Qt.yellow)
                self.sessions_table.setItem(r, c, item)
            if s.status in (SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value):
                incomplete_rows.append(s)

        self.incomplete_table.setRowCount(len(incomplete_rows))
        for r, s in enumerate(incomplete_rows):
            vals = [
                str(s.id),
                str(s.track_id),
                s.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
                f"{s.duration_seconds:.1f}",
                s.status,
                s.notes or "Awaiting reconciliation",
            ]
            for c, v in enumerate(vals):
                self.incomplete_table.setItem(r, c, QTableWidgetItem(v))

        self._refresh_identity_reports()

    def refresh_if_changed(self) -> None:
        runs = self.coordinator.db.list_monitoring_runs(limit=5)
        sessions = self.coordinator.db.list_sessions(limit=5)
        reports = self.coordinator.person_db.list_identity_reports(limit=5) if hasattr(self.coordinator, "person_db") else []
        sig = (
            tuple((r.id, r.status, r.vault_entries_count, r.vault_exits_count) for r in runs),
            tuple((s.id, s.status, s.exit_time) for s in sessions),
            tuple((rep["id"], rep["person_label"], rep["quality_score"], rep["identity_verification_status"]) for rep in reports),
        )
        if sig != self._last_reports_sig:
            self._last_reports_sig = sig
            self.refresh_data()

    def _filtered_identity_reports(self) -> list[dict]:
        if not hasattr(self.coordinator, "person_db"):
            return []
        ev_type = str(self.report_type_combo.currentData() or "")
        rows = self.coordinator.person_db.list_identity_reports(
            event_type=ev_type or None,
            run_id=self._selected_run_id,
            limit=300,
        )
        movement_types = {"VAULT ENTRY", "VAULT EXIT", "OUTSIDE ENTRY", "OUTSIDE EXIT"}
        rows = [r for r in rows if r.get("event_type") in movement_types]
        q = self.report_search_edit.text().strip().lower()
        if not q:
            return rows
        return [
            r
            for r in rows
            if q in str(r["person_label"]).lower()
            or q in str(r["event_type"]).lower()
            or q in str(r["identity_verification_status"]).lower()
            or q in str(r["event_id"])
            or q in str(r["track_id"])
        ]

    def _refresh_identity_reports(self) -> None:
        rows = self._filtered_identity_reports()
        self.identity_report_table.setRowCount(len(rows))
        for r, rep in enumerate(rows):
            ts_str = rep["timestamp"].strftime("%Y-%m-%d %H:%M:%S") if hasattr(rep["timestamp"], "strftime") else str(rep["timestamp"])
            snap_name = Path(rep["snapshot_path"]).name if rep.get("snapshot_path") else "None"
            raw_lbl = str(rep.get("person_label") or "")
            disp_lbl = (
                "UNCERTAIN"
                if (not rep.get("permanent_person_id") or raw_lbl.upper().startswith("UNKNOWN"))
                else raw_lbl
            )
            vals = [
                str(rep["event_id"]),
                ts_str,
                rep["camera_name"],
                rep["event_type"],
                disp_lbl,
                str(rep["track_id"]),
                snap_name,
                rep["segmentation_status"],
                f"{float(rep['appearance_similarity']):.2f}",
                rep["identity_verification_status"],
                rep["previous_vault_status"],
                rep["updated_vault_status"],
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setData(Qt.UserRole, rep["id"])
                item.setData(Qt.UserRole + 1, rep.get("snapshot_path") or "")
                if c == 9:
                    if "UNKNOWN" in v:
                        item.setForeground(Qt.yellow)
                    elif "MATCHED" in v or "MANUALLY" in v:
                        item.setForeground(Qt.green)
                self.identity_report_table.setItem(r, c, item)

    def _view_selected_report_snapshot(self) -> None:
        row = self.identity_report_table.currentRow()
        if row < 0:
            return
        item = self.identity_report_table.item(row, 0)
        if not item:
            return
        snap_path = item.data(Qt.UserRole + 1)
        if not snap_path or not Path(str(snap_path)).is_file():
            QMessageBox.information(self, "Snapshot", "No snapshot file saved for this event.")
            return
        meta = (
            f"Event #{self.identity_report_table.item(row, 0).text()} | "
            f"{self.identity_report_table.item(row, 4).text()} | "
            f"{self.identity_report_table.item(row, 9).text()}"
        )
        SnapshotPreviewDialog(str(snap_path), meta, self).exec()

    def _export_identity_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Final Event Report CSV", "vault_identity_report.csv", "CSV Files (*.csv)")
        if not path:
            return
        rows = self._filtered_identity_reports()
        Path(path).write_bytes(records_to_csv_bytes(rows))
        QMessageBox.information(self, "Exported", f"Exported {len(rows)} report row(s) to {path}")

    def _export_identity_excel(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Final Event Report Excel", "vault_identity_report.xls", "Excel Spreadsheet (*.xls)")
        if not path:
            return
        rows = self._filtered_identity_reports()
        Path(path).write_bytes(records_to_excel_xml_bytes(rows, sheet_name="IdentityEventReport"))
        QMessageBox.information(self, "Exported", f"Exported {len(rows)} report row(s) to {path}")
