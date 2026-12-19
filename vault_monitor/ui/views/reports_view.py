"""Page 6: Reports & History — searchable sessions, CSV/Excel export, snapshots, and incomplete reconciliation."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QCheckBox,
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
        root.addWidget(bar)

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

        self.sessions_table = QTableWidget(0, 7)
        self.sessions_table.setHorizontalHeaderLabels(
            [
                "Session ID",
                "Outside Arrival Time",
                "Vault Entry Time",
                "Vault Exit Time",
                "Total Stay Duration",
                "Session Status",
                "Related Snapshots",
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

        root.addWidget(splitter, 1)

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
