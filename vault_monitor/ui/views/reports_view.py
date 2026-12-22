"""Reports & Analytics Page — Session History, Entry/Exit, Occupancy, Person Activity, Camera Health, Tampering, Suspicious Activity, 10 Charts & CSV/XLSX/PDF/Print Exports."""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QDate, Qt, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.events.analytics_service import ReportFilter, ReportsAnalyticsService, format_dt, format_hms
from vault_monitor.events.export_utils import (
    generate_pdf_report_bytes,
    records_to_csv_bytes,
    records_to_excel_xml_bytes,
    records_to_xlsx_bytes,
    render_chart_to_figure,
)
from vault_monitor.models.schemas import SessionStatus
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import APP_NAME, build_page_header, get_vaultguard_icon
from vault_monitor.ui.theme import APP_QSS
from vault_monitor.ui.views.dashboard_view import SnapshotPreviewDialog
from vault_monitor.ui.widgets.stat_card import StatCard, status_pill_style


class SessionDetailDialog(QDialog):
    """Read-only detailed summary modal for any historical or active monitoring session."""

    def __init__(self, detail: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        run = detail["run"]
        self.setWindowTitle(f"{APP_NAME} — {run.session_code} Summary (Read-Only)")
        self.setWindowIcon(get_vaultguard_icon())
        self.resize(980, 720)
        self.setStyleSheet(APP_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel(
            f"{run.session_code} ({run.name})  |  Status: {run.display_status}  |  "
            f"Start: {format_dt(run.started_at)}  |  End: {format_dt(run.stopped_at, 'ACTIVE')}  |  "
            f"Duration: {format_hms(run.duration_seconds)}"
        )
        hdr.setStyleSheet("font-size: 14px; font-weight: 700; color: #F8FAFC;")
        hdr.setWordWrap(True)
        root.addWidget(hdr)

        completed = [v["dwell_seconds"] for v in detail["entry_exit_rows"] if v["Exit Date & Time"] != "--"]
        mean_dwell = format_hms(sum(completed) / len(completed)) if completed else "--"
        occ_lbl = QLabel(
            f"Peak occupancy {detail['occupancy']['maximum_occupancy']} | Completed {len(completed)} | "
            f"Average dwell {mean_dwell} | Alerts {len(detail['alerts'])}\n"
            f"Entries: {run.vault_entries_count}  |  Exits: {run.vault_exits_count}  |  "
            f"Final Occupancy: {run.final_occupancy_count} ({run.occupancy_verification_status})  |  "
            f"People Observed: {run.total_people_observed}  |  "
            f"Tampering: {run.tampering_events_count}  |  Suspicious Activity: {run.suspicious_events_count}"
        )
        occ_lbl.setStyleSheet(
            "color: #CBD5E1; background: #111C2E; padding: 8px 12px; border: 1px solid #2A3F5F; border-radius: 6px;"
        )
        occ_lbl.setWordWrap(True)
        root.addWidget(occ_lbl)

        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # Tab 1: Overview & Initialization
        ov_tab = QWidget()
        ov_lay = QVBoxLayout(ov_tab)
        cam_lines = [
            f"Cam {c.get('camera_id'):02d} ({c.get('name')}) {c.get('role', '')} | {c.get('model', '')} | Enabled={c.get('enabled')} Status={c.get('status')}"
            for c in (run.camera_init_summary or [])
        ] or ["No camera initialization snapshot stored for this legacy session."]
        stages = (run.pipeline_init_summary or {}).get("stages") or []
        stage_lines = [
            f"{st.get('step')} {st.get('name')}: Model={st.get('model_name')} | Enabled={st.get('enabled')} | Status={st.get('status')}"
            for st in stages
        ] or ["Pipeline initialization snapshot recorded on session startup."]
        ov_txt = QLabel(
            "Camera Initialization Status:\n• "
            + "\n• ".join(cam_lines)
            + "\n\nAI Pipeline Stages:\n• "
            + "\n• ".join(stage_lines)
            + (f"\n\nSession Notes:\n{run.notes}" if run.notes else "")
        )
        ov_txt.setWordWrap(True)
        ov_txt.setStyleSheet("color: #CBD5E1; padding: 10px;")
        ov_lay.addWidget(ov_txt)
        ov_lay.addStretch()
        tabs.addTab(ov_tab, "Overview && Initialization")

        # Tab 2: Visits
        tabs.addTab(
            self._make_dict_table_tab(
                detail["entry_exit_rows"],
                ["S.No", "Person ID", "Entry Camera", "Entry Date & Time", "Exit Date & Time", "Dwell Time", "Visit Status"],
            ),
            f"Person Visits ({len(detail['entry_exit_rows'])})",
        )

        # Tab 3: Tampering
        tabs.addTab(
            self._make_dict_table_tab(
                detail["tampering_events"],
                ["Event ID", "Camera Name", "Tampering Type", "Detection Time", "Duration", "Severity", "Event Status"],
            ),
            f"Camera Tampering ({len(detail['tampering_events'])})",
        )

        # Tab 4: Suspicious Activity
        tabs.addTab(
            self._make_dict_table_tab(
                detail["suspicious_events"],
                ["Event ID", "Rule ID", "Activity Type", "Person ID", "Camera ID", "Detection Time", "Severity", "Description"],
            ),
            f"Suspicious Activity ({len(detail['suspicious_events'])})",
        )

        # Tab 5: Snapshots count info
        snap_rows = [
            {
                "Snapshot ID": s.id,
                "Camera": s.camera_name,
                "Event": s.event_type.value,
                "Timestamp": format_dt(s.timestamp),
                "File": s.file_path,
            }
            for s in detail["snapshots"]
        ]
        tabs.addTab(
            self._make_dict_table_tab(snap_rows, ["Snapshot ID", "Camera", "Event", "Timestamp", "File"]),
            f"Snapshots ({len(snap_rows)})",
        )

        close_btn = QPushButton("Close")
        close_btn.setObjectName("PrimaryButton")
        close_btn.clicked.connect(self.accept)
        root.addWidget(close_btn, 0, Qt.AlignRight)

    @staticmethod
    def _make_dict_table_tab(rows: list[dict[str, Any]], cols: list[str]) -> QTableWidget:
        tbl = QTableWidget(len(rows), len(cols))
        tbl.setHorizontalHeaderLabels(cols)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        tbl.horizontalHeader().setStretchLastSection(True)
        tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        tbl.setAlternatingRowColors(True)
        tbl.verticalHeader().setVisible(False)
        for r, row in enumerate(rows):
            for c, col in enumerate(cols):
                tbl.setItem(r, c, QTableWidgetItem(str(row.get(col, ""))))
        return tbl


class _ChartPanel(QFrame):
    """Dark-navy card embedding one Matplotlib analytics figure."""

    def __init__(self, chart_key: str) -> None:
        super().__init__()
        self.chart_key = chart_key
        self.setObjectName("Card")
        self.setMinimumHeight(260)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.figure = Figure(figsize=(5.4, 2.7), dpi=100, facecolor="#17243A")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(240)
        lay.addWidget(self.canvas)

    def render(self, dataset: dict[str, Any]) -> None:
        render_chart_to_figure(self.figure, dataset, self.chart_key)
        self.canvas.draw_idle()


class ReportsView(QWidget):
    """Full VaultGuard AI Reports & Analytics workspace backed by SQLite analytics service."""

    _export_finished = Signal(bool, str)

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self.analytics = ReportsAnalyticsService(coordinator)
        self._selected_run_id: int | None = None
        self._last_reports_sig: object = None
        self._export_pool = ThreadPoolExecutor(max_workers=1)
        self._export_finished.connect(self._on_export_done)
        self._chart_panels: dict[str, _ChartPanel] = {}
        self._occ_chart_panels: dict[str, _ChartPanel] = {}
        self._health_chart_panel: _ChartPanel | None = None
        self._cached_chart_datasets: dict[str, dict[str, Any]] = {}
        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)
        root.addWidget(
            build_page_header(
                "Reports & Analytics",
                "Session History, Entry/Exit, Occupancy Analytics, Person Activity, Camera Health, Tampering & Exports",
            )
        )

        # ---- Global Filter & Export Toolbar ----
        f_card = QFrame()
        f_card.setObjectName("Card")
        f_lay = QVBoxLayout(f_card)
        f_lay.setContentsMargins(10, 8, 10, 8)
        f_lay.setSpacing(6)

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        self.date_preset_combo = QComboBox()
        for preset in ("All Dates", "Today", "Yesterday", "Last 7 Days", "Last 30 Days", "This Month", "Custom Date Range"):
            self.date_preset_combo.addItem(preset, preset)
        self.date_preset_combo.currentIndexChanged.connect(self._on_date_preset_changed)

        self.date_from = QDateEdit()
        self.date_from.setCalendarPopup(True)
        self.date_from.setDate(QDate.currentDate().addDays(-7))
        self.date_from.setEnabled(False)
        self.date_from.dateChanged.connect(self.refresh_data)

        self.date_to = QDateEdit()
        self.date_to.setCalendarPopup(True)
        self.date_to.setDate(QDate.currentDate())
        self.date_to.setEnabled(False)
        self.date_to.dateChanged.connect(self.refresh_data)

        self.session_scope_combo = QComboBox()
        for sc in ("All Sessions", "Specific Session", "Selected Date Range"):
            self.session_scope_combo.addItem(sc, sc)
        self.session_scope_combo.currentIndexChanged.connect(self._on_scope_changed)

        self.session_combo = QComboBox()
        self.session_combo.addItem("All Sessions", None)
        self.session_combo.currentIndexChanged.connect(self._on_session_combo_changed)

        self.session_status_combo = QComboBox()
        self.session_status_combo.addItem("All Session Statuses", "")
        for st in ("Active", "Completed", "Interrupted", "Initialization Failed"):
            self.session_status_combo.addItem(st, st)
        self.session_status_combo.currentIndexChanged.connect(self.refresh_data)

        r1.addWidget(QLabel("Date:"))
        r1.addWidget(self.date_preset_combo)
        r1.addWidget(self.date_from)
        r1.addWidget(QLabel("to"))
        r1.addWidget(self.date_to)
        r1.addWidget(QLabel("Scope:"))
        r1.addWidget(self.session_scope_combo)
        r1.addWidget(self.session_combo, 1)
        r1.addWidget(self.session_status_combo)
        f_lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        self.camera_combo = QComboBox()
        self.camera_combo.addItem("All Cameras", None)
        self.camera_combo.currentIndexChanged.connect(self.refresh_data)

        self.person_combo = QComboBox()
        self.person_combo.addItem("All Persons", None)
        self.person_combo.currentIndexChanged.connect(self.refresh_data)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search Person ID, Session ID, or Notes...")
        self.search_edit.textChanged.connect(self.refresh_data)

        self.severity_combo = QComboBox()
        self.severity_combo.addItem("All Severities", "")
        for sv in ("INFO", "WARNING", "CRITICAL"):
            self.severity_combo.addItem(sv, sv)
        self.severity_combo.currentIndexChanged.connect(self.refresh_data)

        self.event_status_combo = QComboBox()
        self.event_status_combo.addItem("All Event Statuses", "")
        for est in ("Open", "New", "False Positive", "Confirmed", "Suspected", "Recovering", "Recovered", "Acknowledged", "Resolved"):
            self.event_status_combo.addItem(est, est)
        self.event_status_combo.currentIndexChanged.connect(self.refresh_data)

        self.category_combo = QComboBox()
        for idx, cname in enumerate(
            (
                "Session History",
                "Entry & Exit Report",
                "Occupancy Report",
                "Person Activity Report",
                "Camera Health Report",
                "Camera Tampering Report",
                "Suspicious Activity Report",
                "Analytics & Charts",
                "Final Event Report",
            )
        ):
            self.category_combo.addItem(cname, idx)
        self.category_combo.currentIndexChanged.connect(self._on_category_combo_changed)

        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.setObjectName("PrimaryButton")
        self.btn_refresh.clicked.connect(self.refresh_data)

        self.btn_csv = QPushButton("Export CSV")
        self.btn_csv.clicked.connect(self._export_csv)

        self.btn_xlsx = QPushButton("Export Excel (.xlsx)")
        self.btn_xlsx.setObjectName("SuccessButton")
        self.btn_xlsx.clicked.connect(self._export_xlsx)

        self.btn_pdf = QPushButton("Export PDF")
        self.btn_pdf.setObjectName("PrimaryButton")
        self.btn_pdf.clicked.connect(self._export_pdf)

        self.btn_print = QPushButton("Print Report")
        self.btn_print.clicked.connect(self._print_report)

        r2.addWidget(self.camera_combo)
        r2.addWidget(self.person_combo)
        r2.addWidget(self.search_edit, 1)
        r2.addWidget(self.severity_combo)
        r2.addWidget(self.event_status_combo)
        r2.addWidget(self.category_combo)
        for b in (self.btn_refresh, self.btn_csv, self.btn_xlsx, self.btn_pdf, self.btn_print):
            r2.addWidget(b)
        f_lay.addLayout(r2)
        root.addWidget(f_card)

        # ---- 7 Summary KPI Cards ----
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self.kpi_entries = StatCard("Total Entries", "0", "Confirmed vault entries", "#22C55E", compact=True)
        self.kpi_exits = StatCard("Total Exits", "0", "Confirmed vault exits", "#3B82F6", compact=True)
        self.kpi_occupancy = StatCard("Current Occupancy", "0", "Open inside visits", "#60A5FA", compact=True)
        self.kpi_dwell = StatCard("Average Dwell Time", "--", "HH:MM:SS completed", "#A78BFA", compact=True)
        self.kpi_tamper = StatCard("Tampering Events", "0", "Detected / confirmed", "#F59E0B", compact=True)
        self.kpi_suspicious = StatCard("Suspicious Activity", "0", "Rule Engine events", "#EF4444", compact=True)
        self.kpi_sessions = StatCard("Monitoring Sessions", "0", "Matching filters", "#22C55E", compact=True)
        for c in (
            self.kpi_entries,
            self.kpi_exits,
            self.kpi_occupancy,
            self.kpi_dwell,
            self.kpi_tamper,
            self.kpi_suspicious,
            self.kpi_sessions,
        ):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # ---- Tabbed Reports Workspace ----
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self.tabs.addTab(self._build_session_history_tab(), "Session History")
        self.tabs.addTab(self._build_entry_exit_tab(), "Entry && Exit Report")
        self.tabs.addTab(self._build_occupancy_tab(), "Occupancy Report")
        self.tabs.addTab(self._build_person_activity_tab(), "Person Activity")
        self.tabs.addTab(self._build_camera_health_tab(), "Camera Health")
        self.tabs.addTab(self._build_tampering_tab(), "Camera Tampering")
        self.tabs.addTab(self._build_suspicious_tab(), "Suspicious Activity")
        self.tabs.addTab(self._build_analytics_charts_tab(), "Analytics && Charts")
        self.tabs.addTab(self._build_identity_report_tab(), "Final Event Report")

        root.addWidget(self.tabs, 1)

    # ---------- Tab Builders ----------

    def _build_session_history_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        lbl = QLabel("Monitoring Session History (Read-Only Historical Records)")
        lbl.setStyleSheet("font-weight: 700; color: #F8FAFC;")
        self.run_filter_lbl = QLabel("Showing: All Sessions")
        self.run_filter_lbl.setStyleSheet("color: #60A5FA; font-size: 12px; font-weight: 600;")
        btn_all = QPushButton("Show All Sessions")
        btn_all.clicked.connect(self._clear_run_filter)
        self.btn_close_interrupted = QPushButton("Mark Interrupted Session Closed")
        self.btn_close_interrupted.clicked.connect(self._resolve_selected_interrupted)
        hdr.addWidget(lbl)
        hdr.addSpacing(10)
        hdr.addWidget(self.run_filter_lbl)
        hdr.addStretch()
        hdr.addWidget(self.btn_close_interrupted)
        hdr.addWidget(btn_all)
        lay.addLayout(hdr)

        self.runs_table = QTableWidget(0, 9)
        self.runs_table.setHorizontalHeaderLabels(
            [
                "Session ID",
                "Start Time",
                "End Time",
                "Duration",
                "Total Entries",
                "Total Exits",
                "Final Occupancy Status",
                "Session Status",
                "Actions",
            ]
        )
        rh = self.runs_table.horizontalHeader()
        rh.setSectionResizeMode(QHeaderView.ResizeToContents)
        rh.setSectionResizeMode(6, QHeaderView.Stretch)
        rh.setSectionResizeMode(8, QHeaderView.Fixed)
        self.runs_table.setColumnWidth(8, 255)
        self.runs_table.verticalHeader().setDefaultSectionSize(38)
        self.runs_table.verticalHeader().setVisible(False)
        self.runs_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.runs_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.runs_table.setAlternatingRowColors(True)
        self.runs_table.cellDoubleClicked.connect(lambda r, _c: self._open_session_detail_row(r))
        lay.addWidget(self.runs_table, 1)
        return tab

    def _build_entry_exit_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("Entry & Exit Visit History (Double-Click Snapshot Cell to Enlarge)"))
        hdr.addStretch()
        btn_entry_snap = QPushButton("View Entry Snapshot")
        btn_entry_snap.clicked.connect(lambda: self._view_snapshot("entry"))
        btn_exit_snap = QPushButton("View Exit Snapshot")
        btn_exit_snap.clicked.connect(lambda: self._view_snapshot("exit"))
        btn_reconcile = QPushButton("Reconcile Incomplete Visit")
        btn_reconcile.setObjectName("PrimaryButton")
        btn_reconcile.clicked.connect(self._reconcile_selected_visit)
        hdr.addWidget(btn_entry_snap)
        hdr.addWidget(btn_exit_snap)
        hdr.addWidget(btn_reconcile)
        lay.addLayout(hdr)

        self.sessions_table = QTableWidget(0, 11)
        self.sessions_table.setHorizontalHeaderLabels(
            [
                "S.No",
                "Session ID",
                "Person ID",
                "Entry Camera",
                "Exit Camera",
                "Entry Snapshot",
                "Exit Snapshot",
                "Entry Date & Time",
                "Exit Date & Time",
                "Dwell Time",
                "Visit Status",
            ]
        )
        self.sessions_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.sessions_table.horizontalHeader().setStretchLastSection(True)
        self.sessions_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.sessions_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.sessions_table.setAlternatingRowColors(True)
        self.sessions_table.verticalHeader().setVisible(False)
        self.sessions_table.cellDoubleClicked.connect(self._on_entry_exit_cell_dblclick)
        lay.addWidget(self.sessions_table, 1)
        return tab

    def _build_occupancy_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(8)

        self.occ_stats_lbl = QLabel("Current: 0 | Maximum: 0 | Average: 0.0 | Total Entries: 0 | Total Exits: 0")
        self.occ_stats_lbl.setStyleSheet(
            "font-weight: 700; color: #F8FAFC; background: #17243A; padding: 8px 12px; border: 1px solid #2A3F5F; border-radius: 6px;"
        )
        lay.addWidget(self.occ_stats_lbl)

        split = QSplitter(Qt.Vertical)
        tables_host = QWidget()
        t_row = QHBoxLayout(tables_host)
        t_row.setContentsMargins(0, 0, 0, 0)
        t_row.setSpacing(8)

        self.occ_granularity_combo = QComboBox()
        for g in ("Hourly Occupancy", "Daily Occupancy", "Weekly Occupancy", "Monthly Occupancy"):
            self.occ_granularity_combo.addItem(g, g)
        self.occ_granularity_combo.currentIndexChanged.connect(self._refresh_occupancy_table_only)

        tbl_card = QFrame()
        tbl_card.setObjectName("Card")
        tc_lay = QVBoxLayout(tbl_card)
        top_t = QHBoxLayout()
        top_t.addWidget(QLabel("Occupancy Period Breakdown:"))
        top_t.addWidget(self.occ_granularity_combo)
        top_t.addStretch()
        tc_lay.addLayout(top_t)
        self.occupancy_table = QTableWidget(0, 4)
        self.occupancy_table.setHorizontalHeaderLabels(["Period", "Samples", "Average Occupancy", "Maximum Occupancy"])
        self.occupancy_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.occupancy_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.occupancy_table.verticalHeader().setVisible(False)
        tc_lay.addWidget(self.occupancy_table)
        t_row.addWidget(tbl_card)
        split.addWidget(tables_host)

        charts_host = QWidget()
        cg = QGridLayout(charts_host)
        cg.setContentsMargins(0, 0, 0, 0)
        cg.setSpacing(8)
        for idx, ckey in enumerate(("hourly_occupancy", "daily_entry_exit", "daily_occupancy", "session_activity_comparison")):
            p = _ChartPanel(ckey)
            self._occ_chart_panels[ckey] = p
            cg.addWidget(p, idx // 2, idx % 2)
        split.addWidget(charts_host)
        split.setSizes([240, 420])
        lay.addWidget(split, 1)
        return tab

    def _build_person_activity_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        split = QSplitter(Qt.Vertical)

        top_card = QFrame()
        top_card.setObjectName("Card")
        tl = QVBoxLayout(top_card)
        tl.addWidget(QLabel("Permanent Person Activity Summary (Click Row to View Session-Wise Visit History)"))
        self.person_summary_table = QTableWidget(0, 8)
        self.person_summary_table.setHorizontalHeaderLabels(
            [
                "Person ID",
                "Reference Snapshot",
                "Total Visits",
                "First Entry",
                "Latest Entry",
                "Latest Exit",
                "Average Dwell Time",
                "Total Time Inside",
            ]
        )
        self.person_summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.person_summary_table.horizontalHeader().setStretchLastSection(True)
        self.person_summary_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.person_summary_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.person_summary_table.verticalHeader().setVisible(False)
        self.person_summary_table.cellClicked.connect(self._on_person_row_clicked)
        tl.addWidget(self.person_summary_table)
        split.addWidget(top_card)

        bot_card = QFrame()
        bot_card.setObjectName("Card")
        bl = QVBoxLayout(bot_card)
        self.person_detail_hdr = QLabel("Visit History for Selected Person")
        self.person_detail_hdr.setStyleSheet("font-weight: 700; color: #60A5FA;")
        bl.addWidget(self.person_detail_hdr)
        self.person_visits_table = QTableWidget(0, 7)
        self.person_visits_table.setHorizontalHeaderLabels(
            ["Session ID", "Entry Date & Time", "Exit Date & Time", "Dwell Time", "Visit Status", "Entry Snapshot", "Exit Snapshot"]
        )
        self.person_visits_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.person_visits_table.horizontalHeader().setStretchLastSection(True)
        self.person_visits_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.person_visits_table.verticalHeader().setVisible(False)
        self.person_visits_table.cellDoubleClicked.connect(self._on_person_visit_dblclick)
        bl.addWidget(self.person_visits_table)
        split.addWidget(bot_card)

        lay.addWidget(split)
        return tab

    def _build_camera_health_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        split = QSplitter(Qt.Vertical)

        tbl_card = QFrame()
        tbl_card.setObjectName("Card")
        tc_lay = QVBoxLayout(tbl_card)
        tc_lay.addWidget(QLabel("Camera Health & Connection Reliability (Derived From Actual Camera Connection Logs)"))
        self.camera_health_table = QTableWidget(0, 9)
        self.camera_health_table.setHorizontalHeaderLabels(
            [
                "Camera ID",
                "Camera Name",
                "Session ID",
                "Connection Status",
                "Total Downtime",
                "Disconnections",
                "Last Disconnection",
                "Last Reconnection",
                "Availability %",
            ]
        )
        self.camera_health_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.camera_health_table.horizontalHeader().setStretchLastSection(True)
        self.camera_health_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.camera_health_table.verticalHeader().setVisible(False)
        tc_lay.addWidget(self.camera_health_table)
        split.addWidget(tbl_card)

        self._health_chart_panel = _ChartPanel("camera_uptime_downtime")
        split.addWidget(self._health_chart_panel)
        split.setSizes([320, 280])
        lay.addWidget(split)
        return tab

    def _build_tampering_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Tampering Type:"))
        self.tamper_type_combo = QComboBox()
        self.tamper_type_combo.addItem("All Types", "")
        for t in ("Lens Obstruction", "Camera Blur", "Camera Displacement", "Camera Blackout", "Frozen Frame", "Frame Corruption"):
            self.tamper_type_combo.addItem(t, t)
        self.tamper_type_combo.currentIndexChanged.connect(self.refresh_data)
        bar.addWidget(self.tamper_type_combo)
        bar.addStretch()
        btn_ev = QPushButton("View Evidence Snapshot")
        btn_ev.setObjectName("PrimaryButton")
        btn_ev.clicked.connect(self._view_selected_tamper_evidence)
        bar.addWidget(btn_ev)
        lay.addLayout(bar)

        self.tampering_table = QTableWidget(0, 12)
        self.tampering_table.setHorizontalHeaderLabels(
            [
                "Event ID",
                "Session ID",
                "Camera ID",
                "Camera Name",
                "Tampering Type",
                "Detection Time",
                "Confirmation Time",
                "Duration",
                "Severity",
                "Recovery Time",
                "Event Status",
                "Evidence Snapshot",
            ]
        )
        self.tampering_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tampering_table.horizontalHeader().setStretchLastSection(True)
        self.tampering_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tampering_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.tampering_table.verticalHeader().setVisible(False)
        self.tampering_table.cellDoubleClicked.connect(lambda _r, _c: self._view_selected_tamper_evidence())
        lay.addWidget(self.tampering_table, 1)
        return tab

    def _build_suspicious_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Activity Type:"))
        self.activity_type_combo = QComboBox()
        self.activity_type_combo.addItem("All Activity Types", "")
        for act in (
            "Unknown Person",
            "Low Re-ID Confidence",
            "Identity Mismatch",
            "Unauthorized Entry",
            "Tailgating",
            "Excessive Waiting",
            "Excessive Dwell Time",
            "Occupancy Limit Violation",
            "Unusual Entry / Exit",
            "Camera Offline",
            "Crowd Threshold",
        ):
            self.activity_type_combo.addItem(act, act)
        self.activity_type_combo.currentIndexChanged.connect(self.refresh_data)
        bar.addWidget(self.activity_type_combo)
        bar.addStretch()
        btn_ack = QPushButton("Acknowledge Selected")
        btn_ack.clicked.connect(lambda: self._update_suspicious_status("Acknowledged"))
        btn_res = QPushButton("Resolve Selected")
        btn_res.setObjectName("PrimaryButton")
        btn_res.clicked.connect(lambda: self._update_suspicious_status("Resolved"))
        false_positive = QPushButton("False Positive")
        false_positive.clicked.connect(lambda: self._update_suspicious_status("False Positive"))
        bar.addWidget(false_positive)
        bar.addWidget(btn_ack)
        bar.addWidget(btn_res)
        lay.addLayout(bar)

        self.suspicious_table = QTableWidget(0, 12)
        self.suspicious_table.setHorizontalHeaderLabels(
            [
                "Event ID",
                "Session ID",
                "Rule ID",
                "Rule Name",
                "Activity Type",
                "Person ID",
                "Camera ID",
                "Detection Time",
                "Severity",
                "Description",
                "Evidence",
                "Event Status",
            ]
        )
        self.suspicious_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.suspicious_table.horizontalHeader().setStretchLastSection(True)
        self.suspicious_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.suspicious_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.suspicious_table.verticalHeader().setVisible(False)
        lay.addWidget(self.suspicious_table, 1)
        return tab

    def _build_analytics_charts_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        host = QWidget()
        grid = QGridLayout(host)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setSpacing(10)

        chart_keys = (
            "daily_entry_exit",
            "hourly_occupancy",
            "daily_occupancy",
            "person_visit_frequency",
            "avg_dwell_time",
            "camera_uptime_downtime",
            "tampering_distribution",
            "suspicious_by_severity",
            "security_events_over_time",
            "session_activity_comparison",
        )
        for idx, k in enumerate(chart_keys):
            panel = _ChartPanel(k)
            self._chart_panels[k] = panel
            grid.addWidget(panel, idx // 2, idx % 2)
        scroll.setWidget(host)
        return scroll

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
        b_lay.addWidget(btn_view)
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

    # ---------- Filter State & Actions ----------

    def _current_filter(self) -> ReportFilter:
        preset = str(self.date_preset_combo.currentData() or "All Dates")
        scope = str(self.session_scope_combo.currentData() or "All Sessions")
        run_id = self.session_combo.currentData()
        if run_id is None and self._selected_run_id is not None:
            run_id = self._selected_run_id
        return ReportFilter(
            date_preset=preset,
            date_from=self.date_from.date().toString("yyyy-MM-dd") if preset == "Custom Date Range" else None,
            date_to=self.date_to.date().toString("yyyy-MM-dd") if preset == "Custom Date Range" else None,
            session_scope=scope,
            run_id=int(run_id) if run_id is not None else None,
            session_status=str(self.session_status_combo.currentData() or "") or None,
            camera_id=int(self.camera_combo.currentData()) if self.camera_combo.currentData() is not None else None,
            person_id=int(self.person_combo.currentData()) if self.person_combo.currentData() is not None else None,
            person_search=self.search_edit.text().strip(),
            tampering_type=str(self.tamper_type_combo.currentData() or "") or None,
            severity=str(self.severity_combo.currentData() or "") or None,
            event_status=str(self.event_status_combo.currentData() or "") or None,
            activity_type=str(self.activity_type_combo.currentData() or "") or None,
        )

    def _sync_filter_dropdowns(self) -> None:
        # Sessions
        cur_run = self.session_combo.currentData()
        runs = self.coordinator.db.list_monitoring_runs(limit=200)
        self.session_combo.blockSignals(True)
        self.session_combo.clear()
        self.session_combo.addItem("All Sessions", None)
        for r in runs:
            code = r.session_code or f"SESS-{r.id:04d}"
            self.session_combo.addItem(f"{code} ({r.display_status})", r.id)
        if cur_run is not None:
            idx = self.session_combo.findData(cur_run)
            if idx >= 0:
                self.session_combo.setCurrentIndex(idx)
        elif self._selected_run_id is not None:
            idx = self.session_combo.findData(self._selected_run_id)
            if idx >= 0:
                self.session_combo.setCurrentIndex(idx)
        self.session_combo.blockSignals(False)

        # Cameras
        cur_cam = self.camera_combo.currentData()
        cams = self.coordinator.db.get_cameras(only_configured=False)
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        self.camera_combo.addItem("All Cameras", None)
        for c in cams:
            self.camera_combo.addItem(f"CAM-{c.id:02d}: {c.name}", c.id)
        if cur_cam is not None:
            idx = self.camera_combo.findData(cur_cam)
            if idx >= 0:
                self.camera_combo.setCurrentIndex(idx)
        self.camera_combo.blockSignals(False)

        # Persons
        cur_per = self.person_combo.currentData()
        persons = self.coordinator.person_db.list_persons(include_embeddings=False) if hasattr(self.coordinator, "person_db") else []
        self.person_combo.blockSignals(True)
        self.person_combo.clear()
        self.person_combo.addItem("All Persons", None)
        for p in persons:
            self.person_combo.addItem(p["person_label"], int(p["person_id"]))
        if cur_per is not None:
            idx = self.person_combo.findData(cur_per)
            if idx >= 0:
                self.person_combo.setCurrentIndex(idx)
        self.person_combo.blockSignals(False)

    def focus_session(self, run_id: int) -> None:
        self._selected_run_id = run_id
        self.session_scope_combo.setCurrentIndex(1)  # Specific Session
        self._sync_filter_dropdowns()
        idx = self.session_combo.findData(run_id)
        if idx >= 0:
            self.session_combo.setCurrentIndex(idx)
        self.run_filter_lbl.setText(f"Filtered to Session SESS-{run_id:04d}")
        self.refresh_data()

    def _on_date_preset_changed(self) -> None:
        custom = self.date_preset_combo.currentData() == "Custom Date Range"
        self.date_from.setEnabled(custom)
        self.date_to.setEnabled(custom)
        self.refresh_data()

    def _on_scope_changed(self) -> None:
        sc = self.session_scope_combo.currentData()
        if sc != "Specific Session":
            self._selected_run_id = None
            self.session_combo.setCurrentIndex(0)
            self.run_filter_lbl.setText("Showing: All Sessions")
        self.refresh_data()

    def _on_session_combo_changed(self) -> None:
        rid = self.session_combo.currentData()
        self._selected_run_id = int(rid) if rid is not None else None
        if self._selected_run_id is not None:
            self.session_scope_combo.blockSignals(True)
            self.session_scope_combo.setCurrentIndex(1)
            self.session_scope_combo.blockSignals(False)
            self.run_filter_lbl.setText(f"Filtered to SESS-{self._selected_run_id:04d}")
        else:
            self.run_filter_lbl.setText("Showing: All Sessions")
        self.refresh_data()

    def _clear_run_filter(self) -> None:
        self._selected_run_id = None
        self.session_scope_combo.setCurrentIndex(0)
        self.session_combo.setCurrentIndex(0)
        self.runs_table.clearSelection()
        self.run_filter_lbl.setText("Showing: All Sessions")
        self.refresh_data()

    def _on_category_combo_changed(self) -> None:
        idx = int(self.category_combo.currentData() or 0)
        if 0 <= idx < self.tabs.count():
            self.tabs.setCurrentIndex(idx)

    def _on_tab_changed(self, idx: int) -> None:
        if 0 <= idx < self.category_combo.count():
            self.category_combo.blockSignals(True)
            self.category_combo.setCurrentIndex(idx)
            self.category_combo.blockSignals(False)

    # ---------- Refresh ----------

    def refresh_data(self) -> None:
        self._sync_filter_dropdowns()
        flt = self._current_filter()

        kpis = self.analytics.get_summary_kpis(flt)
        self.kpi_entries.set_data(str(kpis["total_entries"]), "Confirmed entries")
        self.kpi_exits.set_data(str(kpis["total_exits"]), "Confirmed exits")
        self.kpi_occupancy.set_data(str(kpis["current_occupancy"]), "Inside vault")
        self.kpi_dwell.set_data(kpis["average_dwell_hms"], "Completed visits avg")
        self.kpi_tamper.set_data(str(kpis["total_tampering_events"]), "Camera tampering events")
        self.kpi_suspicious.set_data(str(kpis["total_suspicious_events"]), "Rule Engine events")
        self.kpi_sessions.set_data(str(kpis["total_sessions"]), "Sessions matching filters")

        # 1. Session History Table
        run_rows = self.analytics.get_session_history_rows(flt)
        self.runs_table.setRowCount(len(run_rows))
        for r, row in enumerate(run_rows):
            vals = [
                row["Session ID"],
                row["Start Time"],
                row["End Time"],
                row["Duration"],
                str(row["Total Entries"]),
                str(row["Total Exits"]),
                row["Final Occupancy Status"],
                row["Session Status"],
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.UserRole, row["run_id"])
                if c == 7:
                    st_up = val.upper()
                    color = (
                        "#4ADE80" if st_up == "ACTIVE"
                        else ("#F59E0B" if st_up == "INTERRUPTED" else ("#F87171" if "FAILED" in st_up else "#94A3B8"))
                    )
                    item.setForeground(QColor(color))
                self.runs_table.setItem(r, c, item)

            act_w = QWidget()
            al = QHBoxLayout(act_w)
            al.setContentsMargins(2, 2, 2, 2)
            al.setSpacing(4)
            rid = row["run_id"]
            b_det = QPushButton("Details")
            b_det.clicked.connect(lambda _c=False, sid=rid: self._open_session_detail(sid))
            b_rep = QPushButton("Filter")
            b_rep.clicked.connect(lambda _c=False, sid=rid: self.focus_session(sid))
            b_exp = QPushButton("Export")
            b_exp.clicked.connect(lambda _c=False, sid=rid: self._export_session_bundle(sid))
            for b in (b_det, b_rep, b_exp):
                b.setStyleSheet("padding: 2px 6px; font-size: 11px;")
                al.addWidget(b)
            self.runs_table.setCellWidget(r, 8, act_w)

        # 2. Entry & Exit Report
        ee_rows = self.analytics.get_entry_exit_rows(flt)
        self.sessions_table.setRowCount(len(ee_rows))
        for r, row in enumerate(ee_rows):
            vals = [
                str(row["S.No"]),
                row["Session ID"],
                row["Person ID"],
                row["Entry Camera"],
                row["Exit Camera"],
                Path(row["Entry Snapshot"]).name if row["Entry Snapshot"] else "--",
                Path(row["Exit Snapshot"]).name if row["Exit Snapshot"] else "--",
                row["Entry Date & Time"],
                row["Exit Date & Time"],
                row["Dwell Time"],
                row["Visit Status"],
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.UserRole, row["visit_id"])
                item.setData(Qt.UserRole + 1, row["Entry Snapshot"])
                item.setData(Qt.UserRole + 2, row["Exit Snapshot"])
                if c == 10:
                    if val == SessionStatus.INSIDE.value:
                        item.setForeground(QColor("#4ADE80"))
                    elif val in (SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value):
                        item.setForeground(QColor("#F59E0B"))
                self.sessions_table.setItem(r, c, item)

        # 3. Occupancy Report
        self._cached_occ = self.analytics.get_occupancy_report(flt)
        occ = self._cached_occ
        self.occ_stats_lbl.setText(
            f"Current Occupancy: {occ['current_occupancy']}   |   "
            f"Maximum Recorded: {occ['maximum_occupancy']}   |   "
            f"Average Occupancy: {occ['average_occupancy']:.2f}   |   "
            f"Total Entries: {occ['total_entries']}   |   "
            f"Total Exits: {occ['total_exits']}"
        )
        self._refresh_occupancy_table_only()

        # 4. Person Activity Report
        p_rep = self.analytics.get_person_activity_report(flt)
        self._cached_person_visits = p_rep["visits"]
        persons = p_rep["persons"]
        self.person_summary_table.setRowCount(len(persons))
        for r, p in enumerate(persons):
            vals = [
                p["Person ID"],
                Path(p["Reference Snapshot"]).name if p["Reference Snapshot"] else "--",
                str(p["Total Visits"]),
                p["First Entry"],
                p["Latest Entry"],
                p["Latest Exit"],
                p["Average Dwell Time"],
                p["Total Time Inside"],
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.UserRole, p["person_id"])
                self.person_summary_table.setItem(r, c, item)
        self._populate_person_visits_table(self._cached_person_visits)

        # 5. Camera Health Report
        health_rows = self.analytics.get_camera_health_report(flt)
        self.camera_health_table.setRowCount(len(health_rows))
        for r, row in enumerate(health_rows):
            vals = [
                row["Camera ID"],
                row["Camera Name"],
                row["Session ID"],
                row["Connection Status"],
                row["Total Downtime"],
                str(row["Number of Disconnections"]),
                row["Last Disconnection"],
                row["Last Reconnection"],
                row["Availability Percentage"],
            ]
            for c, val in enumerate(vals):
                self.camera_health_table.setItem(r, c, QTableWidgetItem(val))

        # 6. Camera Tampering Report
        tamper_rows = self.analytics.get_camera_tampering_report(flt)
        self.tampering_table.setRowCount(len(tamper_rows))
        for r, row in enumerate(tamper_rows):
            vals = [
                str(row["Event ID"]),
                row["Session ID"],
                row["Camera ID"],
                row["Camera Name"],
                row["Tampering Type"],
                row["Detection Time"],
                row["Confirmation Time"],
                row["Duration"],
                row["Severity"],
                row["Recovery Time"],
                row["Event Status"],
                Path(row["Evidence Snapshot"]).name if row["Evidence Snapshot"] else "--",
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.UserRole, row["Evidence Snapshot"])
                if c == 8:
                    item.setForeground(QColor("#F87171" if val == "CRITICAL" else "#FBBF24"))
                self.tampering_table.setItem(r, c, item)

        # 7. Suspicious Activity Report
        susp_rows = self.analytics.get_suspicious_activity_report(flt)
        self.suspicious_table.setRowCount(len(susp_rows))
        for r, row in enumerate(susp_rows):
            vals = [
                str(row["Event ID"]),
                row["Session ID"],
                row["Rule ID"],
                row["Rule Name"],
                row["Activity Type"],
                row["Person ID"],
                row["Camera ID"],
                row["Detection Time"],
                row["Severity"],
                row["Description"],
                Path(row["Evidence"]).name if row["Evidence"] else "--",
                row["Event Status"],
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.UserRole, row["event_id"])
                item.setData(Qt.UserRole + 1, row["Evidence"])
                if c == 8:
                    item.setForeground(QColor("#F87171" if val == "CRITICAL" else "#FBBF24"))
                self.suspicious_table.setItem(r, c, item)

        # 8. Charts (10 charts + Occupancy + Camera Health charts)
        datasets = self.analytics.get_all_chart_datasets(flt)
        self._cached_chart_datasets = datasets
        for k, panel in self._chart_panels.items():
            panel.render(datasets.get(k, {"title": k, "labels": []}))
        for k, panel in self._occ_chart_panels.items():
            panel.render(datasets.get(k, {"title": k, "labels": []}))
        if self._health_chart_panel is not None:
            self._health_chart_panel.render(datasets.get("camera_uptime_downtime", {"title": "Camera Uptime", "labels": []}))

        # 9. Final Event Report
        self._refresh_identity_reports()

    def refresh_if_changed(self) -> None:
        runs = self.coordinator.db.list_monitoring_runs(limit=5)
        sessions = self.coordinator.db.list_sessions(limit=5)
        tampering = self.coordinator.db.list_tampering_events(limit=5)
        sec = self.coordinator.db.list_security_events(limit=5)
        reports = self.coordinator.person_db.list_identity_reports(limit=5) if hasattr(self.coordinator, "person_db") else []
        sig = (
            tuple((r.id, r.status, r.vault_entries_count, r.vault_exits_count) for r in runs),
            tuple((s.id, s.status, s.exit_time) for s in sessions),
            tuple((t.id, t.event_status) for t in tampering),
            tuple((se.id, se.event_status) for se in sec),
            tuple((rep["id"], rep["person_label"], rep["quality_score"], rep["identity_verification_status"]) for rep in reports),
        )
        if sig != self._last_reports_sig:
            self._last_reports_sig = sig
            self.refresh_data()

    def _refresh_occupancy_table_only(self) -> None:
        occ = getattr(self, "_cached_occ", None)
        if not occ:
            return
        gran = str(self.occ_granularity_combo.currentData() or "Hourly Occupancy")
        key_map = {
            "Hourly Occupancy": ("hourly_rows", "Hour"),
            "Daily Occupancy": ("daily_rows", "Date"),
            "Weekly Occupancy": ("weekly_rows", "Week"),
            "Monthly Occupancy": ("monthly_rows", "Month"),
        }
        row_key, col_lbl = key_map.get(gran, ("hourly_rows", "Hour"))
        rows = occ.get(row_key, [])
        self.occupancy_table.setHorizontalHeaderLabels([col_lbl, "Samples", "Average Occupancy", "Maximum Occupancy"])
        self.occupancy_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            self.occupancy_table.setItem(r, 0, QTableWidgetItem(str(row.get(col_lbl, ""))))
            self.occupancy_table.setItem(r, 1, QTableWidgetItem(str(row.get("Samples", 0))))
            self.occupancy_table.setItem(r, 2, QTableWidgetItem(str(row.get("Average Occupancy", 0.0))))
            self.occupancy_table.setItem(r, 3, QTableWidgetItem(str(row.get("Maximum Occupancy", 0))))

    def _populate_person_visits_table(self, visits: list[dict[str, Any]]) -> None:
        self.person_visits_table.setRowCount(len(visits))
        for r, v in enumerate(visits):
            vals = [
                v["Session ID"],
                v["Entry Date & Time"],
                v["Exit Date & Time"],
                v["Dwell Time"],
                v["Visit Status"],
                Path(v["Entry Snapshot"]).name if v["Entry Snapshot"] else "--",
                Path(v["Exit Snapshot"]).name if v["Exit Snapshot"] else "--",
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setData(Qt.UserRole + 1, v["Entry Snapshot"])
                item.setData(Qt.UserRole + 2, v["Exit Snapshot"])
                self.person_visits_table.setItem(r, c, item)

    def _on_person_row_clicked(self, row: int, _col: int) -> None:
        item = self.person_summary_table.item(row, 0)
        if not item:
            return
        pid = item.data(Qt.UserRole)
        p_txt = item.text()
        filtered = [v for v in getattr(self, "_cached_person_visits", []) if v.get("person_id") == pid]
        self.person_detail_hdr.setText(f"Session-Wise Visit History for {p_txt} ({len(filtered)} visit(s))")
        self._populate_person_visits_table(filtered)

    def _on_person_visit_dblclick(self, row: int, col: int) -> None:
        item = self.person_visits_table.item(row, 0)
        if not item:
            return
        p = item.data(Qt.UserRole + 2) if col == 6 else item.data(Qt.UserRole + 1)
        if p and Path(str(p)).is_file():
            SnapshotPreviewDialog(str(p), f"Visit Snapshot | {self.person_visits_table.item(row, 0).text()}", self).exec()

    # ---------- Drilldown & Snapshot Actions ----------

    def _open_session_detail_row(self, row: int) -> None:
        item = self.runs_table.item(row, 0)
        if item and item.data(Qt.UserRole) is not None:
            self._open_session_detail(int(item.data(Qt.UserRole)))

    def _open_session_detail(self, run_id: int) -> None:
        detail = self.analytics.get_session_detail(run_id)
        if detail:
            SessionDetailDialog(detail, self).exec()

    def _resolve_selected_interrupted(self) -> None:
        row = self.runs_table.currentRow()
        if row < 0:
            return
        item = self.runs_table.item(row, 0)
        if not item:
            return
        rid = int(item.data(Qt.UserRole))
        self.coordinator.db.resolve_interrupted_run(rid, close_as_completed=True, note="Closed by operator in Session History")
        self.refresh_data()

    def _on_entry_exit_cell_dblclick(self, row: int, col: int) -> None:
        self._view_snapshot("exit" if col == 6 else "entry", row=row)

    def _view_snapshot(self, which: str, row: int | None = None) -> None:
        r = self.sessions_table.currentRow() if row is None else row
        if r < 0:
            return
        item = self.sessions_table.item(r, 0)
        if not item:
            return
        path = item.data(Qt.UserRole + 1) if which == "entry" else item.data(Qt.UserRole + 2)
        if not path or not Path(str(path)).is_file():
            QMessageBox.information(self, "Snapshot", f"No {which} snapshot stored for this visit.")
            return
        meta = f"{self.sessions_table.item(r, 1).text()} | {self.sessions_table.item(r, 2).text()} | {which.upper()}"
        SnapshotPreviewDialog(str(path), meta, self).exec()

    def _reconcile_selected_visit(self) -> None:
        r = self.sessions_table.currentRow()
        if r < 0:
            return
        item = self.sessions_table.item(r, 0)
        if not item or item.data(Qt.UserRole) is None:
            return
        vid = int(item.data(Qt.UserRole))
        self.coordinator.db.reconcile_session(vid, target_status=SessionStatus.RECONCILED.value)
        self.refresh_data()

    def _view_selected_tamper_evidence(self) -> None:
        r = self.tampering_table.currentRow()
        if r < 0:
            return
        item = self.tampering_table.item(r, 0)
        path = item.data(Qt.UserRole) if item else ""
        if not path or not Path(str(path)).is_file():
            QMessageBox.information(self, "Tampering Evidence", "No evidence snapshot file stored for this event.")
            return
        meta = f"Tampering #{self.tampering_table.item(r, 0).text()} | {self.tampering_table.item(r, 4).text()}"
        SnapshotPreviewDialog(str(path), meta, self).exec()

    def _update_suspicious_status(self, new_status: str) -> None:
        r = self.suspicious_table.currentRow()
        if r < 0:
            return
        item = self.suspicious_table.item(r, 0)
        if item and item.data(Qt.UserRole) is not None:
            self.coordinator.db.update_security_event_status(int(item.data(Qt.UserRole)), new_status)
            self.refresh_data()

    # ---------- Final Event Report Helpers ----------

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
                        item.setForeground(QColor("#FBBF24"))
                    elif "MATCHED" in v or "MANUALLY" in v:
                        item.setForeground(QColor("#4ADE80"))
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

    # ---------- Exports (CSV, Real .xlsx, PDF with Charts/Snapshots, Print) ----------

    def _collect_export_payload(self, override_run_id: int | None = None) -> dict[str, Any]:
        flt = self._current_filter()
        if override_run_id is not None:
            flt = ReportFilter(
                date_preset="All Dates",
                session_scope="Specific Session",
                run_id=override_run_id,
            )
        kpis = self.analytics.get_summary_kpis(flt)
        session_rows = self.analytics.get_session_history_rows(flt)
        ee_rows = self.analytics.get_entry_exit_rows(flt)
        p_rep = self.analytics.get_person_activity_report(flt)["persons"]
        health_rows = self.analytics.get_camera_health_report(flt)
        tamper_rows = self.analytics.get_camera_tampering_report(flt)
        susp_rows = self.analytics.get_suspicious_activity_report(flt)
        datasets = self.analytics.get_all_chart_datasets(flt)

        # Render chart PNGs cleanly via thread-safe Figure/Agg
        chart_pngs: list[tuple[str, bytes]] = []
        for ck in ("daily_entry_exit", "hourly_occupancy", "camera_uptime_downtime", "session_activity_comparison"):
            ds = datasets.get(ck)
            if ds:
                fig = Figure(figsize=(6.4, 2.6), dpi=120)
                render_chart_to_figure(fig, ds, ck)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
                chart_pngs.append((ds.get("title", ck), buf.getvalue()))

        snap_pairs: list[tuple[str, str]] = []
        for r in ee_rows[:8]:
            if r.get("Entry Snapshot"):
                snap_pairs.append((f"{r['Session ID']} {r['Person ID']} Entry ({r['Entry Date & Time']})", str(r["Entry Snapshot"])))
            if r.get("Exit Snapshot"):
                snap_pairs.append((f"{r['Session ID']} {r['Person ID']} Exit ({r['Exit Date & Time']})", str(r["Exit Snapshot"])))

        metadata = {
            "Session Scope": f"SESS-{flt.run_id:04d}" if flt.run_id else flt.session_scope,
            "Date Filter": flt.date_preset,
            "Camera": f"CAM-{flt.camera_id:02d}" if flt.camera_id else "All",
            "Person": flt.person_search or (f"Person {flt.person_id}" if flt.person_id else "All"),
        }
        return {
            "flt": flt,
            "metadata": metadata,
            "kpis": {
                "Total Entries": kpis["total_entries"],
                "Total Exits": kpis["total_exits"],
                "Current Occupancy": kpis["current_occupancy"],
                "Avg Dwell Time": kpis["average_dwell_hms"],
                "Tampering Events": kpis["total_tampering_events"],
                "Suspicious Activity": kpis["total_suspicious_events"],
                "Sessions": kpis["total_sessions"],
            },
            "sheets": {
                "Session_History": session_rows,
                "Entry_Exit": ee_rows,
                "Person_Activity": p_rep,
                "Camera_Health": health_rows,
                "Camera_Tampering": tamper_rows,
                "Suspicious_Activity": susp_rows,
            },
            "chart_pngs": chart_pngs,
            "snapshot_paths": snap_pairs,
        }

    def _active_tab_records(self, payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
        tab_idx = self.tabs.currentIndex()
        mapping = [
            ("Session_History", payload["sheets"]["Session_History"]),
            ("Entry_Exit", payload["sheets"]["Entry_Exit"]),
            ("Occupancy_Daily", self.analytics.get_occupancy_report(payload["flt"])["daily_rows"]),
            ("Person_Activity", payload["sheets"]["Person_Activity"]),
            ("Camera_Health", payload["sheets"]["Camera_Health"]),
            ("Camera_Tampering", payload["sheets"]["Camera_Tampering"]),
            ("Suspicious_Activity", payload["sheets"]["Suspicious_Activity"]),
            ("Session_History", payload["sheets"]["Session_History"]),
            ("Final_Event_Report", self._filtered_identity_reports()),
        ]
        if 0 <= tab_idx < len(mapping):
            return mapping[tab_idx]
        return ("Session_History", payload["sheets"]["Session_History"])

    def export_report_to_file(self, path: Path, fmt: str, override_run_id: int | None = None) -> None:
        """Export filtered report synchronously or from background thread in CSV / XLSX / XLS / PDF."""
        payload = self._collect_export_payload(override_run_id=override_run_id)
        f = fmt.lower()
        if f == "csv":
            _name, recs = self._active_tab_records(payload)
            path.write_bytes(records_to_csv_bytes(recs))
        elif f == "xlsx":
            path.write_bytes(records_to_xlsx_bytes(payload["sheets"], metadata=payload["metadata"]))
        elif f == "xls":
            _name, recs = self._active_tab_records(payload)
            path.write_bytes(records_to_excel_xml_bytes(recs, sheet_name="VaultGuardReport"))
        elif f == "pdf":
            sections = [
                ("Session History", payload["sheets"]["Session_History"]),
                ("Entry & Exit Report", payload["sheets"]["Entry_Exit"]),
                ("Camera Health Report", payload["sheets"]["Camera_Health"]),
                ("Camera Tampering Report", payload["sheets"]["Camera_Tampering"]),
                ("Suspicious Activity Report", payload["sheets"]["Suspicious_Activity"]),
            ]
            generate_pdf_report_bytes(
                report_title="Security & Occupancy Analytics Report",
                metadata=payload["metadata"],
                kpis=payload["kpis"],
                sections=sections,
                chart_pngs=payload["chart_pngs"],
                snapshot_paths=payload["snapshot_paths"],
                out_path=path,
            )

    def _run_background_export(self, path: str, fmt: str, override_run_id: int | None = None) -> None:
        def _job() -> None:
            try:
                self.export_report_to_file(Path(path), fmt, override_run_id=override_run_id)
                self._export_finished.emit(True, f"Exported {fmt.upper()} report successfully to:\n{path}")
            except Exception as exc:
                self._export_finished.emit(False, f"Export failed: {exc}")

        self._export_pool.submit(_job)

    def _on_export_done(self, ok: bool, msg: str) -> None:
        if self.isVisible():
            if ok:
                QMessageBox.information(self, f"{APP_NAME} — Export Complete", msg)
            else:
                QMessageBox.warning(self, f"{APP_NAME} — Export Error", msg)

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, f"{APP_NAME} — Export CSV", "vaultguard_report.csv", "CSV Files (*.csv)")
        if path:
            self._run_background_export(path, "csv")

    def _export_xlsx(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, f"{APP_NAME} — Export Excel", "vaultguard_analytics_report.xlsx", "Excel Workbook (*.xlsx)")
        if path:
            self._run_background_export(path, "xlsx")

    def _export_pdf(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, f"{APP_NAME} — Export PDF", "vaultguard_security_report.pdf", "PDF Files (*.pdf)")
        if path:
            self._run_background_export(path, "pdf")

    def _export_session_bundle(self, run_id: int) -> None:
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            f"{APP_NAME} — Export Session SESS-{run_id:04d} Report",
            f"vaultguard_SESS-{run_id:04d}_report.pdf",
            "PDF Report (*.pdf);;Excel Workbook (*.xlsx);;CSV File (*.csv)",
        )
        if not path:
            return
        ext = Path(path).suffix.lower().lstrip(".")
        if ext not in ("pdf", "xlsx", "csv"):
            ext = "xlsx" if "xlsx" in selected_filter else ("csv" if "csv" in selected_filter else "pdf")
        self._run_background_export(path, ext, override_run_id=run_id)

    def _print_report(self) -> None:
        try:
            from PySide6.QtGui import QTextDocument
            from PySide6.QtPrintSupport import QPrintDialog, QPrinter

            printer = QPrinter(QPrinter.HighResolution)
            dlg = QPrintDialog(printer, self)
            if dlg.exec() != QDialog.Accepted:
                return
            payload = self._collect_export_payload()
            sec_name, recs = self._active_tab_records(payload)
            html_rows = "".join(
                "<tr>" + "".join(f"<td>{v}</td>" for v in r.values()) + "</tr>"
                for r in recs[:200]
            )
            headers_html = "".join(f"<th>{k}</th>" for k in (recs[0].keys() if recs else ["Status"]))
            doc = QTextDocument()
            doc.setHtml(
                f"<h2>VaultGuard AI — {sec_name}</h2>"
                f"<p>{' | '.join(f'{k}: {v}' for k, v in payload['kpis'].items())}</p>"
                f"<table border='1' cellspacing='0' cellpadding='4'><tr>{headers_html}</tr>{html_rows}</table>"
            )
            doc.print_(printer)
        except Exception as exc:
            QMessageBox.warning(self, f"{APP_NAME} — Print Error", f"Unable to print report: {exc}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._export_pool.shutdown(wait=False)
        super().closeEvent(event)
