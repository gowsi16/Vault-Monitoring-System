"""VaultGuard AI Security Rule Engine configuration page."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.events.rule_engine import RULE_CATALOG
from vault_monitor.ui.branding import APP_NAME, build_page_header, get_vaultguard_icon
from vault_monitor.ui.theme import APP_QSS


class RulesView(QWidget):
    """Dark-navy Rule Engine page for thresholds, policy toggles, and configured security rules."""

    def __init__(self, coordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self.engine = coordinator.rule_engine
        self.setWindowTitle(f"{APP_NAME} — Rule Engine")
        self.setWindowIcon(get_vaultguard_icon())
        self.setStyleSheet(APP_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        root.addWidget(build_page_header("Rule Engine", "Security Policy Configuration, Occupancy Limits & Suspicious Activity Rules"))

        from .camera_policies import policy_buttons
        root.addLayout(policy_buttons(coordinator, self))
        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        # Left Card: Threshold & Occupancy Policies
        thresh_card = QFrame()
        thresh_card.setObjectName("Card")
        t_lay = QVBoxLayout(thresh_card)
        t_lay.setContentsMargins(14, 12, 14, 12)
        t_lay.setSpacing(8)
        t_hdr = QLabel("Thresholds & Limits")
        t_hdr.setStyleSheet("font-weight: 700; font-size: 13px; color: #F8FAFC;")
        t_lay.addWidget(t_hdr)

        form = QFormLayout()
        self.crowd = QSpinBox()
        self.crowd.setRange(1, 100)
        self.duration = QDoubleSpinBox()
        self.duration.setRange(1, 86400)
        self.maximum = QSpinBox()
        self.maximum.setRange(0, 10000)
        self.dwell = QDoubleSpinBox()
        self.dwell.setRange(1, 86400)
        self.waiting = QDoubleSpinBox()
        self.waiting.setRange(5, 86400)
        self.tailgate_win = QDoubleSpinBox()
        self.tailgate_win.setRange(0.5, 60.0)
        self.low_reid_thr = QDoubleSpinBox()
        self.low_reid_thr.setRange(0.10, 0.95)
        self.low_reid_thr.setSingleStep(0.05)

        for label, widget in (
            ("Crowd threshold (people):", self.crowd),
            ("Crowd duration (s):", self.duration),
            ("Maximum occupancy (0 disables):", self.maximum),
            ("Excessive dwell time (s):", self.dwell),
            ("Excessive outside waiting (s):", self.waiting),
            ("Tailgating window (s):", self.tailgate_win),
            ("Low Re-ID similarity cutoff:", self.low_reid_thr),
        ):
            form.addRow(label, widget)
        t_lay.addLayout(form)
        top_row.addWidget(thresh_card, 1)

        # Right Card: Rule Policy Enables
        pol_card = QFrame()
        pol_card.setObjectName("Card")
        p_lay = QVBoxLayout(pol_card)
        p_lay.setContentsMargins(14, 12, 14, 12)
        p_lay.setSpacing(6)
        p_hdr = QLabel("Suspicious Activity Detection Policies")
        p_hdr.setStyleSheet("font-weight: 700; font-size: 13px; color: #F8FAFC;")
        p_lay.addWidget(p_hdr)

        self.unknown_person = QCheckBox("Alert on Unknown Person Entry")
        self.low_reid_chk = QCheckBox("Alert on Low Re-ID Confidence")
        self.identity_mismatch = QCheckBox("Alert on Identity Mismatch")
        self.unauthorized_entry = QCheckBox("Alert on Unauthorized Entry")
        self.tailgating = QCheckBox("Alert on Tailgating")
        self.unknown_exit = QCheckBox("Alert on Unusual / Unmatched Exit")
        self.camera_offline = QCheckBox("Alert on Camera Offline")
        self.unusual_movement = QCheckBox("Alert on Unusual Entry / Exit Movement")
        for chk in (
            self.unknown_person,
            self.low_reid_chk,
            self.identity_mismatch,
            self.unauthorized_entry,
            self.tailgating,
            self.unknown_exit,
            self.camera_offline,
            self.unusual_movement,
        ):
            p_lay.addWidget(chk)
        p_lay.addStretch(1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #4ADE80; font-size: 12px;")
        btn_row.addWidget(self.status_lbl)
        self.save_btn = QPushButton("Save Security Rules")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.clicked.connect(self.save)
        btn_row.addWidget(self.save_btn)
        p_lay.addLayout(btn_row)
        top_row.addWidget(pol_card, 1)
        root.addLayout(top_row)

        # Active Rule Catalog Table
        cat_card = QFrame()
        cat_card.setObjectName("Card")
        c_lay = QVBoxLayout(cat_card)
        c_lay.setContentsMargins(14, 10, 14, 10)
        c_lay.setSpacing(6)
        c_lbl = QLabel("Configured Rule Engine Catalog")
        c_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #F8FAFC;")
        c_lay.addWidget(c_lbl)

        self.rules_table = QTableWidget(0, 4)
        self.rules_table.setHorizontalHeaderLabels(["Rule ID", "Rule Name", "Activity Type", "Policy Status"])
        self.rules_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.rules_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.rules_table.setAlternatingRowColors(True)
        self.rules_table.verticalHeader().setVisible(False)
        c_lay.addWidget(self.rules_table, 1)
        root.addWidget(cat_card, 1)

        self.load()

    def load(self) -> None:
        s = self.engine.settings
        self.crowd.setValue(s.crowd_threshold)
        self.duration.setValue(s.crowd_duration_seconds)
        self.maximum.setValue(s.maximum_occupancy)
        self.dwell.setValue(s.excessive_dwell_seconds)
        self.waiting.setValue(getattr(s, "excessive_waiting_seconds", 60.0))
        self.tailgate_win.setValue(getattr(s, "tailgating_window_seconds", 3.0))
        self.low_reid_thr.setValue(getattr(s, "low_reid_threshold", 0.60))
        self.unknown_person.setChecked(getattr(s, "unknown_person_enabled", True))
        self.low_reid_chk.setChecked(getattr(s, "low_reid_confidence_enabled", True))
        self.identity_mismatch.setChecked(getattr(s, "identity_mismatch_enabled", True))
        self.unauthorized_entry.setChecked(getattr(s, "unauthorized_entry_enabled", True))
        self.tailgating.setChecked(getattr(s, "tailgating_enabled", True))
        self.unknown_exit.setChecked(s.unknown_exit_enabled)
        self.camera_offline.setChecked(s.camera_offline_enabled)
        self.unusual_movement.setChecked(getattr(s, "unusual_movement_enabled", True))
        self._refresh_catalog()

    def _refresh_catalog(self) -> None:
        s = self.engine.settings
        enabled_map = {
            "R-01": s.unknown_person_enabled,
            "R-02": s.low_reid_confidence_enabled,
            "R-03": s.identity_mismatch_enabled,
            "R-04": s.unauthorized_entry_enabled,
            "R-05": s.tailgating_enabled,
            "R-06": s.excessive_waiting_seconds > 0,
            "R-07": s.excessive_dwell_seconds > 0,
            "R-08": s.maximum_occupancy > 0,
            "R-09": s.unusual_movement_enabled or s.unknown_exit_enabled,
            "R-10": s.camera_offline_enabled,
            "R-11": s.crowd_threshold > 0,
        }
        self.rules_table.setRowCount(len(RULE_CATALOG))
        for r, (rid, rname, act, _cat) in enumerate(RULE_CATALOG):
            is_on = enabled_map.get(rid, True)
            self.rules_table.setItem(r, 0, QTableWidgetItem(rid))
            self.rules_table.setItem(r, 1, QTableWidgetItem(rname))
            self.rules_table.setItem(r, 2, QTableWidgetItem(act))
            self.rules_table.setItem(r, 3, QTableWidgetItem("Enabled" if is_on else "Disabled"))

    def save(self) -> None:
        self.engine.save(
            {
                "crowd_threshold": self.crowd.value(),
                "crowd_duration_seconds": self.duration.value(),
                "maximum_occupancy": self.maximum.value(),
                "excessive_dwell_seconds": self.dwell.value(),
                "excessive_waiting_seconds": self.waiting.value(),
                "tailgating_window_seconds": self.tailgate_win.value(),
                "low_reid_threshold": round(self.low_reid_thr.value(), 2),
                "unknown_person_enabled": self.unknown_person.isChecked(),
                "low_reid_confidence_enabled": self.low_reid_chk.isChecked(),
                "identity_mismatch_enabled": self.identity_mismatch.isChecked(),
                "unauthorized_entry_enabled": self.unauthorized_entry.isChecked(),
                "tailgating_enabled": self.tailgating.isChecked(),
                "unknown_exit_enabled": self.unknown_exit.isChecked(),
                "camera_offline_enabled": self.camera_offline.isChecked(),
                "unusual_movement_enabled": self.unusual_movement.isChecked(),
            }
        )
        self._refresh_catalog()
        self.status_lbl.setText("Security rules saved.")
        if self.isVisible():
            QMessageBox.information(self, f"{APP_NAME} — Rule Engine", "Security rules saved successfully.")
