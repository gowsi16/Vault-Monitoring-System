"""Model Manager Page — 9-stage pipeline controls, dependency warnings, model validation, replacement & rollback."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import yaml
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.model_manager.pipeline_controller import PipelineStageController, StageRuntimeSnapshot
from vault_monitor.model_manager.testing import preview
from vault_monitor.ui.branding import APP_NAME, build_page_header
from vault_monitor.ui.theme import APP_QSS
from vault_monitor.ui.widgets.stat_card import status_pill_style


class StageDependencyConfirmDialog(QDialog):
    """Explicit confirmation dialog shown before disabling a critical upstream pipeline stage."""

    def __init__(
        self,
        stage_name: str,
        dependents: list[str],
        impact_text: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Confirm Stage Disable")
        self.setMinimumWidth(480)
        self.setStyleSheet(APP_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        hdr = QLabel(f"Disable Critical Stage: {stage_name}")
        hdr.setStyleSheet("font-size: 15px; font-weight: 700; color: #FBBF24;")
        root.addWidget(hdr)

        deps_txt = "\n".join(f"• {d}" for d in dependents) if dependents else "• No downstream stages"
        dep_lbl = QLabel(f"Affected Dependent Stages & Capabilities:\n{deps_txt}")
        dep_lbl.setWordWrap(True)
        dep_lbl.setStyleSheet("color: #F8FAFC; background: #111C2E; padding: 10px; border: 1px solid #2A3F5F; border-radius: 6px;")
        root.addWidget(dep_lbl)

        imp_lbl = QLabel(f"Expected Impact:\n{impact_text}")
        imp_lbl.setWordWrap(True)
        imp_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        root.addWidget(imp_lbl)

        self.disable_deps_chk = QCheckBox("Also disable affected dependent pipeline stages")
        self.disable_deps_chk.setChecked(False)
        if not dependents or all(" " not in d or not d[:2].isdigit() for d in dependents):
            self.disable_deps_chk.setVisible(False)
        root.addWidget(self.disable_deps_chk)

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        confirm_btn = QPushButton("Confirm")
        confirm_btn.setObjectName("DangerButton")
        confirm_btn.clicked.connect(self.accept)
        btns.addWidget(cancel_btn)
        btns.addWidget(confirm_btn)
        root.addLayout(btns)


class ModelView(QWidget):
    """Structured 9-stage Model Manager with per-stage Enable/Disable, validation, safe replacement & rollback."""

    done = Signal(str)
    frame = Signal(object, str)

    def __init__(self, manager=None, coordinator=None) -> None:
        super().__init__()
        self.manager = manager
        self.coordinator = coordinator or (getattr(manager, "system", None) if manager is not None else None)
        self.controller: PipelineStageController | None = (
            getattr(self.coordinator, "pipeline_controller", None) if self.coordinator is not None else None
        )
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.cancel = threading.Event()
        self.done.connect(self.finish)
        self.frame.connect(self.show_frame)
        self.path = ""
        self._selected_stage_key: str = "person_detection"
        self._staged_model_path: str = ""
        self._change_mode: bool = False
        self._toggle_buttons: dict[str, QPushButton] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        root.addWidget(
            build_page_header(
                "Model Manager",
                "9-Stage AI Pipeline Controls, Runtime Verification, Safe Model Replacement & Rollback",
            )
        )

        if self.coordinator:
            from .camera_policies import model_assignments
            assignments = QPushButton("Camera model assignments")
            assignments.clicked.connect(lambda: model_assignments(self.coordinator, self))
            root.addWidget(assignments)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # ---- Tab 0: Required 9-Stage Pipeline Management ----
        stage_tab = QWidget()
        st_lay = QVBoxLayout(stage_tab)
        st_lay.setContentsMargins(10, 10, 10, 10)
        st_lay.setSpacing(10)

        self.pipeline_table = QTableWidget(0, 6)
        self.pipeline_table.setHorizontalHeaderLabels(
            ["Steps", "Name", "Purpose", "Model", "Status", "Enable / Disable"]
        )
        self.pipeline_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.pipeline_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.pipeline_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.pipeline_table.setAlternatingRowColors(True)
        self.pipeline_table.verticalHeader().setVisible(False)
        self.pipeline_table.verticalHeader().setDefaultSectionSize(38)
        ph = self.pipeline_table.horizontalHeader()
        ph.setSectionResizeMode(0, QHeaderView.Fixed)
        self.pipeline_table.setColumnWidth(0, 62)
        ph.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        ph.setSectionResizeMode(2, QHeaderView.Stretch)
        ph.setSectionResizeMode(3, QHeaderView.Stretch)
        ph.setSectionResizeMode(4, QHeaderView.Fixed)
        self.pipeline_table.setColumnWidth(4, 148)
        ph.setSectionResizeMode(5, QHeaderView.Fixed)
        self.pipeline_table.setColumnWidth(5, 130)
        self.pipeline_table.cellClicked.connect(self._on_stage_row_clicked)
        st_lay.addWidget(self.pipeline_table, 1)

        # Model Change, Browse, Validation & Rollback Inspector Card
        insp = QFrame()
        insp.setObjectName("Card")
        i_lay = QVBoxLayout(insp)
        i_lay.setContentsMargins(14, 12, 14, 12)
        i_lay.setSpacing(8)

        insp_hdr = QHBoxLayout()
        self.insp_title_lbl = QLabel("Stage Inspector: 01 Person Detection")
        self.insp_title_lbl.setStyleSheet("font-weight: 700; font-size: 14px; color: #F8FAFC;")
        self.insp_load_pill = QLabel("Not Loaded")
        self.insp_load_pill.setStyleSheet(status_pill_style("Not Loaded"))
        insp_hdr.addWidget(self.insp_title_lbl)
        insp_hdr.addStretch()
        insp_hdr.addWidget(QLabel("Load State:"))
        insp_hdr.addWidget(self.insp_load_pill)
        i_lay.addLayout(insp_hdr)

        form = QFormLayout()
        form.setSpacing(6)
        self.cur_model_edit = QLineEdit()
        self.cur_model_edit.setReadOnly(True)

        sel_row = QHBoxLayout()
        self.sel_path_edit = QLineEdit()
        self.sel_path_edit.setPlaceholderText("Select model file (.onnx, .pt, .pth, .engine) or algorithm...")
        self.sel_path_edit.setReadOnly(True)
        self.algo_combo = QComboBox()
        self.algo_combo.setVisible(False)
        self.btn_browse = QPushButton("Browse")
        self.btn_browse.clicked.connect(self._browse_model)
        sel_row.addWidget(self.sel_path_edit, 1)
        sel_row.addWidget(self.algo_combo)
        sel_row.addWidget(self.btn_browse)

        self.prev_model_lbl = QLabel("None")
        self.prev_model_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")

        form.addRow("Current Model Name:", self.cur_model_edit)
        form.addRow("Selected Model Path:", sel_row)
        form.addRow("Previous Model:", self.prev_model_lbl)
        i_lay.addLayout(form)

        act_row = QHBoxLayout()
        self.btn_change_model = QPushButton("Change Model")
        self.btn_change_model.setObjectName("PrimaryButton")
        self.btn_change_model.clicked.connect(self._enter_change_mode)
        self.btn_test_model = QPushButton("Test Model")
        self.btn_test_model.clicked.connect(self._test_selected_model)
        self.btn_save_model = QPushButton("Save")
        self.btn_save_model.setObjectName("SuccessButton")
        self.btn_save_model.clicked.connect(self._save_selected_model)
        self.btn_cancel_model = QPushButton("Cancel")
        self.btn_cancel_model.clicked.connect(self._cancel_change_mode)
        self.btn_rollback_model = QPushButton("Rollback to Previous Model")
        self.btn_rollback_model.clicked.connect(self._rollback_stage)
        for b in (
            self.btn_change_model,
            self.btn_test_model,
            self.btn_save_model,
            self.btn_cancel_model,
            self.btn_rollback_model,
        ):
            act_row.addWidget(b)
        act_row.addStretch()
        i_lay.addLayout(act_row)

        self.stage_status_lbl = QLabel("Select any pipeline stage above to toggle or manage its model.")
        self.stage_status_lbl.setWordWrap(True)
        self.stage_status_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        i_lay.addWidget(self.stage_status_lbl)

        st_lay.addWidget(insp)
        self.tabs.addTab(stage_tab, "Pipeline Stages")

        # ---- Legacy / ONNX Registry, Hardware, Test & Compare, Logs Tabs ----
        self.table = QTableWidget(4, 9)
        self.table.setHorizontalHeaderLabels(
            ["ID / name", "Type", "Status", "Enabled", "Provider", "Input", "Last load UTC", "File", "Time ms"]
        )
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.version, self.kind = QComboBox(), QComboBox()
        self.kind.addItems(["detector", "reid", "ByteTrack", "Cosine"])
        self.actions = []
        self.detail = QPlainTextEdit(readOnly=True)
        self.editor = QPlainTextEdit()
        self.stats = QPlainTextEdit(readOnly=True)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignCenter)
        self.results = QPlainTextEdit(readOnly=True)
        self.results.setMaximumBlockCount(100)
        self.results.setMaximumHeight(125)
        self.logs = QPlainTextEdit(readOnly=True)
        self.message = QLabel()
        self.message.setWordWrap(True)

        if self.manager is not None:
            bar = QHBoxLayout()
            bar.addWidget(self.version)
            bar.addWidget(self.kind)
            root.addLayout(bar)

            def page(title):
                widget = QWidget()
                self.tabs.addTab(widget, title)
                return QVBoxLayout(widget)

            def button(layout, label, fn):
                btn = QPushButton(label)
                btn.clicked.connect(lambda: fn())
                layout.addWidget(btn)
                self.actions.append(btn)

            registry = page("Registry && versions")
            registry.addWidget(self.table)
            buttons = QHBoxLayout()
            registry.addLayout(buttons)
            for action in ("Validate", "Activate", "Deactivate", "Rollback"):
                button(buttons, action, lambda a=action: self.run_action(a))
            registry.addWidget(self.detail)

            cfg = page("Upload && configuration")
            cfg.addWidget(QLabel("Select detector or reid above to import ONNX. Save as a new version, validate and activate between sessions."))
            cfg.addWidget(self.editor)
            button(cfg, "Choose ONNX file", self.upload)
            button(cfg, "Save version", self.save)

            page("Hardware && performance").addWidget(self.stats)

            test = page("Test && compare")
            tools = QHBoxLayout()
            test.addLayout(tools)
            button(tools, "Open image or video", self.media)
            button(tools, "Run selected version", self.test)
            button(tools, "Compare with active", self.compare)
            stop = QPushButton("Stop")
            stop.clicked.connect(self.cancel.set)
            tools.addWidget(stop)
            test.addWidget(self.image, 1)
            test.addWidget(self.results)
            page("Model logs").addWidget(self.logs)
            root.addWidget(self.message)
            self.version.currentIndexChanged.connect(self.select)
            self.reload()

        self.refresh_pipeline_stages()
        self._set_change_mode(False)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)

    # ---------- Pipeline Stage Table & Safe Replacement ----------

    def _apply_toggle_style(self, btn: QPushButton, enabled: bool) -> None:
        btn.setText("ON (Disable)" if enabled else "OFF (Enable)")
        btn.setChecked(enabled)
        btn.setStyleSheet(
            "QPushButton { background-color: #132E24; color: #4ADE80; border: 1px solid #22C55E; padding: 3px 8px; border-radius: 5px; }"
            if enabled
            else "QPushButton { background-color: #1E293B; color: #94A3B8; border: 1px solid #475569; padding: 3px 8px; border-radius: 5px; }"
        )

    def refresh_pipeline_stages(self) -> None:
        if self.controller is None:
            return
        snaps = self.controller.get_stage_snapshots()
        reuse = (
            self.pipeline_table.rowCount() == len(snaps)
            and all(st.key in self._toggle_buttons for st in snaps)
        )
        if not reuse:
            for r in range(self.pipeline_table.rowCount()):
                w = self.pipeline_table.cellWidget(r, 5)
                if w is not None:
                    self.pipeline_table.removeCellWidget(r, 5)
                    w.deleteLater()
            self._toggle_buttons.clear()
            self.pipeline_table.setRowCount(len(snaps))

        sel_row = 0
        for row_idx, st in enumerate(snaps):
            if st.key == self._selected_stage_key:
                sel_row = row_idx
            step_item = QTableWidgetItem(st.step)
            step_item.setTextAlignment(Qt.AlignCenter)
            name_item = QTableWidgetItem(st.name)
            purpose_item = QTableWidgetItem(st.purpose)
            model_item = QTableWidgetItem(st.model_name)
            status_item = QTableWidgetItem(st.status)
            status_item.setTextAlignment(Qt.AlignCenter)
            if st.status in ("Active", "Loaded"):
                status_item.setForeground(QColor("#4ADE80"))
            elif st.status in ("Loading", "Validation Required", "Not Loaded"):
                status_item.setForeground(QColor("#FBBF24"))
            elif st.status == "Failed":
                status_item.setForeground(QColor("#F87171"))
            else:
                status_item.setForeground(QColor("#94A3B8"))

            for c_idx, it in enumerate((step_item, name_item, purpose_item, model_item, status_item)):
                it.setData(Qt.UserRole, st.key)
                self.pipeline_table.setItem(row_idx, c_idx, it)

            if reuse and st.key in self._toggle_buttons:
                self._apply_toggle_style(self._toggle_buttons[st.key], st.enabled)
            else:
                holder = QWidget()
                holder.setStyleSheet("background: transparent;")
                h_lay = QHBoxLayout(holder)
                h_lay.setContentsMargins(6, 3, 6, 3)
                toggle_btn = QPushButton()
                toggle_btn.setCheckable(True)
                self._apply_toggle_style(toggle_btn, st.enabled)
                toggle_btn.clicked.connect(lambda _chk=False, k=st.key: self._on_toggle_stage_clicked(k))
                h_lay.addWidget(toggle_btn)
                self._toggle_buttons[st.key] = toggle_btn
                self.pipeline_table.setCellWidget(row_idx, 5, holder)

        self.pipeline_table.selectRow(sel_row)
        self._populate_inspector(snaps[sel_row] if snaps else None)

    def _on_stage_row_clicked(self, row: int, _col: int) -> None:
        item = self.pipeline_table.item(row, 0)
        if item is not None:
            key = str(item.data(Qt.UserRole) or "")
            if key:
                self._selected_stage_key = key
                self._set_change_mode(False)
                self._refresh_selected_inspector()

    def _refresh_selected_inspector(self) -> None:
        if self.controller is None:
            return
        snaps = self.controller.get_stage_snapshots()
        cur = next((s for s in snaps if s.key == self._selected_stage_key), snaps[0] if snaps else None)
        self._populate_inspector(cur)

    def _populate_inspector(self, st: StageRuntimeSnapshot | None) -> None:
        if st is None:
            return
        self.insp_title_lbl.setText(f"Stage Inspector: {st.step} {st.name} (Stage Status: {st.status})")
        self.insp_load_pill.setText(st.load_state)
        self.insp_load_pill.setStyleSheet(status_pill_style(st.load_state))
        self.cur_model_edit.setText(st.model_name)
        if not self._change_mode:
            self.sel_path_edit.setText(st.model_path or st.model_name)
        self.prev_model_lbl.setText(st.previous_model_name or "None")
        if st.algorithm_choices:
            self.algo_combo.clear()
            self.algo_combo.addItems(list(st.algorithm_choices))
            idx = self.algo_combo.findText(st.model_name)
            if idx >= 0:
                self.algo_combo.setCurrentIndex(idx)
        self.btn_rollback_model.setEnabled(bool(st.previous_model_name or st.previous_model_path))
        can_change = st.supports_file_model or bool(st.algorithm_choices)
        self.btn_change_model.setEnabled(can_change)
        if not st.supports_file_model:
            self.btn_browse.setVisible(False)
            self.algo_combo.setVisible(bool(st.algorithm_choices) and self._change_mode)
            self.sel_path_edit.setVisible(not (bool(st.algorithm_choices) and self._change_mode))
        else:
            self.btn_browse.setVisible(self._change_mode)
            self.algo_combo.setVisible(False)
            self.sel_path_edit.setVisible(True)

    def _set_change_mode(self, active: bool) -> None:
        self._change_mode = active
        self.btn_test_model.setEnabled(active)
        self.btn_save_model.setEnabled(active)
        self.btn_cancel_model.setEnabled(active)
        if not active:
            self._staged_model_path = ""
        self._refresh_selected_inspector()

    def _enter_change_mode(self) -> None:
        self._set_change_mode(True)
        self.stage_status_lbl.setText("Browse a compatible model file (.onnx, .pt, .pth, .engine) or select an algorithm, then Test or Save.")
        self.stage_status_lbl.setStyleSheet("color: #60A5FA; font-size: 12px;")

    def _cancel_change_mode(self) -> None:
        self._set_change_mode(False)
        self.stage_status_lbl.setText("Pending model change cancelled; active model unchanged.")
        self.stage_status_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")

    def _browse_model(self) -> None:
        if self.controller is None:
            return
        snaps = self.controller.get_stage_snapshots()
        cur = next((s for s in snaps if s.key == self._selected_stage_key), None)
        exts = cur.supported_extensions if cur else (".onnx", ".pt", ".pth", ".engine")
        filter_str = "Model Files (" + " ".join(f"*{e}" for e in exts) + ");;All Files (*)"
        chosen, _ = QFileDialog.getOpenFileName(self, f"Select Model for {cur.name if cur else 'Stage'}", "", filter_str)
        if chosen:
            self._staged_model_path = chosen
            self.sel_path_edit.setText(chosen)
            val = self.controller.validate_model_file(self._selected_stage_key, chosen)
            if val.success:
                self.stage_status_lbl.setText(f"Validation Ready: {val.summary} ({val.details})")
                self.stage_status_lbl.setStyleSheet("color: #4ADE80; font-size: 12px;")
            else:
                self.stage_status_lbl.setText(f"Validation Failed: {val.summary}")
                self.stage_status_lbl.setStyleSheet("color: #F87171; font-size: 12px;")

    def _current_candidate_spec(self) -> str:
        if self.algo_combo.isVisible():
            return self.algo_combo.currentText()
        return self._staged_model_path or self.sel_path_edit.text().strip()

    def _test_selected_model(self) -> None:
        if self.controller is None:
            return
        spec = self._current_candidate_spec()
        res = self.controller.validate_model_file(self._selected_stage_key, spec)
        if res.success:
            self.stage_status_lbl.setText(f"Test Passed: {res.summary} ({res.details})")
            self.stage_status_lbl.setStyleSheet("color: #4ADE80; font-size: 12px;")
        else:
            self.stage_status_lbl.setText(f"Test Failed: {res.summary}")
            self.stage_status_lbl.setStyleSheet("color: #F87171; font-size: 12px;")

    def _save_selected_model(self) -> None:
        if self.controller is None:
            return
        spec = self._current_candidate_spec()
        res = self.controller.replace_stage_model(self._selected_stage_key, spec)
        if res.success:
            self.stage_status_lbl.setText(f"Success: {res.summary}")
            self.stage_status_lbl.setStyleSheet("color: #4ADE80; font-size: 12px;")
            self._set_change_mode(False)
            self.refresh_pipeline_stages()
        else:
            self.stage_status_lbl.setText(f"Error (previous model retained): {res.summary}")
            self.stage_status_lbl.setStyleSheet("color: #F87171; font-size: 12px;")

    def _rollback_stage(self) -> None:
        if self.controller is None:
            return
        res = self.controller.rollback_stage(self._selected_stage_key)
        if res.success:
            self.stage_status_lbl.setText(f"Rolled Back: {res.summary}")
            self.stage_status_lbl.setStyleSheet("color: #4ADE80; font-size: 12px;")
            self._set_change_mode(False)
            self.refresh_pipeline_stages()
        else:
            self.stage_status_lbl.setText(f"Rollback Failed: {res.summary}")
            self.stage_status_lbl.setStyleSheet("color: #F87171; font-size: 12px;")

    def _on_toggle_stage_clicked(self, stage_key: str) -> None:
        if self.controller is None:
            return
        currently_enabled = self.controller.is_enabled(stage_key)
        if not currently_enabled:
            self.controller.set_stage_enabled(stage_key, True)
            self.stage_status_lbl.setText(f"Enabled stage '{stage_key}'.")
            self.stage_status_lbl.setStyleSheet("color: #4ADE80; font-size: 12px;")
            self.refresh_pipeline_stages()
            return

        dependents = self.controller.get_dependents_for_disable(stage_key)
        impact = self.controller.get_impact_description(stage_key)
        snap = next((s for s in self.controller.get_stage_snapshots() if s.key == stage_key), None)
        stage_title = f"{snap.step} {snap.name}" if snap else stage_key
        if dependents or impact:
            dlg = StageDependencyConfirmDialog(stage_title, dependents, impact, parent=self)
            if dlg.exec() != QDialog.Accepted:
                self.refresh_pipeline_stages()
                return
            disable_deps = dlg.disable_deps_chk.isChecked()
        else:
            disable_deps = False

        self.controller.set_stage_enabled(stage_key, False, disable_dependents=disable_deps)
        self.stage_status_lbl.setText(f"Disabled '{stage_title}'. Model weights and settings preserved.")
        self.stage_status_lbl.setStyleSheet("color: #FBBF24; font-size: 12px;")
        self.refresh_pipeline_stages()

    # ---------- Existing Versioned ONNX Registry Controls Preserved ----------

    def reload(self, selected=None):
        if self.manager is None:
            return
        self.version.blockSignals(True)
        self.version.clear()
        for r in self.manager.registry.rows():
            self.version.addItem(f"v{r['id']}  " + ("Active" if r["active"] else r["status"]), r["id"])
        if selected:
            self.version.setCurrentIndex(max(0, self.version.findData(selected)))
        self.version.blockSignals(False)
        self.select()

    def select(self):
        if self.manager is None or self.version.currentData() is None:
            return
        self.row = self.manager.registry.row(self.version.currentData())
        self.editor.setPlainText(yaml.safe_dump(json.loads(self.row["config"]), sort_keys=False))
        self.refresh()

    def refresh(self):
        if self.controller is not None and not self._change_mode:
            # Refresh live status column & active toggle smoothly without resetting selection
            snaps = self.controller.get_stage_snapshots()
            if len(snaps) == self.pipeline_table.rowCount():
                for r_idx, st in enumerate(snaps):
                    m_it = self.pipeline_table.item(r_idx, 3)
                    s_it = self.pipeline_table.item(r_idx, 4)
                    if m_it and m_it.text() != st.model_name:
                        m_it.setText(st.model_name)
                    if s_it and s_it.text() != st.status:
                        s_it.setText(st.status)
                        s_it.setForeground(
                            QColor("#4ADE80") if st.status in ("Active", "Loaded")
                            else (QColor("#F87171") if st.status == "Failed" else (QColor("#94A3B8") if st.status == "Disabled" else QColor("#FBBF24")))
                        )

        if self.manager is None or not hasattr(self, "row"):
            return
        row = self.row
        c = json.loads(row["config"])
        active = self.manager.active
        metrics = active.metrics.copy() if active else {}
        lines = [
            f"CPU {psutil.cpu_percent()}%   RAM {psutil.virtual_memory().percent}%   Process {psutil.Process().memory_info().rss // 1048576} MiB",
            f"Active v{active.version}  {active.cfg.provider}" if active else "Existing pipeline",
        ]
        for cam in sorted(getattr(self.coordinator, "workers", {1: None, 2: None}).keys()):
            lines.append(f"\nCamera {cam}")
            for (i, name), (stamp, ms, fps) in metrics.items():
                if i == cam:
                    lines.append(f"{name:30} {ms:7.2f} ms   {fps if time.perf_counter() - stamp < 3 else 0} FPS")
        if active and active.last_error:
            lines.append("Last inference error: " + active.last_error)
        self.stats.setPlainText("\n".join(lines))
        for i, (name, kind, size, metric) in enumerate([
            ("YOLO11n-Seg", "detector", str(c["resolution"]), "detection + segmentation"),
            ("OSNet x0.5", "reid", f"{c['width']}x{c['height']}", "OSNet"),
            ("ByteTrack", "tracker", "boxes", "tracking"),
            ("Cosine", "matching", "512D + descriptors", "matching"),
        ]):
            enabled = bool(row["active"]) and (i not in (1, 3) or c["extract"])
            status = ("Active / Loaded" if enabled else "Disabled") if row["active"] else row["status"]
            path = str(self.manager.registry.file(c[kind])) if kind in c and i < 2 else "Built in"
            latency = [str(v[1]) for k, v in metrics.items() if k[1] == metric and enabled]
            for j, val in enumerate([
                f"{kind}-v{row['id']} {name}",
                kind,
                status,
                "Yes" if enabled else "No",
                c["provider"] if i < 2 else "CPU",
                size,
                row["loaded"] or "-",
                path,
                " / ".join(latency) or "-",
            ]):
                self.table.setItem(i, j, QTableWidgetItem(val))
        self.table.resizeColumnsToContents()
        self.detail.setPlainText(row["detail"])
        if self.tabs.currentIndex() == 4:
            self.logs.setPlainText((self.manager.registry.data / "model_manager.log").read_text(errors="replace")[-16000:])

    def submit(self, fn):
        for b in self.actions:
            b.setEnabled(False)
        self.cancel.clear()
        self.message.setText("Working...")

        def job():
            try:
                self.done.emit(str(fn() or "Finished"))
            except Exception as exc:
                if self.manager:
                    self.manager.registry.log.exception("Operation failed")
                self.done.emit("Error " + str(exc))

        self.pool.submit(job)

    def finish(self, text):
        for b in self.actions:
            b.setEnabled(True)
        self.message.setText(("Saved v" + text) if text.isdigit() else text[:300])
        draft = self.editor.toPlainText()
        self.reload(int(text) if text.isdigit() else self.version.currentData())
        if text.startswith("Error"):
            self.editor.setPlainText(draft)
        self.refresh_pipeline_stages()

    def run_action(self, action):
        if self.manager is None:
            return
        v = self.version.currentData()
        self.submit(lambda: self.manager.action(v, action))

    def save(self):
        if self.manager is None:
            return
        text = self.editor.toPlainText()
        self.submit(lambda: self.manager.registry.save(yaml.safe_load(text)))

    def upload(self):
        key = self.kind.currentText()
        if key not in ("detector", "reid"):
            self.message.setText("Select detector or reid first")
            return
        path = QFileDialog.getOpenFileName(self, "Select model", "", "ONNX (*.onnx)")[0]
        if path:
            try:
                values = yaml.safe_load(self.editor.toPlainText())
                values[key] = path
                self.editor.setPlainText(yaml.safe_dump(values, sort_keys=False))
            except Exception as exc:
                self.message.setText(str(exc))

    def media(self):
        self.path = QFileDialog.getOpenFileName(self, "Image or video")[0]
        self.message.setText(self.path)

    def test(self):
        if self.manager is None:
            return
        v, k, path = self.version.currentData(), self.kind.currentText(), self.path
        if path:
            self.submit(lambda: preview(self.manager, v, path, k, self.frame.emit, self.cancel.is_set))

    def compare(self):
        if self.manager is None:
            return
        active = self.manager.active
        selected = self.version.currentData()
        path, kind = self.path, self.kind.currentText()
        if not path or not active or active.version == selected:
            self.message.setText("Open media and select a different version from the active version.")
            return

        def compare_frames():
            results = []
            for v in (active.version, selected):
                preview(
                    self.manager,
                    v,
                    path,
                    kind,
                    lambda img, text: results.append((img, text)),
                    lambda: self.cancel.is_set() or len(results) > int(v == selected),
                )
            if len(results) == 2:
                import numpy as np

                self.frame.emit(np.hstack([x[0] for x in results]), "Left " + results[0][1] + " | Right " + results[1][1])

        self.submit(compare_frames)

    def show_frame(self, frame, text):
        h, w = frame.shape[:2]
        image = QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888)
        self.image.setPixmap(QPixmap.fromImage(image).scaled(600, 330, Qt.KeepAspectRatio))
        self.results.appendPlainText(text)

    def shutdown(self):
        self.cancel.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
