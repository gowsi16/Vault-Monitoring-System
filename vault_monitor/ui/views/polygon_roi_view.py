"""Page 2: ROI & Zone Setup — Combined Polygon ROI + ENTRY/EXIT Virtual Line configuration for BOTH cameras."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.models.schemas import Camera2LinesSchema, PolygonPoint, PolygonROISchema, ROIConfigSchema
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.widgets.video_canvas import VideoCanvas


class PolygonROIView(QWidget):
    """Dedicated visual configuration screen supporting BOTH Polygon ROI and ENTRY/EXIT lines on Camera 1 & Camera 2."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._current_cam_id = 1
        self._preview_mode = False
        self._build_ui()
        self._load_camera(1)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header & Camera Selector + Dynamic Toolbar
        top_card = QFrame()
        top_card.setObjectName("Card")
        top_lay = QVBoxLayout(top_card)
        top_lay.setContentsMargins(12, 8, 12, 8)
        top_lay.setSpacing(8)

        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("Select Camera:"))
        self.cam_selector = QComboBox()
        self.cam_selector.addItem("Camera 1 — Outside Room (Doorway + Regions + Lines)", 1)
        self.cam_selector.addItem("Camera 2 — Inside Vault Room (Doorway + Regions + Lines)", 2)
        self.cam_selector.currentIndexChanged.connect(self._on_camera_changed)
        sel_row.addWidget(self.cam_selector)

        self.btn_load_frame = QPushButton("Refresh Camera Frame")
        self.btn_load_frame.clicked.connect(self.refresh_video)
        sel_row.addWidget(self.btn_load_frame)

        self.btn_preview = QPushButton("Preview Detection Area")
        self.btn_preview.setCheckable(True)
        self.btn_preview.toggled.connect(self._toggle_preview)
        sel_row.addWidget(self.btn_preview)

        btn_save_all = QPushButton("Save All Zones & Lines")
        btn_save_all.setObjectName("SuccessButton")
        btn_save_all.clicked.connect(self._save_all)
        sel_row.addWidget(btn_save_all)
        sel_row.addStretch()
        top_lay.addLayout(sel_row)

        # Create canvas before toolbar actions bind to its methods
        self.canvas = VideoCanvas("Connect camera stream to draw Doorway Polygon, Inside/Outside Regions & Outer/Inner Lines", interactive=True)
        self.canvas.polygon_changed.connect(self._on_geometry_changed)
        self.canvas.lines_changed.connect(self._on_geometry_changed)

        # Row A: Doorway Polygon & Inside / Outside Region Tools (Available on BOTH Camera 1 & Camera 2)
        pb_lay = QHBoxLayout()
        pb_lay.setContentsMargins(0, 0, 0, 0)
        pb_lay.setSpacing(6)
        poly_lbl = QLabel("Zones & Polygons:")
        poly_lbl.setStyleSheet("font-weight: 700; color: #58a6ff; min-width: 110px;")
        pb_lay.addWidget(poly_lbl)
        btn_draw_doorway = QPushButton("Draw Doorway Polygon")
        btn_draw_doorway.setObjectName("PrimaryButton")
        btn_draw_doorway.clicked.connect(lambda: self._start_polygon("DOORWAY"))
        btn_draw_inside = QPushButton("Draw Inside Region")
        btn_draw_inside.clicked.connect(lambda: self._start_polygon("INSIDE"))
        btn_draw_outside = QPushButton("Draw Outside Region")
        btn_draw_outside.clicked.connect(lambda: self._start_polygon("OUTSIDE"))
        btn_close_poly = QPushButton("Close Polygon")
        btn_close_poly.clicked.connect(self._close_poly)
        btn_undo_poly = QPushButton("Undo Point")
        btn_undo_poly.clicked.connect(self.canvas.undo_last_point)
        btn_reset_poly = QPushButton("Reset Active")
        btn_reset_poly.clicked.connect(self.canvas.reset_draft)
        btn_save_poly = QPushButton("Save Zones")
        btn_save_poly.setObjectName("SuccessButton")
        btn_save_poly.clicked.connect(self._save_polygon)
        for b in (
            btn_draw_doorway,
            btn_draw_inside,
            btn_draw_outside,
            btn_close_poly,
            btn_undo_poly,
            btn_reset_poly,
            btn_save_poly,
        ):
            pb_lay.addWidget(b)
        pb_lay.addStretch()
        top_lay.addLayout(pb_lay)

        # Row B: Doorway Outer / Inner Boundary Lines (Available on BOTH Camera 1 & Camera 2)
        lb_lay = QHBoxLayout()
        lb_lay.setContentsMargins(0, 0, 0, 0)
        lb_lay.setSpacing(6)
        line_lbl = QLabel("Doorway Lines:")
        line_lbl.setStyleSheet("font-weight: 700; color: #3fb950; min-width: 110px;")
        lb_lay.addWidget(line_lbl)
        btn_draw_outer = QPushButton("Draw Outer Line")
        btn_draw_outer.setObjectName("SuccessButton")
        btn_draw_outer.clicked.connect(lambda: self._start_line("OUTER_LINE"))
        btn_flip_outer = QPushButton("Flip Outer Dir")
        btn_flip_outer.clicked.connect(lambda: self.canvas.flip_line_direction("OUTER_LINE"))
        btn_draw_inner = QPushButton("Draw Inner Line")
        btn_draw_inner.setObjectName("DangerButton")
        btn_draw_inner.clicked.connect(lambda: self._start_line("INNER_LINE"))
        btn_flip_inner = QPushButton("Flip Inner Dir")
        btn_flip_inner.clicked.connect(lambda: self.canvas.flip_line_direction("INNER_LINE"))
        btn_reset_lines = QPushButton("Reset Lines")
        btn_reset_lines.clicked.connect(self.canvas.reset_lines_draft)
        btn_save_lines = QPushButton("Save Lines")
        btn_save_lines.setObjectName("PrimaryButton")
        btn_save_lines.clicked.connect(self._save_lines)
        for b in (btn_draw_outer, btn_flip_outer, btn_draw_inner, btn_flip_inner, btn_reset_lines, btn_save_lines):
            lb_lay.addWidget(b)
        lb_lay.addStretch()
        top_lay.addLayout(lb_lay)

        root.addWidget(top_card)

        self.help_lbl = QLabel("")
        self.help_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        self.help_lbl.setWordWrap(True)
        root.addWidget(self.help_lbl)

        # Body: Interactive Canvas + Coordinates Table
        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self.canvas, 3)

        side_card = QFrame()
        side_card.setObjectName("Card")
        side_card.setMaximumWidth(340)
        side_lay = QVBoxLayout(side_card)
        self.side_title = QLabel("Configured Geometry")
        self.side_title.setStyleSheet("font-weight: 700;")
        side_lay.addWidget(self.side_title)

        self.coords_table = QTableWidget(0, 5)
        self.coords_table.setHorizontalHeaderLabels(["Item", "Norm X", "Norm Y", "Frame X", "Frame Y"])
        self.coords_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.coords_table.setEditTriggers(QTableWidget.NoEditTriggers)
        side_lay.addWidget(self.coords_table, 1)
        body.addWidget(side_card, 1)

        root.addLayout(body, 1)

    def _on_camera_changed(self) -> None:
        cam_id = int(self.cam_selector.currentData())
        self._load_camera(cam_id)

    def _load_camera(self, camera_id: int) -> None:
        self._current_cam_id = camera_id
        self.btn_preview.setChecked(False)
        self.canvas.interactive = True
        role_desc = "Outside Room (Camera 1)" if camera_id == 1 else "Inside Vault Room (Camera 2)"
        self.side_title.setText(f"{role_desc} — Doorway & Zones")
        self.help_lbl.setText(
            f"{role_desc}: 1) Draw Doorway Polygon covering the doorway threshold; "
            "2) Draw Outer Line (corridor edge) and Inner Line (vault edge) spanning the full width/height where feet cross "
            "(or draw Outside Region + Inside Region on opposite sides of the doorway); "
            "3) Click 'Save All Zones & Lines'."
        )
        cfg = self.coordinator.polygon_manager.get_roi_config(camera_id)
        self.canvas.load_full_roi_for_editing(cfg)
        self._refresh_coords_table()

    def _toggle_preview(self, checked: bool) -> None:
        self._preview_mode = checked
        self.canvas.set_show_ai_overlays(checked)
        self.canvas.interactive = not checked
        if not checked:
            self._load_camera(self._current_cam_id)
        else:
            cfg = self.canvas.get_full_roi_schema()
            self.canvas._roi_cfg = cfg
            self.canvas._roi = PolygonROISchema(
                camera_id=self._current_cam_id,
                points=list(cfg.polygon_points),
                locked=False,
            )
            self.canvas._lines_cfg = self.canvas.get_lines_schema()
            self.canvas.update()

    def _start_polygon(self, target: str = "DOORWAY") -> None:
        self.btn_preview.setChecked(False)
        self.canvas.set_polygon_target(target)
        labels = {
            "DOORWAY": "DOORWAY POLYGON: Click vertices covering the doorway passage, then click 'Close Polygon'.",
            "INSIDE": "INSIDE REGION: Click vertices covering the room/vault side beyond the Inner Line, then click 'Close Polygon'.",
            "OUTSIDE": "OUTSIDE REGION: Click vertices covering the outside corridor before the Outer Line, then click 'Close Polygon'.",
        }
        self.help_lbl.setText(labels.get(target, ""))

    def _start_line(self, target: str) -> None:
        self.btn_preview.setChecked(False)
        self.canvas.start_line_drawing(target)
        if target == "OUTER_LINE":
            self.help_lbl.setText("OUTER LINE: Click 2 points across the outer doorway edge (arrow points inward; use 'Flip Outer Dir' if reversed).")
        elif target == "INNER_LINE":
            self.help_lbl.setText("INNER LINE: Click 2 points across the inner doorway edge (arrow points inward; use 'Flip Inner Dir' if reversed).")

    def _close_poly(self) -> None:
        if not self.canvas.close_polygon():
            QMessageBox.warning(self, "Polygon ROI", "Click at least 3 points before closing the polygon.")

    def _persist_polygon(self) -> PolygonROISchema | None:
        pts = self.canvas.get_draft_points()
        if len(pts) > 0 and len(pts) < 3:
            QMessageBox.warning(self, "Invalid Polygon", "Doorway polygon needs at least 3 vertices (or reset to 0).")
            return None
        if len(pts) >= 3:
            self.canvas.close_polygon()
        fw, fh = self.canvas.get_frame_dimensions()
        return self.coordinator.polygon_manager.save_polygon(
            PolygonROISchema(
                camera_id=self._current_cam_id,
                points=pts,
                locked=False,
                reference_width=fw,
                reference_height=fh,
            ),
            force_unlock=True,
        )

    def _persist_all_config(self) -> ROIConfigSchema | None:
        cfg = self.canvas.get_full_roi_schema()
        for name, pts in (
            ("Doorway Polygon", cfg.polygon_points),
            ("Inside Region", cfg.inside_region),
            ("Outside Region", cfg.outside_region),
        ):
            if 0 < len(pts) < 3:
                QMessageBox.warning(self, "Invalid Polygon", f"{name} needs at least 3 vertices (or reset to 0).")
                return None
        cfg.camera_id = self._current_cam_id
        cfg.locked = False
        return self.coordinator.polygon_manager.save_full_roi_config(cfg, force_unlock=True)

    def _save_polygon(self) -> None:
        saved = self._persist_all_config()
        if saved is None:
            return
        self.canvas.load_full_roi_for_editing(saved)
        self._refresh_coords_table()
        QMessageBox.information(self, "Saved", f"Camera {self._current_cam_id} Doorway Polygon & Regions saved.")

    def _save_lines(self) -> None:
        lines = self.canvas.get_lines_schema()
        lines.camera_id = self._current_cam_id
        lines.locked = False
        self.coordinator.polygon_manager.save_camera_lines(lines, force_unlock=True)
        cfg = self.coordinator.polygon_manager.get_roi_config(self._current_cam_id)
        self.canvas.load_full_roi_for_editing(cfg)
        self._refresh_coords_table()
        QMessageBox.information(self, "Saved", f"Camera {self._current_cam_id} Doorway Outer & Inner lines saved.")

    def _save_all(self) -> None:
        saved = self._persist_all_config()
        if saved is None:
            return
        self.canvas.load_full_roi_for_editing(saved)
        self._refresh_coords_table()
        QMessageBox.information(self, "Saved", f"Camera {self._current_cam_id} Doorway Polygon, Inside/Outside Regions & Crossing Lines saved.")

    def _on_geometry_changed(self, _payload=None) -> None:
        self._refresh_coords_table()

    def _refresh_coords_table(self) -> None:
        cfg = self.canvas.get_full_roi_schema()
        fw, fh = self.canvas.get_frame_dimensions()
        rows: list[list[str]] = []
        for prefix, pts in (
            ("Doorway", cfg.polygon_points),
            ("Inside", cfg.inside_region),
            ("Outside", cfg.outside_region),
        ):
            for idx, p in enumerate(pts):
                rows.append([f"{prefix} P{idx + 1}", f"{p.x:.4f}", f"{p.y:.4f}", str(int(round(p.x * fw))), str(int(round(p.y * fh)))])
        for tag, ln in (
            ("Outer", cfg.outer_line),
            ("Inner", cfg.inner_line),
            ("Entry", cfg.entry_line),
            ("Exit", cfg.exit_line),
        ):
            if ln:
                rows.append([f"{tag} P1", f"{ln.x1:.3f}", f"{ln.y1:.3f}", str(int(round(ln.x1 * fw))), str(int(round(ln.y1 * fh)))])
                rows.append([f"{tag} P2", f"{ln.x2:.3f}", f"{ln.y2:.3f}", str(int(round(ln.x2 * fw))), str(int(round(ln.y2 * fh)))])
                rows.append([f"{tag} Dir", f"{ln.direction_dx:.2f}", f"{ln.direction_dy:.2f}", "—", "—"])
        self.coords_table.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for c, v in enumerate(vals):
                self.coords_table.setItem(r, c, QTableWidgetItem(v))

    def refresh_video(self) -> None:
        pkt = self.coordinator.camera_manager.get_latest_frame(self._current_cam_id)
        view = self.coordinator.workers[self._current_cam_id].get_latest_view()
        cfg_preview = self.canvas.get_full_roi_schema() if self._preview_mode else None
        roi_preview = PolygonROISchema(camera_id=self._current_cam_id, points=self.canvas.get_draft_points()) if self._preview_mode else None
        lines_preview = self.canvas.get_lines_schema() if self._preview_mode else None
        self.canvas.set_frame(
            pkt.frame if pkt else None,
            tracked=view.tracked_persons if self._preview_mode else [],
            roi=roi_preview,
            lines_cfg=lines_preview,
            roi_cfg=cfg_preview,
            frame_seq=pkt.sequence if pkt else -1,
            tracked_updated_at=view.updated_at,
        )
