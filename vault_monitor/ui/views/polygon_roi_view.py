"""ROI Configuration Page — multi-camera Rectangle & Polygon ROIs, categories, crossing lines, and dry-run test mode."""

from __future__ import annotations

import uuid

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vault_monitor.models.schemas import (
    PolygonPoint,
    PolygonROISchema,
    ROIConfigSchema,
    ROIZoneItem,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.branding import build_page_header
from vault_monitor.ui.widgets.video_canvas import VideoCanvas

ROI_CATEGORIES: tuple[str, ...] = (
    "Entrance",
    "Exit",
    "Doorway / Crossing",
    "Monitoring Zone",
    "Restricted Zone",
)

ROI_SHAPES: tuple[tuple[str, str], ...] = (
    ("Polygon ROI", "POLYGON"),
    ("Rectangle ROI", "RECTANGLE"),
)

DIRECTION_PRESETS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("Into Frame / Down (0, +1)", (0.0, 1.0)),
    ("Out of Frame / Up (0, -1)", (0.0, -1.0)),
    ("Left -> Right (+1, 0)", (1.0, 0.0)),
    ("Right -> Left (-1, 0)", (-1.0, 0.0)),
)


class PolygonROIView(QWidget):
    """Dynamic per-camera ROI configuration supporting Rectangle, Polygon, categories, directions & dry-run testing."""

    def __init__(self, coordinator: VaultSystemCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._current_cam_id = 1
        self._preview_mode = False
        self._zones: list[ROIZoneItem] = []
        self._selected_zone_id: str | None = None
        self._reference_frames: dict[int, object] = {}
        self._build_ui()
        self.refresh_camera_list()
        self._load_camera(self._current_cam_id)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        root.addWidget(
            build_page_header(
                "ROI Configuration",
                "Independent Per-Camera Rectangle & Polygon ROIs, Crossing Direction & Dry-Run Test Mode",
            )
        )

        # Top Toolbar: Camera Dropdown + Primary Actions + Test Mode
        top_card = QFrame()
        top_card.setObjectName("Card")
        top_lay = QVBoxLayout(top_card)
        top_lay.setContentsMargins(12, 8, 12, 8)
        top_lay.setSpacing(8)

        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("Select Camera:"))
        self.cam_selector = QComboBox()
        self.cam_selector.setMinimumWidth(260)
        self.cam_selector.currentIndexChanged.connect(self._on_camera_changed)
        sel_row.addWidget(self.cam_selector)

        self.btn_load_frame = QPushButton("Refresh Camera Frame")
        self.btn_load_frame.clicked.connect(self.refresh_video)
        sel_row.addWidget(self.btn_load_frame)

        self.btn_preview = QPushButton("ROI Test / Preview Mode")
        self.btn_preview.setCheckable(True)
        self.btn_preview.setToolTip("Dry-run AI detections against ROIs without writing events or modifying occupancy.")
        self.btn_preview.toggled.connect(self._toggle_preview)
        sel_row.addWidget(self.btn_preview)

        self.btn_save_all = QPushButton("Save ROI")
        self.btn_save_all.setObjectName("SuccessButton")
        self.btn_save_all.clicked.connect(self._save_all)
        sel_row.addWidget(self.btn_save_all)

        self.btn_reset_roi = QPushButton("Reset ROI")
        self.btn_reset_roi.setObjectName("DangerButton")
        self.btn_reset_roi.clicked.connect(self._reset_active_or_all)
        sel_row.addWidget(self.btn_reset_roi)
        sel_row.addStretch()
        top_lay.addLayout(sel_row)

        # Canvas initialized before row toolbars bind handlers
        self.canvas = VideoCanvas(
            "Connect camera stream or refresh reference frame to draw Rectangle / Polygon ROIs",
            interactive=True,
        )
        self.canvas.polygon_changed.connect(self._on_geometry_changed)
        self.canvas.lines_changed.connect(self._on_geometry_changed)

        # Row A: Custom ROI Shape & Crossing Polygon Tools
        pb_lay = QHBoxLayout()
        pb_lay.setSpacing(6)
        poly_lbl = QLabel("ROI Tools:")
        poly_lbl.setStyleSheet("font-weight: 700; color: #60A5FA; min-width: 90px;")
        pb_lay.addWidget(poly_lbl)

        self.shape_combo = QComboBox()
        for label, code in ROI_SHAPES:
            self.shape_combo.addItem(label, code)
        pb_lay.addWidget(self.shape_combo)

        btn_draw_custom = QPushButton("Draw Selected ROI")
        btn_draw_custom.setObjectName("PrimaryButton")
        btn_draw_custom.clicked.connect(self._draw_selected_zone)
        btn_draw_doorway = QPushButton("Draw Doorway Polygon")
        btn_draw_doorway.clicked.connect(lambda: self._start_polygon("DOORWAY"))
        btn_draw_inside = QPushButton("Draw Inside Region")
        btn_draw_inside.clicked.connect(lambda: self._start_polygon("INSIDE"))
        btn_draw_outside = QPushButton("Draw Outside Region")
        btn_draw_outside.clicked.connect(lambda: self._start_polygon("OUTSIDE"))
        btn_close_poly = QPushButton("Close Polygon")
        btn_close_poly.clicked.connect(self._close_poly)
        btn_undo_poly = QPushButton("Undo Point")
        btn_undo_poly.clicked.connect(self.canvas.undo_last_point)
        for b in (btn_draw_custom, btn_draw_doorway, btn_draw_inside, btn_draw_outside, btn_close_poly, btn_undo_poly):
            pb_lay.addWidget(b)
        pb_lay.addStretch()
        top_lay.addLayout(pb_lay)

        # Row B: Crossing Direction & Doorway Lines
        lb_lay = QHBoxLayout()
        lb_lay.setSpacing(6)
        line_lbl = QLabel("Direction / Lines:")
        line_lbl.setStyleSheet("font-weight: 700; color: #4ADE80; min-width: 90px;")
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
        for b in (btn_draw_outer, btn_flip_outer, btn_draw_inner, btn_flip_inner, btn_reset_lines):
            lb_lay.addWidget(b)
        lb_lay.addStretch()
        top_lay.addLayout(lb_lay)
        root.addWidget(top_card)

        self.help_lbl = QLabel("")
        self.help_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.help_lbl.setWordWrap(True)
        root.addWidget(self.help_lbl)

        # Main Split: Interactive Canvas | Multi-ROI List & Coordinates Table
        body = QSplitter(Qt.Horizontal)
        body.addWidget(self.canvas)

        side_card = QFrame()
        side_card.setObjectName("Card")
        side_card.setMinimumWidth(380)
        side_card.setMaximumWidth(450)
        side_lay = QVBoxLayout(side_card)
        side_lay.setContentsMargins(12, 10, 12, 10)
        side_lay.setSpacing(8)

        self.side_title = QLabel("Camera ROIs & Properties")
        self.side_title.setStyleSheet("font-weight: 700; color: #F8FAFC; font-size: 13px;")
        side_lay.addWidget(self.side_title)

        # Multi-ROI Management Actions (2x2 grid prevents button clipping)
        from PySide6.QtWidgets import QGridLayout
        roi_btns = QGridLayout()
        roi_btns.setSpacing(6)
        self.btn_create_roi = QPushButton("Create ROI")
        self.btn_create_roi.setObjectName("PrimaryButton")
        self.btn_create_roi.clicked.connect(self._create_roi)
        self.btn_edit_roi = QPushButton("Edit ROI")
        self.btn_edit_roi.clicked.connect(self._draw_selected_zone)
        self.btn_rename_roi = QPushButton("Rename ROI")
        self.btn_rename_roi.clicked.connect(self._rename_roi)
        self.btn_delete_roi = QPushButton("Delete ROI")
        self.btn_delete_roi.setObjectName("DangerButton")
        self.btn_delete_roi.clicked.connect(self._delete_roi)
        roi_btns.addWidget(self.btn_create_roi, 0, 0)
        roi_btns.addWidget(self.btn_edit_roi, 0, 1)
        roi_btns.addWidget(self.btn_rename_roi, 1, 0)
        roi_btns.addWidget(self.btn_delete_roi, 1, 1)
        side_lay.addLayout(roi_btns)

        self.roi_list = QListWidget()
        self.roi_list.setMaximumHeight(135)
        self.roi_list.currentRowChanged.connect(self._on_zone_selected)
        side_lay.addWidget(self.roi_list)

        # Selected ROI Properties
        props = QFrame()
        props.setStyleSheet("background-color: #111C2E; border: 1px solid #2A3F5F; border-radius: 6px;")
        p_lay = QVBoxLayout(props)
        p_lay.setContentsMargins(10, 8, 10, 8)
        p_lay.setSpacing(6)

        cat_row = QHBoxLayout()
        cat_row.addWidget(QLabel("Category:"))
        self.cat_combo = QComboBox()
        self.cat_combo.addItems(list(ROI_CATEGORIES))
        self.cat_combo.currentTextChanged.connect(self._on_zone_props_changed)
        cat_row.addWidget(self.cat_combo, 1)
        p_lay.addLayout(cat_row)

        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Movement Dir:"))
        self.dir_combo = QComboBox()
        for label, vec in DIRECTION_PRESETS:
            self.dir_combo.addItem(label, vec)
        self.dir_combo.currentIndexChanged.connect(self._on_zone_props_changed)
        dir_row.addWidget(self.dir_combo, 1)
        p_lay.addLayout(dir_row)

        chk_row = QHBoxLayout()
        self.chk_roi_enabled = QCheckBox("Enable ROI")
        self.chk_roi_enabled.setChecked(True)
        self.chk_roi_enabled.toggled.connect(self._on_zone_props_changed)
        self.chk_full_body = QCheckBox("Full-body validation")
        self.chk_full_body.setChecked(True)
        self.chk_full_body.toggled.connect(self._on_zone_props_changed)
        chk_row.addWidget(self.chk_roi_enabled)
        chk_row.addWidget(self.chk_full_body)
        p_lay.addLayout(chk_row)
        side_lay.addWidget(props)

        self.preview_result_lbl = QLabel("")
        self.preview_result_lbl.setWordWrap(True)
        self.preview_result_lbl.setStyleSheet("color: #60A5FA; font-size: 11px;")
        side_lay.addWidget(self.preview_result_lbl)

        self.coords_table = QTableWidget(0, 5)
        self.coords_table.setHorizontalHeaderLabels(["Item", "Norm X", "Norm Y", "Frame X", "Frame Y"])
        self.coords_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.coords_table.setEditTriggers(QTableWidget.NoEditTriggers)
        side_lay.addWidget(self.coords_table, 1)

        body.addWidget(side_card)
        body.setStretchFactor(0, 3)
        body.setStretchFactor(1, 1)
        root.addWidget(body, 1)

    def refresh_camera_list(self) -> None:
        cams = self.coordinator.camera_manager.get_all_camera_statuses(only_configured=True)
        prev = self.cam_selector.currentData()
        self.cam_selector.blockSignals(True)
        self.cam_selector.clear()
        for cam in cams:
            self.cam_selector.addItem(f"Camera {cam.id:02d} — {cam.name}", cam.id)
        if prev is not None:
            idx = self.cam_selector.findData(prev)
            if idx >= 0:
                self.cam_selector.setCurrentIndex(idx)
        elif self.cam_selector.count() > 0:
            self.cam_selector.setCurrentIndex(0)
        self.cam_selector.blockSignals(False)
        cur = self.cam_selector.currentData()
        if cur is not None and int(cur) != self._current_cam_id:
            self._load_camera(int(cur))

    def _on_camera_changed(self) -> None:
        cam_id = self.cam_selector.currentData()
        if cam_id is not None:
            self._load_camera(int(cam_id))

    def _load_camera(self, camera_id: int) -> None:
        self._current_cam_id = camera_id
        self.btn_preview.setChecked(False)
        self.canvas.interactive = True
        cam = self.coordinator.camera_manager.get_camera_status(camera_id)
        cam_label = f"Camera {camera_id:02d} ({cam.name})" if cam else f"Camera {camera_id:02d}"
        self.side_title.setText(f"{cam_label} — ROIs")
        self.help_lbl.setText(
            f"{cam_label}: Create named Rectangle or Polygon ROIs (Entrance, Exit, Doorway / Crossing, Monitoring Zone, Restricted Zone) "
            "or draw Doorway Polygon & Outer/Inner Lines, then click 'Save ROI'."
        )
        cfg = self.coordinator.polygon_manager.get_roi_config(camera_id)
        self._zones = [z.model_copy(deep=True) for z in getattr(cfg, "zones", [])]
        self._selected_zone_id = self._zones[0].id if self._zones else None
        self.canvas.load_full_roi_for_editing(cfg)
        self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
        self._refresh_zones_list()
        self._refresh_coords_table()
        self.refresh_video()

    def _current_zone(self) -> ROIZoneItem | None:
        if self._selected_zone_id is None:
            return None
        return next((z for z in self._zones if z.id == self._selected_zone_id), None)

    def _refresh_zones_list(self) -> None:
        self.roi_list.blockSignals(True)
        self.roi_list.clear()
        sel_row = -1
        for idx, z in enumerate(self._zones):
            st = "ON" if z.enabled else "OFF"
            item = QListWidgetItem(f"[{st}] {z.name} ({z.category} · {z.shape.title()}, {len(z.points)} pts)")
            item.setData(Qt.UserRole, z.id)
            self.roi_list.addItem(item)
            if z.id == self._selected_zone_id:
                sel_row = idx
        if sel_row >= 0:
            self.roi_list.setCurrentRow(sel_row)
        self.roi_list.blockSignals(False)
        self._sync_zone_props_ui()

    def _sync_zone_props_ui(self) -> None:
        z = self._current_zone()
        has_z = z is not None
        for w in (self.cat_combo, self.dir_combo, self.chk_roi_enabled, self.chk_full_body, self.btn_edit_roi, self.btn_rename_roi, self.btn_delete_roi):
            w.setEnabled(has_z)
        if z is None:
            return
        self.cat_combo.blockSignals(True)
        self.dir_combo.blockSignals(True)
        self.chk_roi_enabled.blockSignals(True)
        self.chk_full_body.blockSignals(True)
        idx = self.cat_combo.findText(z.category)
        if idx >= 0:
            self.cat_combo.setCurrentIndex(idx)
        sh_idx = self.shape_combo.findData(z.shape)
        if sh_idx >= 0:
            self.shape_combo.setCurrentIndex(sh_idx)
        # Match nearest direction preset
        best_dir = 0
        best_dot = -2.0
        for i in range(self.dir_combo.count()):
            vx, vy = self.dir_combo.itemData(i)
            dot = vx * z.direction_dx + vy * z.direction_dy
            if dot > best_dot:
                best_dot = dot
                best_dir = i
        self.dir_combo.setCurrentIndex(best_dir)
        self.chk_roi_enabled.setChecked(z.enabled)
        self.chk_full_body.setChecked(z.full_body_required)
        self.cat_combo.blockSignals(False)
        self.dir_combo.blockSignals(False)
        self.chk_roi_enabled.blockSignals(False)
        self.chk_full_body.blockSignals(False)

    def _on_zone_selected(self, row: int) -> None:
        if 0 <= row < len(self._zones):
            self._selected_zone_id = self._zones[row].id
        else:
            self._selected_zone_id = None
        self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
        self._sync_zone_props_ui()
        self._refresh_coords_table()

    def _on_zone_props_changed(self, _val=None) -> None:
        z = self._current_zone()
        if z is None:
            return
        z.category = self.cat_combo.currentText()
        vec = self.dir_combo.currentData()
        if isinstance(vec, tuple):
            z.direction_dx, z.direction_dy = float(vec[0]), float(vec[1])
        z.enabled = self.chk_roi_enabled.isChecked()
        z.full_body_required = self.chk_full_body.isChecked()
        self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
        self._refresh_zones_list()

    def create_roi(
        self,
        name: str | None = None,
        category: str | None = None,
        shape: str | None = None,
        points: list[PolygonPoint] | None = None,
    ) -> ROIZoneItem:
        n = len(self._zones) + 1
        zone = ROIZoneItem(
            id=f"roi_{uuid.uuid4().hex[:8]}",
            name=(name or f"ROI {n}").strip(),
            category=category or self.cat_combo.currentText() or "Monitoring Zone",
            shape=shape or str(self.shape_combo.currentData() or "POLYGON"),
            points=list(points or []),
            enabled=True,
        )
        self._zones.append(zone)
        self._selected_zone_id = zone.id
        self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
        self._refresh_zones_list()
        if not zone.points:
            self._draw_selected_zone()
        return zone

    def _create_roi(self) -> None:
        default_name = f"Zone {len(self._zones) + 1}"
        name, ok = QInputDialog.getText(self, "Create ROI", "ROI Name:", text=default_name)
        if not ok or not name.strip():
            return
        self.create_roi(name=name.strip())

    def _rename_roi(self) -> None:
        z = self._current_zone()
        if z is None:
            return
        name, ok = QInputDialog.getText(self, "Rename ROI", "New ROI Name:", text=z.name)
        if ok and name.strip():
            z.name = name.strip()
            self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
            self._refresh_zones_list()

    def _delete_roi(self) -> None:
        z = self._current_zone()
        if z is None:
            return
        self._zones = [item for item in self._zones if item.id != z.id]
        self._selected_zone_id = self._zones[0].id if self._zones else None
        self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
        self._refresh_zones_list()
        self._refresh_coords_table()

    def _draw_selected_zone(self) -> None:
        if self._current_zone() is None:
            self.create_roi(name=f"ROI {len(self._zones) + 1}")
            return
        z = self._current_zone()
        assert z is not None
        shape = str(self.shape_combo.currentData() or z.shape or "POLYGON")
        z.shape = shape
        self.btn_preview.setChecked(False)
        self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
        if shape == "RECTANGLE":
            self.canvas.start_rectangle_drawing("CUSTOM")
            self.help_lbl.setText(f"RECTANGLE ROI ({z.name}): Click two opposite corners (or click & drag) on the video frame.")
        else:
            self.canvas.set_polygon_target("CUSTOM")
            self.help_lbl.setText(f"POLYGON ROI ({z.name}): Click 3+ vertices on the video frame, then click 'Close Polygon'.")

    def _toggle_preview(self, checked: bool) -> None:
        self._preview_mode = checked
        self.canvas.set_show_ai_overlays(checked)
        self.canvas.interactive = not checked
        if not checked:
            self.preview_result_lbl.setText("")
            self._load_camera(self._current_cam_id)
        else:
            cfg = self.canvas.get_full_roi_schema()
            cfg.zones = [z.model_copy(deep=True) for z in self._zones]
            self.canvas._roi_cfg = cfg
            self.canvas._roi = PolygonROISchema(camera_id=self._current_cam_id, points=list(cfg.polygon_points), locked=False)
            self.canvas._lines_cfg = self.canvas.get_lines_schema()
            self.refresh_video()

    def _start_polygon(self, target: str = "DOORWAY") -> None:
        self.btn_preview.setChecked(False)
        shape = str(self.shape_combo.currentData() or "POLYGON")
        if shape == "RECTANGLE":
            self.canvas.start_rectangle_drawing(target)
            self.help_lbl.setText(f"{target} RECTANGLE: Click two corners (or click & drag) on the video frame.")
            return
        self.canvas.set_polygon_target(target)
        labels = {
            "DOORWAY": "DOORWAY POLYGON: Click vertices covering the doorway passage, then click 'Close Polygon'.",
            "INSIDE": "INSIDE REGION: Click vertices covering the vault interior, then click 'Close Polygon'.",
            "OUTSIDE": "OUTSIDE REGION: Click vertices covering the outside area, then click 'Close Polygon'.",
        }
        self.help_lbl.setText(labels.get(target, ""))

    def _start_line(self, target: str) -> None:
        self.btn_preview.setChecked(False)
        self.canvas.start_line_drawing(target)
        if target == "OUTER_LINE":
            self.help_lbl.setText("OUTER LINE: Click 2 points across the outer doorway edge (arrow points inward).")
        elif target == "INNER_LINE":
            self.help_lbl.setText("INNER LINE: Click 2 points across the inner doorway edge (arrow points inward).")

    def _close_poly(self) -> None:
        if not self.canvas.close_polygon():
            QMessageBox.warning(self, "Polygon ROI", "Click at least 3 points before closing the polygon.")

    def _persist_polygon(self) -> PolygonROISchema | None:
        pts = self.canvas.get_draft_points()
        if 0 < len(pts) < 3:
            QMessageBox.warning(self, "Invalid Polygon", "Doorway polygon needs at least 3 vertices.")
            return None
        if len(pts) >= 3:
            self.canvas.close_polygon()
        fw, fh = self.canvas.get_frame_dimensions()
        return self.coordinator.polygon_manager.save_polygon(
            PolygonROISchema(camera_id=self._current_cam_id, points=pts, locked=False, reference_width=fw, reference_height=fh),
            force_unlock=True,
        )

    def _sync_zones_from_canvas(self) -> None:
        # Keep in-memory list updated with vertices edited directly on VideoCanvas
        canvas_zones = {z.id: z for z in self.canvas.get_custom_zones()}
        for z in self._zones:
            if z.id in canvas_zones and canvas_zones[z.id].points:
                z.points = list(canvas_zones[z.id].points)

    def _persist_all_config(self) -> ROIConfigSchema | None:
        self._sync_zones_from_canvas()
        cfg = self.canvas.get_full_roi_schema()
        cfg.zones = [z.model_copy(deep=True) for z in self._zones]
        for z in cfg.zones:
            if 0 < len(z.points) < 3:
                QMessageBox.warning(self, "Invalid ROI", f"ROI '{z.name}' requires at least 3 vertices (or reset).")
                return None
            # Synchronize Doorway / Crossing named zone with Doorway polygon if empty
            if z.enabled and z.category == "Doorway / Crossing" and len(z.points) >= 3 and len(cfg.polygon_points) < 3:
                cfg.polygon_points = list(z.points)
                cfg.entry_direction_dx = z.direction_dx
                cfg.entry_direction_dy = z.direction_dy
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

    def _save_all(self) -> None:
        saved = self._persist_all_config()
        if saved is None:
            return
        self._zones = [z.model_copy(deep=True) for z in saved.zones]
        self.canvas.load_full_roi_for_editing(saved)
        self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
        self._refresh_zones_list()
        self._refresh_coords_table()
        QMessageBox.information(self, "ROI Saved", f"Camera {self._current_cam_id:02d} ROI configuration saved.")

    def _reset_active_or_all(self) -> None:
        z = self._current_zone()
        if z is not None:
            z.points = []
            self.canvas.set_custom_zones(self._zones, self._selected_zone_id)
            self._refresh_zones_list()
        else:
            self.canvas.reset_draft()
            self.canvas.reset_lines_draft()
        self._refresh_coords_table()

    def _on_geometry_changed(self, _payload=None) -> None:
        self._sync_zones_from_canvas()
        self._refresh_zones_list()
        self._refresh_coords_table()

    def _refresh_coords_table(self) -> None:
        cfg = self.canvas.get_full_roi_schema()
        fw, fh = self.canvas.get_frame_dimensions()
        rows: list[list[str]] = []
        for z in self._zones:
            for idx, p in enumerate(z.points):
                rows.append([f"{z.name} P{idx + 1}", f"{p.x:.4f}", f"{p.y:.4f}", str(int(round(p.x * fw))), str(int(round(p.y * fh)))])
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
        self.coords_table.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for c, v in enumerate(vals):
                self.coords_table.setItem(r, c, QTableWidgetItem(v))

    def refresh_video(self) -> None:
        pkt = self.coordinator.camera_manager.get_latest_frame(self._current_cam_id)
        frame = pkt.frame if pkt is not None else self._reference_frames.get(self._current_cam_id)
        if pkt is not None and pkt.frame is not None:
            self._reference_frames[self._current_cam_id] = pkt.frame.copy()

        worker = self.coordinator.workers.get(self._current_cam_id)
        tracked = []
        if self._preview_mode and frame is not None and worker is not None:
            # Dry-run test detection strictly without modifying DB/events/occupancy
            tracked = worker.preview_roi_detections(frame)
            self.preview_result_lbl.setText(
                f"Dry-Run ROI Preview Active: {len(tracked)} detection(s) simulated (no DB/occupancy mutation)."
            )
        elif not self._preview_mode:
            self.preview_result_lbl.setText("")

        cfg_preview = self.canvas.get_full_roi_schema() if self._preview_mode else None
        roi_preview = PolygonROISchema(camera_id=self._current_cam_id, points=self.canvas.get_draft_points()) if self._preview_mode else None
        lines_preview = self.canvas.get_lines_schema() if self._preview_mode else None
        self.canvas.set_frame(
            frame,
            tracked=tracked if self._preview_mode else [],
            roi=roi_preview,
            lines_cfg=lines_preview,
            roi_cfg=cfg_preview,
            frame_seq=pkt.sequence if pkt else -1,
        )
