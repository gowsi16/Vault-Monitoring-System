"""Aspect-ratio-preserving interactive video canvas for Polygon ROI & Dual Entry/Exit Line editing."""

from __future__ import annotations

import math
import re
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from vault_monitor.models.schemas import (
    ActivityStatus,
    Camera2LinesSchema,
    CrossingState,
    PolygonPoint,
    PolygonROISchema,
    ROIConfigSchema,
    ROIZoneItem,
    TrackedPerson,
    VirtualLineSchema,
)

_SKELETON_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

_DOORWAY_ACTIONS = {
    ActivityStatus.ENTERING_VAULT.value: "Entering",
    ActivityStatus.ENTERED_VAULT.value: "Entered",
    ActivityStatus.EXITING_VAULT.value: "Exiting",
    ActivityStatus.EXITED_VAULT.value: "Exited",
}

_PERSON_ID_RE = re.compile(r"^\s*person\s*0*(\d+)\b", re.IGNORECASE)

_PERSON_PALETTE = (
    "#3fb950",  # Person 1: Emerald Green
    "#58a6ff",  # Person 2: Sky Blue
    "#d2a8ff",  # Person 3: Lavender Purple
    "#f0883e",  # Person 4: Amber Orange
    "#39c5cf",  # Person 5: Cyan
    "#ff7b72",  # Person 6: Coral Red
    "#7ee787",  # Person 7: Mint Green
    "#a5d6ff",  # Person 8: Ice Blue
    "#ffa657",  # Person 9: Warm Peach
    "#ff9bce",  # Person 10: Rose Pink
)
_UNCONFIRMED_BOX_COLOR = "#e3b341"


def parse_person_number(identity_label: str | None) -> int | None:
    """Extract permanent person number from labels like 'Person 1' or 'PERSON 01 | ...'."""
    if not identity_label:
        return None
    m = _PERSON_ID_RE.match(identity_label)
    if not m:
        return None
    num = int(m.group(1))
    return num if num > 0 else None


def identity_box_color(person_num: int | None) -> QColor:
    """Return a consistent high-contrast color per permanent person identity."""
    if person_num is not None:
        return QColor(_PERSON_PALETTE[(person_num - 1) % len(_PERSON_PALETTE)])
    return QColor(_UNCONFIRMED_BOX_COLOR)


class VideoCanvas(QWidget):
    """Renders live feeds, AI overlays, Camera 1 Polygon ROI, and Camera 2 ENTRY/EXIT virtual lines."""

    polygon_changed = Signal(list)  # list[PolygonPoint]
    lines_changed = Signal(object)  # Camera2LinesSchema
    direction_changed = Signal(float, float)
    double_clicked = Signal()

    def __init__(self, placeholder_text: str = "Camera feed not connected", interactive: bool = False) -> None:
        super().__init__()
        self.placeholder_text = placeholder_text
        self.interactive = interactive
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 200)
        self.setMouseTracking(interactive)

        self._qimage: QImage | None = None
        self._display_backing: np.ndarray | None = None
        self._last_frame_seq: int = -1
        self._last_view_ts: Any = None
        self.max_display_width: int | None = None
        self._frame_w: int = 1280
        self._frame_h: int = 720
        self._camera_id: int = 1
        self._tracked: list[TrackedPerson] = []
        self._roi: PolygonROISchema | None = None
        self._lines_cfg: Camera2LinesSchema | None = None
        self._roi_cfg: ROIConfigSchema | None = None
        self._show_ai_overlays: bool = True
        self._detailed_overlay: bool = True
        self._status_banner: str = ""

        # Editor mode: "POLYGON" or "LINES" (all overlays remain visible)
        self._editor_mode: str = "POLYGON"  # "POLYGON" | "RECTANGLE" | "LINES"
        self._active_poly_target: str = "DOORWAY"  # "DOORWAY" | "INSIDE" | "OUTSIDE" | "CUSTOM"
        self._rect_start_pt: PolygonPoint | None = None
        self._rect_end_pt: PolygonPoint | None = None
        self._custom_zones: list[ROIZoneItem] = []
        self._active_custom_zone_id: str | None = None

        # Polygon interactive editing state
        self._drawing_active: bool = False
        self._polygon_closed: bool = False
        self._inside_closed: bool = False
        self._outside_closed: bool = False
        self._direction_pick_mode: bool = False
        self._draft_points: list[PolygonPoint] = []  # Doorway polygon
        self._inside_region_pts: list[PolygonPoint] = []
        self._outside_region_pts: list[PolygonPoint] = []
        self._entry_dx: float = 0.0
        self._entry_dy: float = 1.0
        self._locked: bool = False
        self._drag_vertex_idx: int | None = None
        self._dir_drag_start: QPointF | None = None

        # Dual virtual line interactive editing state
        self._active_line_target: str | None = None  # "OUTER_LINE" | "INNER_LINE" | "ENTRY_LINE" | "EXIT_LINE"
        self._line_first_pt: PolygonPoint | None = None
        self._hover_norm_pt: PolygonPoint | None = None
        self._entry_line: VirtualLineSchema | None = None
        self._exit_line: VirtualLineSchema | None = None
        self._outer_line: VirtualLineSchema | None = None
        self._inner_line: VirtualLineSchema | None = None
        self._drag_line_handle: tuple[str, int] | None = None

    def set_frame(
        self,
        frame_bgr: np.ndarray | None,
        tracked: list[TrackedPerson] | None = None,
        roi: PolygonROISchema | None = None,
        lines_cfg: Camera2LinesSchema | None = None,
        roi_cfg: ROIConfigSchema | None = None,
        status_banner: str = "",
        frame_seq: int = -1,
        tracked_updated_at: Any = None,
    ) -> None:
        needs_repaint = (
            status_banner != self._status_banner
            or tracked_updated_at != self._last_view_ts
            or (tracked_updated_at is None and bool(tracked))
        )
        self._status_banner = status_banner
        self._last_view_ts = tracked_updated_at

        if frame_bgr is not None and frame_bgr.size > 0:
            if frame_seq < 0 or frame_seq != self._last_frame_seq or self._qimage is None:
                h, w = frame_bgr.shape[:2]
                self._frame_w = w
                self._frame_h = h
                max_disp_w = self.max_display_width or (1280 if self.interactive else 960)
                if w > max_disp_w:
                    scale = max_disp_w / float(w)
                    disp_w = max_disp_w
                    disp_h = max(1, int(round(h * scale)))
                    buf = cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
                else:
                    disp_w, disp_h = w, h
                    buf = np.ascontiguousarray(frame_bgr).copy()
                # Hold contiguous BGR buffer alongside QImage (zero BGR->RGB copy via Format_BGR888)
                self._display_backing = buf
                self._qimage = QImage(buf.data, disp_w, disp_h, int(buf.strides[0]), QImage.Format_BGR888)
                self._last_frame_seq = frame_seq
                needs_repaint = True
        else:
            if self._qimage is not None or self._last_frame_seq != -1:
                self._qimage = None
                self._display_backing = None
                self._last_frame_seq = -1
                needs_repaint = True

        self._tracked = tracked or []
        if not self.interactive:
            if roi != self._roi or lines_cfg != self._lines_cfg or roi_cfg != self._roi_cfg:
                self._roi = roi
                self._lines_cfg = lines_cfg
                self._roi_cfg = roi_cfg
                needs_repaint = True
        if needs_repaint:
            self.update()

    # ---------- Unified Polygon + Dual Virtual Line Editor API ----------

    def _active_poly_list(self) -> list[PolygonPoint]:
        if self._active_poly_target == "INSIDE":
            return self._inside_region_pts
        if self._active_poly_target == "OUTSIDE":
            return self._outside_region_pts
        if self._active_poly_target == "CUSTOM":
            z = self._get_active_custom_zone()
            return z.points if z is not None else self._draft_points
        return self._draft_points

    def _get_active_custom_zone(self) -> ROIZoneItem | None:
        if self._active_custom_zone_id is None:
            return None
        return next((z for z in self._custom_zones if z.id == self._active_custom_zone_id), None)

    def _set_active_poly_closed(self, val: bool) -> None:
        if self._active_poly_target == "INSIDE":
            self._inside_closed = val
        elif self._active_poly_target == "OUTSIDE":
            self._outside_closed = val
        elif self._active_poly_target == "CUSTOM":
            self._polygon_closed = val
        else:
            self._polygon_closed = val

    def _is_active_poly_closed(self) -> bool:
        if self._active_poly_target == "INSIDE":
            return self._inside_closed
        if self._active_poly_target == "OUTSIDE":
            return self._outside_closed
        if self._active_poly_target == "CUSTOM":
            z = self._get_active_custom_zone()
            return bool(z and len(z.points) >= 3)
        return self._polygon_closed

    def set_polygon_target(self, target: str) -> None:
        """target: 'DOORWAY' | 'INSIDE' | 'OUTSIDE' | 'CUSTOM'."""
        self._active_poly_target = target if target in ("DOORWAY", "INSIDE", "OUTSIDE", "CUSTOM") else "DOORWAY"
        self.set_drawing_mode(True)

    def set_custom_zones(self, zones: list[ROIZoneItem], active_zone_id: str | None = None) -> None:
        self._custom_zones = [z.model_copy(deep=True) for z in zones]
        self._active_custom_zone_id = active_zone_id
        self.update()

    def get_custom_zones(self) -> list[ROIZoneItem]:
        return [z.model_copy(deep=True) for z in self._custom_zones]

    def start_rectangle_drawing(self, target: str = "DOORWAY") -> None:
        if self._locked:
            return
        self._active_poly_target = target if target in ("DOORWAY", "INSIDE", "OUTSIDE", "CUSTOM") else "DOORWAY"
        self._editor_mode = "RECTANGLE"
        self._drawing_active = True
        self._active_line_target = None
        self._rect_start_pt = None
        self._rect_end_pt = None
        self._active_poly_list().clear()
        self._set_active_poly_closed(False)
        self.update()

    def load_full_roi_for_editing(self, cfg: ROIConfigSchema) -> None:
        """Load Doorway polygon, Inside/Outside regions, and Outer/Inner/legacy lines together."""
        self._camera_id = cfg.camera_id
        self._roi_cfg = cfg
        self._roi = PolygonROISchema(camera_id=cfg.camera_id, points=list(cfg.polygon_points), locked=cfg.locked)
        self._lines_cfg = Camera2LinesSchema(
            camera_id=cfg.camera_id,
            entry_line=cfg.entry_line,
            exit_line=cfg.exit_line,
            outer_line=cfg.outer_line,
            inner_line=cfg.inner_line,
            locked=cfg.locked,
        )
        self._draft_points = [PolygonPoint(x=p.x, y=p.y) for p in cfg.polygon_points]
        self._inside_region_pts = [PolygonPoint(x=p.x, y=p.y) for p in cfg.inside_region]
        self._outside_region_pts = [PolygonPoint(x=p.x, y=p.y) for p in cfg.outside_region]
        self._custom_zones = [z.model_copy(deep=True) for z in getattr(cfg, "zones", [])]
        self._active_custom_zone_id = self._custom_zones[0].id if self._custom_zones else None
        self._polygon_closed = len(self._draft_points) >= 3
        self._inside_closed = len(self._inside_region_pts) >= 3
        self._outside_closed = len(self._outside_region_pts) >= 3
        self._rect_start_pt = None
        self._rect_end_pt = None
        self._entry_dx = cfg.entry_direction_dx
        self._entry_dy = cfg.entry_direction_dy
        self._entry_line = cfg.entry_line.model_copy(deep=True) if cfg.entry_line else None
        self._exit_line = cfg.exit_line.model_copy(deep=True) if cfg.exit_line else None
        self._outer_line = cfg.outer_line.model_copy(deep=True) if cfg.outer_line else None
        self._inner_line = cfg.inner_line.model_copy(deep=True) if cfg.inner_line else None
        self._locked = cfg.locked
        self._drawing_active = False
        self._active_line_target = None
        self._line_first_pt = None
        self.update()

    def get_full_roi_schema(self) -> ROIConfigSchema:
        has_lines = bool(self._outer_line or self._inner_line or self._entry_line or self._exit_line)
        rtype = "COMBINED" if (len(self._draft_points) >= 3 and has_lines) else ("DUAL_LINES" if has_lines else "POLYGON")
        return ROIConfigSchema(
            camera_id=self._camera_id,
            roi_type=rtype,
            polygon_points=[PolygonPoint(x=p.x, y=p.y) for p in self._draft_points],
            inside_region=[PolygonPoint(x=p.x, y=p.y) for p in self._inside_region_pts],
            outside_region=[PolygonPoint(x=p.x, y=p.y) for p in self._outside_region_pts],
            zones=[z.model_copy(deep=True) for z in self._custom_zones],
            entry_line=self._entry_line.model_copy(deep=True) if self._entry_line else None,
            exit_line=self._exit_line.model_copy(deep=True) if self._exit_line else None,
            outer_line=self._outer_line.model_copy(deep=True) if self._outer_line else None,
            inner_line=self._inner_line.model_copy(deep=True) if self._inner_line else None,
            entry_direction_dx=self._entry_dx,
            entry_direction_dy=self._entry_dy,
            locked=self._locked,
            reference_width=self._frame_w,
            reference_height=self._frame_h,
        )

    def load_zone_and_lines(self, roi: PolygonROISchema, lines_cfg: Camera2LinesSchema) -> None:
        """Load both Polygon ROI and Virtual lines for simultaneous display and editing."""
        self._camera_id = roi.camera_id
        self._roi = roi
        self._lines_cfg = lines_cfg
        self._draft_points = [PolygonPoint(x=p.x, y=p.y) for p in roi.points]
        self._polygon_closed = len(self._draft_points) >= 3
        self._entry_dx = roi.entry_direction_dx
        self._entry_dy = roi.entry_direction_dy
        self._entry_line = lines_cfg.entry_line.model_copy(deep=True) if lines_cfg.entry_line else None
        self._exit_line = lines_cfg.exit_line.model_copy(deep=True) if lines_cfg.exit_line else None
        self._outer_line = lines_cfg.outer_line.model_copy(deep=True) if lines_cfg.outer_line else None
        self._inner_line = lines_cfg.inner_line.model_copy(deep=True) if lines_cfg.inner_line else None
        self._locked = bool(roi.locked or lines_cfg.locked)
        self._drawing_active = False
        self._active_line_target = None
        self._line_first_pt = None
        self.update()

    def load_roi_for_editing(self, roi: PolygonROISchema) -> None:
        self._camera_id = roi.camera_id
        self._editor_mode = "POLYGON"
        self._roi = roi
        self._draft_points = [PolygonPoint(x=p.x, y=p.y) for p in roi.points]
        self._polygon_closed = len(self._draft_points) >= 3
        self._drawing_active = False
        self._active_line_target = None
        self._entry_dx = roi.entry_direction_dx
        self._entry_dy = roi.entry_direction_dy
        self._locked = roi.locked
        self.update()

    def set_drawing_mode(self, active: bool) -> None:
        if self._locked:
            return
        self._editor_mode = "POLYGON"
        self._active_line_target = None
        self._line_first_pt = None
        self._drawing_active = active
        self._direction_pick_mode = False
        if active and self._is_active_poly_closed():
            self._active_poly_list().clear()
            self._set_active_poly_closed(False)
        self.update()

    def set_direction_pick_mode(self, active: bool) -> None:
        if self._locked:
            return
        self._direction_pick_mode = active
        self._drawing_active = False
        self.update()

    def close_polygon(self) -> bool:
        pts = self._active_poly_list()
        if len(pts) >= 3:
            self._set_active_poly_closed(True)
            self._drawing_active = False
            self.polygon_changed.emit(list(pts))
            self.update()
            return True
        return False

    def undo_last_point(self) -> None:
        if self._locked:
            return
        pts = self._active_poly_list()
        if pts:
            pts.pop()
            if len(pts) < 3:
                self._set_active_poly_closed(False)
            self.polygon_changed.emit(list(pts))
            self.update()

    def reset_draft(self) -> None:
        if self._locked:
            return
        self._active_poly_list().clear()
        self._set_active_poly_closed(False)
        self._drawing_active = False
        self.polygon_changed.emit([])
        self.update()

    def get_draft_points(self) -> list[PolygonPoint]:
        return list(self._draft_points)

    def get_entry_direction(self) -> tuple[float, float]:
        return self._entry_dx, self._entry_dy

    def set_entry_direction(self, dx: float, dy: float) -> None:
        mag = math.hypot(dx, dy)
        if mag > 1e-6:
            self._entry_dx = dx / mag
            self._entry_dy = dy / mag
            self.update()

    # ---------- Dual Virtual Line Editor API (Camera 2) ----------

    def load_lines_for_editing(self, lines_cfg: Camera2LinesSchema) -> None:
        self._camera_id = lines_cfg.camera_id
        self._editor_mode = "LINES"
        self._lines_cfg = lines_cfg
        self._entry_line = lines_cfg.entry_line.model_copy(deep=True) if lines_cfg.entry_line else None
        self._exit_line = lines_cfg.exit_line.model_copy(deep=True) if lines_cfg.exit_line else None
        self._outer_line = lines_cfg.outer_line.model_copy(deep=True) if lines_cfg.outer_line else None
        self._inner_line = lines_cfg.inner_line.model_copy(deep=True) if lines_cfg.inner_line else None
        self._locked = lines_cfg.locked
        self._active_line_target = None
        self._line_first_pt = None
        self._drawing_active = False
        self.update()

    def start_line_drawing(self, target: str) -> None:
        """target: 'OUTER_LINE', 'INNER_LINE', 'ENTRY_LINE', or 'EXIT_LINE'."""
        if self._locked:
            return
        self._editor_mode = "LINES"
        self._drawing_active = False
        self._active_line_target = target
        self._line_first_pt = None
        self.update()

    def _get_line_by_name(self, name: str) -> VirtualLineSchema | None:
        return {
            "ENTRY_LINE": self._entry_line,
            "EXIT_LINE": self._exit_line,
            "OUTER_LINE": self._outer_line,
            "INNER_LINE": self._inner_line,
        }.get(name)

    def flip_line_direction(self, target: str) -> None:
        if self._locked:
            return
        self._editor_mode = "LINES"
        line = self._get_line_by_name(target)
        if line is not None:
            line.direction_dx = -line.direction_dx
            line.direction_dy = -line.direction_dy
            self.lines_changed.emit(self.get_lines_schema())
            self.update()

    def reset_lines_draft(self) -> None:
        if self._locked:
            return
        self._entry_line = None
        self._exit_line = None
        self._outer_line = None
        self._inner_line = None
        self._active_line_target = None
        self._line_first_pt = None
        self.lines_changed.emit(self.get_lines_schema())
        self.update()

    def get_lines_schema(self) -> Camera2LinesSchema:
        return Camera2LinesSchema(
            camera_id=self._camera_id,
            entry_line=self._entry_line.model_copy(deep=True) if self._entry_line else None,
            exit_line=self._exit_line.model_copy(deep=True) if self._exit_line else None,
            outer_line=self._outer_line.model_copy(deep=True) if self._outer_line else None,
            inner_line=self._inner_line.model_copy(deep=True) if self._inner_line else None,
            locked=self._locked,
            reference_width=self._frame_w,
            reference_height=self._frame_h,
        )

    # ---------- Helpers ----------

    def get_frame_dimensions(self) -> tuple[int, int]:
        return self._frame_w, self._frame_h

    def set_show_ai_overlays(self, enabled: bool) -> None:
        self._show_ai_overlays = enabled
        self.update()

    def set_detailed_overlay(self, enabled: bool) -> None:
        """Control whether zones, crossing lines, IDs and states render alongside detection boxes."""
        self._detailed_overlay = bool(enabled)
        self.update()

    def _compute_image_rect(self) -> QRectF:
        w = max(1, self.width())
        h = max(1, self.height())
        fw = max(1, self._frame_w)
        fh = max(1, self._frame_h)
        scale = min(w / fw, h / fh)
        dw = fw * scale
        dh = fh * scale
        ox = (w - dw) * 0.5
        oy = (h - dh) * 0.5
        return QRectF(ox, oy, dw, dh)

    def _norm_to_widget(self, nx: float, ny: float, rect: QRectF) -> QPointF:
        return QPointF(rect.left() + nx * rect.width(), rect.top() + ny * rect.height())

    def _widget_to_norm(self, pt: QPointF, rect: QRectF) -> PolygonPoint | None:
        if rect.width() <= 1 or rect.height() <= 1:
            return None
        nx = min(1.0, max(0.0, (pt.x() - rect.left()) / rect.width()))
        ny = min(1.0, max(0.0, (pt.y() - rect.top()) / rect.height()))
        return PolygonPoint(x=nx, y=ny)

    @staticmethod
    def _default_normal(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
        vx, vy = x2 - x1, y2 - y1
        mag = math.hypot(vx, vy)
        if mag < 1e-6:
            return (0.0, 1.0)
        nx, ny = -vy / mag, vx / mag
        if ny < 0:
            nx, ny = -nx, -ny
        return (nx, ny)

    # ---------- Mouse Events ----------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self.interactive or self._locked or event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)

        rect = self._compute_image_rect()
        pos = event.position()

        if self._editor_mode == "LINES":
            norm_pt = self._widget_to_norm(pos, rect)
            if not norm_pt:
                return
            if self._active_line_target:
                if self._line_first_pt is None:
                    self._line_first_pt = norm_pt
                    self._hover_norm_pt = norm_pt
                    self.update()
                else:
                    nx, ny = self._default_normal(
                        self._line_first_pt.x, self._line_first_pt.y, norm_pt.x, norm_pt.y
                    )
                    if self._active_line_target in ("EXIT_LINE", "INNER_LINE"):
                        nx, ny = -nx, -ny
                    new_line = VirtualLineSchema(
                        name=self._active_line_target,
                        x1=self._line_first_pt.x,
                        y1=self._line_first_pt.y,
                        x2=norm_pt.x,
                        y2=norm_pt.y,
                        direction_dx=nx,
                        direction_dy=ny,
                        enabled=True,
                    )
                    if self._active_line_target == "ENTRY_LINE":
                        self._entry_line = new_line
                    elif self._active_line_target == "EXIT_LINE":
                        self._exit_line = new_line
                    elif self._active_line_target == "OUTER_LINE":
                        self._outer_line = new_line
                    elif self._active_line_target == "INNER_LINE":
                        self._inner_line = new_line
                    self._line_first_pt = None
                    self._active_line_target = None
                    self.lines_changed.emit(self.get_lines_schema())
                    self.update()
                return

            # Endpoint dragging when not actively drawing a new line
            for name, line in (
                ("OUTER_LINE", self._outer_line),
                ("INNER_LINE", self._inner_line),
                ("ENTRY_LINE", self._entry_line),
                ("EXIT_LINE", self._exit_line),
            ):
                if line is None:
                    continue
                p1 = self._norm_to_widget(line.x1, line.y1, rect)
                p2 = self._norm_to_widget(line.x2, line.y2, rect)
                if math.hypot(pos.x() - p1.x(), pos.y() - p1.y()) <= 11.0:
                    self._drag_line_handle = (name, 1)
                    return
                if math.hypot(pos.x() - p2.x(), pos.y() - p2.y()) <= 11.0:
                    self._drag_line_handle = (name, 2)
                    return
            return

        # Rectangle drawing mode (click-drag or two clicks)
        if self._editor_mode == "RECTANGLE" and self._drawing_active:
            norm_pt = self._widget_to_norm(pos, rect)
            if not norm_pt:
                return
            if self._rect_start_pt is None:
                self._rect_start_pt = norm_pt
                self._rect_end_pt = norm_pt
                self.update()
            else:
                self._finalize_rectangle(self._rect_start_pt, norm_pt)
            return

        # Polygon mode
        if self._direction_pick_mode:
            self._dir_drag_start = pos
            return

        active_pts = self._active_poly_list()
        if self._is_active_poly_closed() and not self._drawing_active:
            for idx, p in enumerate(active_pts):
                wpt = self._norm_to_widget(p.x, p.y, rect)
                if math.hypot(pos.x() - wpt.x(), pos.y() - wpt.y()) <= 11.0:
                    self._drag_vertex_idx = idx
                    return

        if self._drawing_active:
            if len(active_pts) >= 3:
                first_pt = self._norm_to_widget(active_pts[0].x, active_pts[0].y, rect)
                if math.hypot(pos.x() - first_pt.x(), pos.y() - first_pt.y()) <= 14.0:
                    self.close_polygon()
                    return
            norm_pt = self._widget_to_norm(pos, rect)
            if norm_pt:
                active_pts.append(norm_pt)
                self.polygon_changed.emit(list(active_pts))
                self.update()

    def _finalize_rectangle(self, p1: PolygonPoint, p2: PolygonPoint) -> None:
        x1, x2 = min(p1.x, p2.x), max(p1.x, p2.x)
        y1, y2 = min(p1.y, p2.y), max(p1.y, p2.y)
        if (x2 - x1) < 0.01 or (y2 - y1) < 0.01:
            return
        rect_pts = [
            PolygonPoint(x=x1, y=y1),
            PolygonPoint(x=x2, y=y1),
            PolygonPoint(x=x2, y=y2),
            PolygonPoint(x=x1, y=y2),
        ]
        target_list = self._active_poly_list()
        target_list.clear()
        target_list.extend(rect_pts)
        self._set_active_poly_closed(True)
        self._drawing_active = False
        self._editor_mode = "POLYGON"
        self._rect_start_pt = None
        self._rect_end_pt = None
        self.polygon_changed.emit(list(target_list))
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self.interactive or self._locked:
            return super().mouseMoveEvent(event)
        rect = self._compute_image_rect()
        if self._editor_mode == "RECTANGLE" and self._drawing_active and self._rect_start_pt is not None:
            norm_pt = self._widget_to_norm(event.position(), rect)
            if norm_pt is not None:
                self._rect_end_pt = norm_pt
                self.update()
            return
        if self._editor_mode == "LINES":
            norm_pt = self._widget_to_norm(event.position(), rect)
            if self._active_line_target and self._line_first_pt is not None and norm_pt is not None:
                self._hover_norm_pt = norm_pt
                self.update()
            elif self._drag_line_handle is not None and norm_pt is not None:
                name, idx = self._drag_line_handle
                line = self._get_line_by_name(name)
                if line is not None:
                    if idx == 1:
                        line.x1, line.y1 = norm_pt.x, norm_pt.y
                    else:
                        line.x2, line.y2 = norm_pt.x, norm_pt.y
                    self.lines_changed.emit(self.get_lines_schema())
                    self.update()
            return

        if self._drag_vertex_idx is not None:
            norm_pt = self._widget_to_norm(event.position(), rect)
            active_pts = self._active_poly_list()
            if norm_pt and 0 <= self._drag_vertex_idx < len(active_pts):
                active_pts[self._drag_vertex_idx] = norm_pt
                self.polygon_changed.emit(list(active_pts))
                self.update()
        elif self._direction_pick_mode and self._dir_drag_start is not None:
            dx = event.position().x() - self._dir_drag_start.x()
            dy = event.position().y() - self._dir_drag_start.y()
            mag = math.hypot(dx, dy)
            if mag > 8.0:
                self._entry_dx = dx / mag
                self._entry_dy = dy / mag
                self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._editor_mode == "RECTANGLE" and self._drawing_active and self._rect_start_pt is not None:
            norm_pt = self._widget_to_norm(event.position(), self._compute_image_rect())
            if norm_pt is not None and (
                abs(norm_pt.x - self._rect_start_pt.x) > 0.02 or abs(norm_pt.y - self._rect_start_pt.y) > 0.02
            ):
                self._finalize_rectangle(self._rect_start_pt, norm_pt)
            return
        if self._drag_vertex_idx is not None:
            self._drag_vertex_idx = None
        if self._drag_line_handle is not None:
            self._drag_line_handle = None
        if self._direction_pick_mode and self._dir_drag_start is not None:
            dx = event.position().x() - self._dir_drag_start.x()
            dy = event.position().y() - self._dir_drag_start.y()
            mag = math.hypot(dx, dy)
            if mag > 8.0:
                self._entry_dx = dx / mag
                self._entry_dy = dy / mag
                self.direction_changed.emit(self._entry_dx, self._entry_dy)
            self._dir_drag_start = None
            self._direction_pick_mode = False
            self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if not self.interactive:
            self.double_clicked.emit()
            return
        if (
            self.interactive
            and self._editor_mode == "POLYGON"
            and not self._locked
            and self._drawing_active
            and len(self._active_poly_list()) >= 3
        ):
            self.close_polygon()

    # ---------- Painting ----------

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#090c10"))

        rect = self._compute_image_rect()
        if self._qimage is not None:
            painter.drawImage(rect, self._qimage)
        else:
            painter.fillRect(rect, QColor("#11161d"))
            painter.setPen(QColor("#8b949e"))
            painter.setFont(QFont("Segoe UI", 11))
            painter.drawText(rect, Qt.AlignCenter, self._status_banner or self.placeholder_text)

        if self._show_ai_overlays and self._qimage is not None:
            self._paint_tracks(painter, rect)

        if self.interactive:
            self._paint_polygon(
                painter,
                rect,
                points=self._outside_region_pts,
                closed=self._outside_closed,
                locked=self._locked,
                show_handles=(self._editor_mode == "POLYGON" and self._active_poly_target == "OUTSIDE"),
                base_color="#f0883e",
                zone_label="OUTSIDE",
            )
            self._paint_polygon(
                painter,
                rect,
                points=self._inside_region_pts,
                closed=self._inside_closed,
                locked=self._locked,
                show_handles=(self._editor_mode == "POLYGON" and self._active_poly_target == "INSIDE"),
                base_color="#2ea043",
                zone_label="INSIDE",
            )
            self._paint_polygon(
                painter,
                rect,
                points=self._draft_points,
                closed=self._polygon_closed,
                locked=self._locked,
                show_handles=(self._editor_mode == "POLYGON" and self._active_poly_target == "DOORWAY"),
                base_color="#388bfd",
                zone_label="DOORWAY",
            )
            cat_colors = {
                "Entrance": "#22C55E",
                "Exit": "#EF4444",
                "Doorway / Crossing": "#3B82F6",
                "Monitoring Zone": "#38BDF8",
                "Restricted Zone": "#F59E0B",
            }
            for zone in self._custom_zones:
                if not zone.enabled and zone.id != self._active_custom_zone_id:
                    continue
                zcol = cat_colors.get(zone.category, "#38BDF8")
                is_active = self._active_poly_target == "CUSTOM" and zone.id == self._active_custom_zone_id
                lbl = f"{zone.name} [{zone.category}]" + ("" if zone.enabled else " (Disabled)")
                self._paint_polygon(
                    painter,
                    rect,
                    points=zone.points,
                    closed=len(zone.points) >= 3,
                    locked=self._locked or (not zone.enabled),
                    show_handles=is_active,
                    base_color=zcol,
                    zone_label=lbl,
                )
            if self._editor_mode == "RECTANGLE" and self._rect_start_pt and self._rect_end_pt:
                p1 = self._norm_to_widget(self._rect_start_pt.x, self._rect_start_pt.y, rect)
                p2 = self._norm_to_widget(self._rect_end_pt.x, self._rect_end_pt.y, rect)
                r = QRectF(p1, p2).normalized()
                painter.setBrush(QColor(59, 130, 246, 40))
                painter.setPen(QPen(QColor("#3B82F6"), 2.0, Qt.DashLine))
                painter.drawRect(r)
            self._paint_lines(
                painter,
                rect,
                entry_line=self._entry_line,
                exit_line=self._exit_line,
                outer_line=self._outer_line,
                inner_line=self._inner_line,
                show_handles=(self._editor_mode == "LINES"),
            )
        else:
            if self._detailed_overlay and self._show_ai_overlays:
                if self._roi_cfg is not None:
                    if len(self._roi_cfg.outside_region) >= 3:
                        self._paint_polygon(painter, rect, self._roi_cfg.outside_region, True, self._roi_cfg.locked, False, "#f0883e", "OUTSIDE")
                    if len(self._roi_cfg.inside_region) >= 3:
                        self._paint_polygon(painter, rect, self._roi_cfg.inside_region, True, self._roi_cfg.locked, False, "#2ea043", "INSIDE")
                if self._roi is not None and len(self._roi.points) >= 3:
                    self._paint_polygon(
                        painter,
                        rect,
                        points=self._roi.points,
                        closed=True,
                        locked=self._roi.locked,
                        show_handles=False,
                        base_color="#388bfd",
                        zone_label="DOORWAY",
                    )
                lines_src = self._lines_cfg
                if lines_src is not None or self._roi_cfg is not None:
                    self._paint_lines(
                        painter,
                        rect,
                        entry_line=lines_src.entry_line if lines_src else (self._roi_cfg.entry_line if self._roi_cfg else None),
                        exit_line=lines_src.exit_line if lines_src else (self._roi_cfg.exit_line if self._roi_cfg else None),
                        outer_line=(lines_src.outer_line if lines_src else None) or (self._roi_cfg.outer_line if self._roi_cfg else None),
                        inner_line=(lines_src.inner_line if lines_src else None) or (self._roi_cfg.inner_line if self._roi_cfg else None),
                        show_handles=False,
                    )

        if self._status_banner and self._qimage is not None:
            painter.setPen(QColor("#f0883e"))
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
            painter.drawText(rect.adjusted(10, 8, -10, -8), Qt.AlignTop | Qt.AlignLeft, self._status_banner)

    def _paint_polygon(
        self,
        painter: QPainter,
        rect: QRectF,
        points: list[PolygonPoint],
        closed: bool,
        locked: bool,
        show_handles: bool,
        base_color: str = "#388bfd",
        zone_label: str = "",
    ) -> None:
        if not points:
            return
        qpts = [self._norm_to_widget(p.x, p.y, rect) for p in points]
        color = QColor("#3fb950") if (locked and base_color == "#388bfd") else QColor(base_color)
        if not closed:
            color = QColor("#d29922")

        if closed and len(qpts) >= 3:
            fill = QColor(color)
            fill.setAlpha(36)
            painter.setBrush(fill)
            painter.setPen(QPen(color, 2.2))
            painter.drawPolygon(QPolygonF(qpts))
            if zone_label:
                cx = sum(p.x() for p in qpts) / len(qpts)
                cy = sum(p.y() for p in qpts) / len(qpts)
                painter.setPen(color)
                painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                painter.drawText(QPointF(cx - 24, cy), zone_label)
        else:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(color, 2.0, Qt.DashLine))
            for i in range(len(qpts) - 1):
                painter.drawLine(qpts[i], qpts[i + 1])

        if show_handles:
            for idx, qp in enumerate(qpts):
                painter.setBrush(QColor("#ffffff") if idx > 0 else QColor("#f0883e"))
                painter.setPen(QPen(color, 2))
                painter.drawEllipse(qp, 5.5, 5.5)
                painter.setPen(QColor("#e6edf3"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                painter.drawText(QPointF(qp.x() + 7, qp.y() - 5), str(idx + 1))

    def _paint_lines(
        self,
        painter: QPainter,
        rect: QRectF,
        entry_line: VirtualLineSchema | None,
        exit_line: VirtualLineSchema | None,
        show_handles: bool,
        outer_line: VirtualLineSchema | None = None,
        inner_line: VirtualLineSchema | None = None,
    ) -> None:
        line_specs = [
            (outer_line, QColor("#f0883e"), "OUTER LINE"),
            (inner_line, QColor("#39d353"), "INNER LINE"),
        ]
        if outer_line is None and entry_line is not None:
            line_specs.append((entry_line, QColor("#3fb950"), "ENTRY / OUTER LINE"))
        if inner_line is None and exit_line is not None:
            line_specs.append((exit_line, QColor("#f85149"), "EXIT / INNER LINE"))
        for line, color, label in line_specs:
            if line is None or not line.enabled:
                continue
            p1 = self._norm_to_widget(line.x1, line.y1, rect)
            p2 = self._norm_to_widget(line.x2, line.y2, rect)
            painter.setPen(QPen(color, 3.0))
            painter.drawLine(p1, p2)

            if show_handles:
                for p in (p1, p2):
                    painter.setBrush(QColor("#ffffff"))
                    painter.setPen(QPen(color, 2))
                    painter.drawEllipse(p, 5.5, 5.5)

            # Midpoint crossing direction arrow
            mx, my = (p1.x() + p2.x()) * 0.5, (p1.y() + p2.y()) * 0.5
            arrow_len = 34.0
            end = QPointF(mx + line.direction_dx * arrow_len, my + line.direction_dy * arrow_len)
            painter.setPen(QPen(color, 2.5))
            painter.drawLine(QPointF(mx, my), end)
            angle = math.atan2(line.direction_dy, line.direction_dx)
            for offset in (-0.45, 0.45):
                wing = QPointF(end.x() - 10.0 * math.cos(angle + offset), end.y() - 10.0 * math.sin(angle + offset))
                painter.drawLine(end, wing)
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
            painter.drawText(QPointF(end.x() + 6, end.y() + 4), label)

        # Rubber-band preview while drawing second point of a line
        if self.interactive and self._active_line_target and self._line_first_pt and self._hover_norm_pt:
            p1 = self._norm_to_widget(self._line_first_pt.x, self._line_first_pt.y, rect)
            p2 = self._norm_to_widget(self._hover_norm_pt.x, self._hover_norm_pt.y, rect)
            c = QColor("#3fb950") if self._active_line_target in ("ENTRY_LINE", "INNER_LINE") else QColor("#f0883e")
            painter.setPen(QPen(c, 2.0, Qt.DashLine))
            painter.drawLine(p1, p2)

    def _paint_tracks(self, painter: QPainter, rect: QRectF) -> None:
        fw = max(1, self._frame_w)
        fh = max(1, self._frame_h)
        detailed = self._detailed_overlay or self.interactive
        for p in self._tracked:
            x1, y1, x2, y2 = p.bbox
            tl = self._norm_to_widget(x1 / fw, y1 / fh, rect)
            br = self._norm_to_widget(x2 / fw, y2 / fh, rect)
            box_rect = QRectF(tl, br)

            person_num = parse_person_number(p.identity_label)
            c = identity_box_color(person_num)

            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(c, 2.2))
            painter.drawRect(box_rect)

            # Segmentation masks/polygons/contours are intentionally NOT rendered here;
            # YOLO11n-Seg continues running internally for isolation & OSNet feature extraction.
            if detailed:
                fx, fy = p.foot_point if p.foot_point != (0.0, 0.0) else ((x1 + x2) * 0.5, y2)
                fpt = self._norm_to_widget(fx / fw, fy / fh, rect)
                painter.setBrush(c)
                painter.setPen(QPen(QColor("#ffffff"), 1.5))
                painter.drawEllipse(fpt, 4.5, 4.5)

            if detailed and p.keypoints and len(p.keypoints) >= 17:
                painter.setPen(QPen(QColor("#79c0ff"), 1.5))
                for a, b in _SKELETON_EDGES:
                    xa, ya, ca = p.keypoints[a]
                    xb, yb, cb = p.keypoints[b]
                    if ca >= 0.25 and cb >= 0.25:
                        painter.drawLine(
                            self._norm_to_widget(xa / fw, ya / fh, rect),
                            self._norm_to_widget(xb / fw, yb / fh, rect),
                        )

            if detailed:
                base = f"Person {person_num}" if person_num is not None else "Unknown"
                label = f"{base} | T{p.track_id} | {p.crossing_state.value} ({int(p.confidence * 100)}%)"
                if person_num is not None and p.identity_score is not None:
                    label += f" | Sim {p.identity_score:.2f}"
            else:
                status_text = str(getattr(p, "activity_message", "") or "")
                reid_tokens = (
                    "Detecting Person",
                    "Capturing Appearance",
                    "Extracting Features",
                    "Identifying Person",
                    "Identified",
                    "Unknown Person",
                    "Identification Failed",
                    "Capturing Snapshot",
                    "Learning Person Profile",
                    "Matching Person",
                    "Retry Capture",
                    "New Person",
                )
                if person_num is not None:
                    compact_status = status_text.rsplit(" | ", 1)[-1] if " | " in status_text else status_text
                    label = compact_status if ("Identified" in compact_status) else f"Person {person_num}"
                elif any(token in status_text for token in reid_tokens):
                    label = status_text.rsplit(" | ", 1)[-1] if " | " in status_text else status_text
                elif p.track_id and int(p.track_id) > 0:
                    label = f"Unknown (Track {int(p.track_id)})"
                else:
                    label = "Unknown"

            painter.setFont(QFont("Segoe UI", 9 if detailed else 10, QFont.Bold))
            metrics = painter.fontMetrics()
            label = metrics.elidedText(label, Qt.ElideRight, max(0, int(rect.width()) - 10))
            tw = metrics.horizontalAdvance(label) + 12
            th = metrics.height() + 6
            ly = max(rect.top(), tl.y() - th)
            lx = max(rect.left(), min(tl.x(), rect.right() - tw))
            label_rect = QRectF(lx, ly, tw, th)
            painter.fillRect(label_rect, QColor(13, 17, 23, 225))
            painter.setPen(QPen(c, 1.0))
            painter.drawRect(label_rect)
            painter.setPen(c)
            painter.drawText(label_rect.adjusted(6, 0, -6, 0), Qt.AlignVCenter, label)
