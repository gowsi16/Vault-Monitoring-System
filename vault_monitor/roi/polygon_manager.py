"""Module 5: Polygon ROI Manager — normalized polygon storage, locking, and geometry math."""

from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from vault_monitor.database.manager import DatabaseManager
from vault_monitor.models.schemas import (
    Camera2LinesSchema,
    PolygonPoint,
    PolygonROISchema,
    ROIConfigSchema,
    ROIZoneItem,
    VirtualLineSchema,
)


def _sutherland_hodgman_clip_rect(
    polygon: list[tuple[float, float]],
    rect: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Clip a polygon against an axis-aligned rectangle (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = rect
    output = list(polygon)

    def clip_edge(
        pts: list[tuple[float, float]],
        inside_fn,
        intersect_fn,
    ) -> list[tuple[float, float]]:
        if not pts:
            return []
        res: list[tuple[float, float]] = []
        prev = pts[-1]
        prev_in = inside_fn(prev)
        for curr in pts:
            curr_in = inside_fn(curr)
            if curr_in:
                if not prev_in:
                    res.append(intersect_fn(prev, curr))
                res.append(curr)
            elif prev_in:
                res.append(intersect_fn(prev, curr))
            prev = curr
            prev_in = curr_in
        return res

    def intersect_x(p1: tuple[float, float], p2: tuple[float, float], x_edge: float) -> tuple[float, float]:
        dx = p2[0] - p1[0]
        if abs(dx) < 1e-9:
            return (x_edge, p1[1])
        t = (x_edge - p1[0]) / dx
        return (x_edge, p1[1] + t * (p2[1] - p1[1]))

    def intersect_y(p1: tuple[float, float], p2: tuple[float, float], y_edge: float) -> tuple[float, float]:
        dy = p2[1] - p1[1]
        if abs(dy) < 1e-9:
            return (p1[0], y_edge)
        t = (y_edge - p1[1]) / dy
        return (p1[0] + t * (p2[0] - p1[0]), y_edge)

    output = clip_edge(output, lambda p: p[0] >= x1, lambda a, b: intersect_x(a, b, x1))
    output = clip_edge(output, lambda p: p[0] <= x2, lambda a, b: intersect_x(a, b, x2))
    output = clip_edge(output, lambda p: p[1] >= y1, lambda a, b: intersect_y(a, b, y1))
    output = clip_edge(output, lambda p: p[1] <= y2, lambda a, b: intersect_y(a, b, y2))
    return output


def _polygon_area(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def point_in_polygon(pt: tuple[float, float], poly_px: np.ndarray | list[tuple[float, float]]) -> bool:
    if len(poly_px) < 3:
        return False
    arr = np.asarray(poly_px, dtype=np.float32)
    return cv2.pointPolygonTest(arr, (float(pt[0]), float(pt[1])), False) >= 0.0


def signed_distance_to_polygon(pt: tuple[float, float], poly_px: np.ndarray | list[tuple[float, float]]) -> float:
    """Negative inside, 0 on boundary, positive outside (pixels)."""
    if len(poly_px) < 3:
        return float("inf")
    arr = np.asarray(poly_px, dtype=np.float32)
    return float(-cv2.pointPolygonTest(arr, (float(pt[0]), float(pt[1])), True))


def bbox_polygon_overlap_ratio(
    bbox: tuple[float, float, float, float],
    poly_pts: list[tuple[float, float]],
) -> float:
    """Compute fraction of bounding box area that lies inside the polygon [0.0, 1.0]."""
    x1, y1, x2, y2 = bbox
    bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if bbox_area <= 1e-6 or len(poly_pts) < 3:
        return 0.0
    clipped = _sutherland_hodgman_clip_rect(poly_pts, bbox)
    inter_area = _polygon_area(clipped)
    return min(1.0, max(0.0, inter_area / bbox_area))


def normalize_direction(dx: float, dy: float) -> tuple[float, float]:
    mag = math.hypot(dx, dy)
    if mag < 1e-6:
        return (0.0, 1.0)
    return (dx / mag, dy / mag)


class PolygonROIManager:
    """Manages normalized per-camera polygons, locking, persistence, and frame-coordinate mapping."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._lock = threading.RLock()
        self._cache: dict[int, PolygonROISchema] = {
            1: self.db.get_polygon(1),
            2: self.db.get_polygon(2),
        }
        self._lines_cache: dict[int, Camera2LinesSchema] = {
            1: self.db.get_camera_lines(1),
            2: self.db.get_camera_lines(2),
        }

    def get_roi_config(self, camera_id: int) -> ROIConfigSchema:
        with self._lock:
            return self.db.get_roi_config(camera_id)

    def save_full_roi_config(self, cfg: ROIConfigSchema, force_unlock: bool = False) -> ROIConfigSchema:
        with self._lock:
            existing = self.db.get_roi_config(cfg.camera_id)
            if existing.locked and not force_unlock:
                raise PermissionError(
                    f"ROI configuration for Camera {cfg.camera_id} is locked. Unlock before editing."
                )

            def _clean_pts(pts: list[PolygonPoint]) -> list[PolygonPoint]:
                if len(pts) > 0 and len(pts) < 3:
                    raise ValueError("A closed polygon requires at least 3 vertices.")
                return [PolygonPoint(x=min(1.0, max(0.0, p.x)), y=min(1.0, max(0.0, p.y))) for p in pts]

            def _clean_ln(ln: VirtualLineSchema | None, default_name: str) -> VirtualLineSchema | None:
                if ln is None:
                    return None
                dx, dy = normalize_direction(ln.direction_dx, ln.direction_dy)
                return VirtualLineSchema(
                    name=ln.name or default_name,
                    x1=min(1.0, max(0.0, ln.x1)),
                    y1=min(1.0, max(0.0, ln.y1)),
                    x2=min(1.0, max(0.0, ln.x2)),
                    y2=min(1.0, max(0.0, ln.y2)),
                    direction_dx=dx,
                    direction_dy=dy,
                    enabled=ln.enabled,
                )

            pts = _clean_pts(cfg.polygon_points)
            in_pts = _clean_pts(cfg.inside_region)
            out_pts = _clean_pts(cfg.outside_region)
            clean_zones: list[ROIZoneItem] = []
            for z in getattr(cfg, "zones", []):
                zpts = _clean_pts(z.points)
                zdx, zdy = normalize_direction(z.direction_dx, z.direction_dy)
                clean_zones.append(
                    ROIZoneItem(
                        id=z.id,
                        name=z.name.strip() or z.id,
                        category=z.category,
                        shape=z.shape if z.shape in ("POLYGON", "RECTANGLE") else "POLYGON",
                        points=zpts,
                        enabled=bool(z.enabled),
                        direction_dx=zdx,
                        direction_dy=zdy,
                        full_body_required=bool(z.full_body_required),
                    )
                )
            en = _clean_ln(cfg.entry_line, "ENTRY_LINE")
            ex = _clean_ln(cfg.exit_line, "EXIT_LINE")
            ou = _clean_ln(cfg.outer_line, "OUTER_LINE")
            inn = _clean_ln(cfg.inner_line, "INNER_LINE")
            has_lines = bool(ou or inn or en or ex)
            rtype = "COMBINED" if ((len(pts) >= 3 or len(clean_zones) > 0) and has_lines) else ("DUAL_LINES" if has_lines else "POLYGON")
            dx, dy = normalize_direction(cfg.entry_direction_dx, cfg.entry_direction_dy)
            clean = ROIConfigSchema(
                camera_id=cfg.camera_id,
                roi_type=rtype,
                polygon_points=pts,
                inside_region=in_pts,
                outside_region=out_pts,
                zones=clean_zones,
                entry_line=en,
                exit_line=ex,
                outer_line=ou,
                inner_line=inn,
                entry_direction_dx=dx,
                entry_direction_dy=dy,
                locked=cfg.locked,
                reference_width=cfg.reference_width,
                reference_height=cfg.reference_height,
            )
            saved = self.db.save_roi_config(clean)
            self._cache[cfg.camera_id] = PolygonROISchema(
                camera_id=saved.camera_id,
                points=saved.polygon_points,
                entry_direction_dx=saved.entry_direction_dx,
                entry_direction_dy=saved.entry_direction_dy,
                locked=saved.locked,
                reference_width=saved.reference_width,
                reference_height=saved.reference_height,
                updated_at=saved.updated_at,
            )
            self._lines_cache[cfg.camera_id] = Camera2LinesSchema(
                camera_id=saved.camera_id,
                entry_line=saved.entry_line,
                exit_line=saved.exit_line,
                outer_line=saved.outer_line,
                inner_line=saved.inner_line,
                locked=saved.locked,
                reference_width=saved.reference_width,
                reference_height=saved.reference_height,
                updated_at=saved.updated_at,
            )
            return saved

    def get_camera_lines(self, camera_id: int = 2) -> Camera2LinesSchema:
        with self._lock:
            if camera_id not in self._lines_cache:
                self._lines_cache[camera_id] = self.db.get_camera_lines(camera_id)
            return self._lines_cache[camera_id].model_copy(deep=True)

    def save_camera_lines(self, lines: Camera2LinesSchema, force_unlock: bool = False) -> Camera2LinesSchema:
        with self._lock:
            existing = self.get_camera_lines(lines.camera_id)
            if existing.locked and not force_unlock:
                raise PermissionError(
                    f"Virtual lines for Camera {lines.camera_id} are locked. Unlock before editing."
                )

            def _clean_line(ln: VirtualLineSchema | None, default_name: str) -> VirtualLineSchema | None:
                if ln is None:
                    return None
                dx, dy = normalize_direction(ln.direction_dx, ln.direction_dy)
                return VirtualLineSchema(
                    name=ln.name or default_name,
                    x1=min(1.0, max(0.0, ln.x1)),
                    y1=min(1.0, max(0.0, ln.y1)),
                    x2=min(1.0, max(0.0, ln.x2)),
                    y2=min(1.0, max(0.0, ln.y2)),
                    direction_dx=dx,
                    direction_dy=dy,
                    enabled=ln.enabled,
                )

            clean = Camera2LinesSchema(
                camera_id=lines.camera_id,
                entry_line=_clean_line(lines.entry_line, "ENTRY_LINE"),
                exit_line=_clean_line(lines.exit_line, "EXIT_LINE"),
                outer_line=_clean_line(lines.outer_line, "OUTER_LINE"),
                inner_line=_clean_line(lines.inner_line, "INNER_LINE"),
                locked=lines.locked,
                reference_width=lines.reference_width,
                reference_height=lines.reference_height,
            )
            saved = self.db.save_camera_lines(clean)
            self._lines_cache[lines.camera_id] = saved
            if lines.camera_id in self._cache:
                self._cache[lines.camera_id].locked = saved.locked
            return saved.model_copy(deep=True)

    def reset_camera_lines(self, camera_id: int = 2) -> Camera2LinesSchema:
        with self._lock:
            existing = self.get_camera_lines(camera_id)
            if existing.locked:
                raise PermissionError(f"Virtual lines for Camera {camera_id} are locked. Unlock before resetting.")
            clean = Camera2LinesSchema(camera_id=camera_id, entry_line=None, exit_line=None, locked=False)
            saved = self.db.save_camera_lines(clean)
            self._lines_cache[camera_id] = saved
            return saved.model_copy(deep=True)

    def lock_camera_lines(self, camera_id: int = 2) -> Camera2LinesSchema:
        with self._lock:
            lines = self.get_camera_lines(camera_id)
            lines.locked = True
            saved = self.db.save_camera_lines(lines)
            self._lines_cache[camera_id] = saved
            return saved.model_copy(deep=True)

    def unlock_camera_lines(self, camera_id: int = 2) -> Camera2LinesSchema:
        with self._lock:
            lines = self.get_camera_lines(camera_id)
            lines.locked = False
            saved = self.db.save_camera_lines(lines)
            self._lines_cache[camera_id] = saved
            return saved.model_copy(deep=True)

    def get_polygon(self, camera_id: int) -> PolygonROISchema:
        with self._lock:
            if camera_id not in self._cache:
                self._cache[camera_id] = self.db.get_polygon(camera_id)
            return self._cache[camera_id].model_copy(deep=True)

    def save_polygon(self, roi: PolygonROISchema, force_unlock: bool = False) -> PolygonROISchema:
        with self._lock:
            existing = self.get_polygon(roi.camera_id)
            if existing.locked and not force_unlock:
                raise PermissionError(
                    f"Polygon ROI for Camera {roi.camera_id} is locked. Unlock it before editing."
                )
            if len(roi.points) > 0 and len(roi.points) < 3:
                raise ValueError("A closed polygon requires at least 3 vertices.")
            dx, dy = normalize_direction(roi.entry_direction_dx, roi.entry_direction_dy)
            clean_roi = PolygonROISchema(
                camera_id=roi.camera_id,
                points=[PolygonPoint(x=min(1.0, max(0.0, p.x)), y=min(1.0, max(0.0, p.y))) for p in roi.points],
                entry_direction_dx=dx,
                entry_direction_dy=dy,
                locked=roi.locked,
                reference_width=roi.reference_width,
                reference_height=roi.reference_height,
            )
            saved = self.db.save_polygon(clean_roi)
            self._cache[roi.camera_id] = saved
            if roi.camera_id in self._lines_cache:
                self._lines_cache[roi.camera_id].locked = saved.locked
            return saved.model_copy(deep=True)

    def lock_polygon(self, camera_id: int) -> PolygonROISchema:
        with self._lock:
            roi = self.get_polygon(camera_id)
            if len(roi.points) < 3:
                raise ValueError("Cannot lock polygon before drawing at least 3 vertices.")
            roi.locked = True
            saved = self.db.save_polygon(roi)
            self._cache[camera_id] = saved
            return saved.model_copy(deep=True)

    def unlock_polygon(self, camera_id: int) -> PolygonROISchema:
        with self._lock:
            roi = self.get_polygon(camera_id)
            roi.locked = False
            saved = self.db.save_polygon(roi)
            self._cache[camera_id] = saved
            return saved.model_copy(deep=True)

    def reset_polygon(self, camera_id: int) -> PolygonROISchema:
        with self._lock:
            roi = self.get_polygon(camera_id)
            if roi.locked:
                raise PermissionError(f"Polygon ROI for Camera {camera_id} is locked. Unlock before resetting.")
            roi.points = []
            saved = self.db.save_polygon(roi)
            self._cache[camera_id] = saved
            return saved.model_copy(deep=True)

    def flip_entry_direction(self, camera_id: int) -> PolygonROISchema:
        with self._lock:
            roi = self.get_polygon(camera_id)
            if roi.locked:
                raise PermissionError(f"Polygon ROI for Camera {camera_id} is locked. Unlock before editing direction.")
            roi.entry_direction_dx = -roi.entry_direction_dx
            roi.entry_direction_dy = -roi.entry_direction_dy
            saved = self.db.save_polygon(roi)
            self._cache[camera_id] = saved
            return saved.model_copy(deep=True)

    def to_pixel_points(self, camera_id: int, frame_width: int, frame_height: int) -> list[tuple[float, float]]:
        roi = self.get_polygon(camera_id)
        if len(roi.points) < 3:
            return []
        return [(p.x * frame_width, p.y * frame_height) for p in roi.points]

    def to_pixel_contour(self, camera_id: int, frame_width: int, frame_height: int) -> np.ndarray:
        pts = self.to_pixel_points(camera_id, frame_width, frame_height)
        if len(pts) < 3:
            return np.zeros((0, 1, 2), dtype=np.int32)
        return np.array([[[int(round(x)), int(round(y))]] for x, y in pts], dtype=np.int32)
