"""ROI Manager — unified access to Camera 1 Polygon ROI and Camera 2 Virtual Lines."""

from .polygon_manager import (
    PolygonROIManager,
    bbox_polygon_overlap_ratio,
    normalize_direction,
    point_in_polygon,
    signed_distance_to_polygon,
)

ROIManager = PolygonROIManager

__all__ = [
    "PolygonROIManager",
    "ROIManager",
    "bbox_polygon_overlap_ratio",
    "normalize_direction",
    "point_in_polygon",
    "signed_distance_to_polygon",
]
