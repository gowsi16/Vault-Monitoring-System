"""ROI management, outside polygon arrival detection, and inside directional line crossing."""

from .crossing_validator import FullBodyCrossingValidator, validate_body_visibility
from .line_crossing import InsideLineCrossingEngine, OutsidePolygonArrivalValidator
from .polygon_manager import (
    PolygonROIManager,
    bbox_polygon_overlap_ratio,
    normalize_direction,
    point_in_polygon,
)
from .roi_manager import ROIManager

__all__ = [
    "FullBodyCrossingValidator",
    "InsideLineCrossingEngine",
    "OutsidePolygonArrivalValidator",
    "PolygonROIManager",
    "ROIManager",
    "bbox_polygon_overlap_ratio",
    "normalize_direction",
    "point_in_polygon",
    "validate_body_visibility",
]
