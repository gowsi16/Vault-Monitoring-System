"""UI screen views for all 7 pages."""

from .camera_config_view import CameraConfigView
from .dashboard_view import DashboardView
from .polygon_roi_view import PolygonROIView
from .reports_view import ReportsView
from .rfid_view import RFIDView
from .settings_view import SettingsView
from .snapshots_view import SnapshotsView

__all__ = [
    "CameraConfigView",
    "DashboardView",
    "PolygonROIView",
    "RFIDView",
    "ReportsView",
    "SettingsView",
    "SnapshotsView",
]
