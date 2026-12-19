"""Event, session, snapshot, alert, and optional RFID management modules."""

from .alert_manager import AlertManager
from .event_manager import EntryExitEventManager
from .occupancy_engine import OccupancyMonitoringEngine
from .rfid_manager import FileDropRFIDAdapter, RFIDIntegrationManager, RFIDReaderAdapter
from .session_manager import SessionManager
from .snapshot_manager import SnapshotCaptureManager

__all__ = [
    "AlertManager",
    "EntryExitEventManager",
    "FileDropRFIDAdapter",
    "OccupancyMonitoringEngine",
    "RFIDIntegrationManager",
    "RFIDReaderAdapter",
    "SessionManager",
    "SnapshotCaptureManager",
]
