"""Session Manager module alias matching Section 5 architecture."""

from .occupancy_engine import OccupancyMonitoringEngine

SessionManager = OccupancyMonitoringEngine

__all__ = ["OccupancyMonitoringEngine", "SessionManager"]
