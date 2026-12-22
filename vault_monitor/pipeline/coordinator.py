"""Top-level system coordinator wiring camera streams, AI detection/tracking, ROI/lines, sessions, snapshots, and alerts."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Literal

from vault_monitor.ai.detector import DetectorProtocol, HumanDetectionEngine
from vault_monitor.ai.tracker import PersonTrackingEngine
from vault_monitor.camera.manager import CameraManager
from vault_monitor.config import RuntimeConfig
from vault_monitor.database.manager import DatabaseManager
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.events.event_manager import EntryExitEventManager
from vault_monitor.events.occupancy_engine import OccupancyMonitoringEngine
from vault_monitor.events.rfid_manager import FileDropRFIDAdapter, RFIDIntegrationManager
from vault_monitor.events.snapshot_manager import SnapshotCaptureManager
from vault_monitor.models.schemas import (
    AlertCategory,
    AlertSeverity,
    CameraRole,
    ConnectionStatus,
    EventType,
    MonitoringRunOut,
    SettingsUpdate,
)
from vault_monitor.roi.line_crossing import InsideLineCrossingEngine, OutsidePolygonArrivalValidator
from vault_monitor.roi.polygon_manager import PolygonROIManager
from vault_monitor.security import CredentialCipher
from .worker import CameraProcessingWorker
from vault_monitor.events.rule_engine import RuleEngine

logger = logging.getLogger(__name__)


class VaultSystemCoordinator:
    """Owns lifecycle of database, dual camera streams, AI workers, sessions, snapshots, and alerts."""

    def __init__(
        self,
        config: RuntimeConfig | None = None,
        detector_override: DetectorProtocol | None = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        self.cipher = CredentialCipher(key_path=self.config.paths.key_path)
        self.db = DatabaseManager(db_path=self.config.paths.db_path, cipher=self.cipher)
        self._load_persisted_settings()

        self.alert_manager = AlertManager(db=self.db, thresholds=self.config.alerts)
        self.rule_engine = RuleEngine(self.db, self.alert_manager)
        self.snapshot_manager = SnapshotCaptureManager(
            snapshots_root=self.config.paths.snapshots_dir,
            config=self.config.snapshots,
        )
        self.polygon_manager = PolygonROIManager(db=self.db)
        self.rfid_manager = RFIDIntegrationManager(
            db=self.db,
            alert_manager=self.alert_manager,
            mode=self.config.rfid_mode,
            match_window_seconds=self.config.alerts.rfid_match_window_seconds,
        )
        self.occupancy_engine = OccupancyMonitoringEngine(
            db=self.db,
            alert_manager=self.alert_manager,
            thresholds=self.config.alerts,
            require_manual_session=self.config.require_manual_session,
        )
        from vault_monitor.ai.segmentation import PersonSegmentationEngine
        from vault_monitor.database.person_db import PersonIdentityDB
        from vault_monitor.events.person_reid import PermanentPersonReIDService

        self.segmentation_engine = PersonSegmentationEngine(
            seg_model=self.config.ai.seg_model,
            models_dir=self.config.paths.models_dir,
            device=self.config.ai.device,
        )
        self.person_db = PersonIdentityDB(db_path=self.config.paths.resolve_person_db_path())
        self.person_reid = PermanentPersonReIDService(
            person_db=self.person_db,
            segmentation_engine=self.segmentation_engine,
            snapshot_manager=self.snapshot_manager,
            ai_config=self.config.ai,
            snapshot_config=self.config.snapshots,
            alert_manager=self.alert_manager,
        )
        self.event_manager = EntryExitEventManager(
            db=self.db,
            snapshot_manager=self.snapshot_manager,
            occupancy_engine=self.occupancy_engine,
            rfid_manager=self.rfid_manager,
            alert_manager=self.alert_manager,
            person_reid=self.person_reid,
            multi_person_window_seconds=self.config.alerts.multi_person_window_seconds,
            rfid_enabled=(self.config.rfid_mode != "disabled"),
        )

        self.camera_manager = CameraManager(
            db=self.db,
            on_status_change=self._on_camera_status_change,
        )

        self.detector: DetectorProtocol = detector_override or HumanDetectionEngine(
            ai_config=self.config.ai,
            models_dir=self.config.paths.models_dir,
        )
        self.tracker_engine = PersonTrackingEngine(
            tracker_type=self.config.ai.tracker_type,
            frame_rate=int(self.config.ai.inference_fps),
            track_buffer=self.config.ai.track_buffer,
        )

        self.outside_validator = OutsidePolygonArrivalValidator(
            camera_id=1,
            thresholds=self.config.crossing,
            keypoint_confidence=self.config.ai.keypoint_confidence,
            require_pose=self.config.ai.use_pose_for_full_body,
        )
        self.outside_line_engine = InsideLineCrossingEngine(
            camera_id=1,
            thresholds=self.config.crossing,
            entry_event_type=EventType.OUTSIDE_ENTRY,
            exit_event_type=EventType.OUTSIDE_EXIT,
            segmentation_engine=self.segmentation_engine,
        )
        self.inside_line_engine = InsideLineCrossingEngine(
            camera_id=2,
            thresholds=self.config.crossing,
            entry_event_type=EventType.VAULT_ENTRY,
            exit_event_type=EventType.VAULT_EXIT,
            segmentation_engine=self.segmentation_engine,
        )

        init_recording = not self.config.require_manual_session
        self.workers: dict[int, CameraProcessingWorker] = {
            1: CameraProcessingWorker(
                camera_id=1,
                camera_role=CameraRole.OUTSIDE_ROOM,
                camera_manager=self.camera_manager,
                detector=self.detector,
                tracker_engine=self.tracker_engine,
                polygon_manager=self.polygon_manager,
                outside_validator=self.outside_validator,
                outside_line_engine=self.outside_line_engine,
                event_manager=self.event_manager,
                occupancy_engine=self.occupancy_engine,
                alert_manager=self.alert_manager,
                person_reid=self.person_reid,
                inference_fps=self.config.ai.inference_fps,
                recording_enabled=init_recording,
            ),
            2: CameraProcessingWorker(
                camera_id=2,
                camera_role=CameraRole.VAULT_ROOM,
                camera_manager=self.camera_manager,
                detector=self.detector,
                tracker_engine=self.tracker_engine,
                polygon_manager=self.polygon_manager,
                inside_line_engine=self.inside_line_engine,
                event_manager=self.event_manager,
                occupancy_engine=self.occupancy_engine,
                alert_manager=self.alert_manager,
                person_reid=self.person_reid,
                inference_fps=self.config.ai.inference_fps,
                recording_enabled=init_recording,
            ),
        }

        self._session_lock = threading.Lock()
        self._active_run: MonitoringRunOut | None = None
        if self.config.require_manual_session:
            # Close any interrupted previous run so every manual Start creates a clean separate run
            self.db.close_stale_running_runs("Closed interrupted session on startup")

        self._disconnect_since: dict[int, float] = {}
        self._was_disconnected_alerted: set[int] = set()
        self._housekeeping_stop = threading.Event()
        self._housekeeping_thread: threading.Thread | None = None
        self._started = False

    def _load_persisted_settings(self) -> None:
        for key, target in (
            ("ai_config", self.config.ai),
            ("crossing_thresholds", self.config.crossing),
            ("snapshot_config", self.config.snapshots),
            ("alert_thresholds", self.config.alerts),
            ("app_preferences", self.config.preferences),
        ):
            saved = self.db.get_setting(key)
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if hasattr(target, k):
                        setattr(target, k, v)
        snap_dir = self.db.get_setting("snapshot_storage_dir")
        if isinstance(snap_dir, str) and snap_dir.strip():
            self.config.paths.snapshots_dir = Path(snap_dir.strip())
            self.config.paths.snapshots_dir.mkdir(parents=True, exist_ok=True)
        rfid_mode = self.db.get_setting("rfid_mode")
        if isinstance(rfid_mode, str) and rfid_mode:
            self.config.rfid_mode = rfid_mode

    def enable_cross_camera_identity(self) -> None:
        """Use Camera 1 enrollment for both monitoring workers and event reports."""
        from vault_monitor.ai.live_gallery import Gallery
        path = self.config.paths.resolve_person_db_path()
        self.person_reid.cross_camera = Gallery(path.with_suffix(".gallery.sqlite3"))

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self.camera_manager.start_all()
        for worker in self.workers.values():
            worker.start()
        self._housekeeping_stop.clear()
        self._housekeeping_thread = threading.Thread(
            target=self._housekeeping_loop,
            name="VaultHousekeeping",
            daemon=True,
        )
        self._housekeeping_thread.start()
        logger.info("VaultSystemCoordinator started")

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        if self._active_run is not None:
            self.stop_monitoring_session(note="Closed on application exit")
        self._housekeeping_stop.set()
        if self._housekeeping_thread and self._housekeeping_thread.is_alive():
            self._housekeeping_thread.join(timeout=2.0)
        for worker in self.workers.values():
            worker.stop()
        self.camera_manager.stop_all()
        logger.info("VaultSystemCoordinator stopped")

    def start_monitoring_session(self, name: str | None = None) -> MonitoringRunOut:
        """Start a brand-new separate monitoring session (counters start at 0, never merged)."""
        with self._session_lock:
            if self._active_run is not None:
                self._stop_run_locked(note="Replaced by new session")

            self.outside_validator.reset()
            self.outside_line_engine.reset()
            self.inside_line_engine.reset()
            self.person_reid.reset_runtime_caches()
            bundle = getattr(getattr(self, "model_manager", None), "active", None)
            if bundle:
                for camera in (1,2):
                    bundle.tracker.reset_camera(camera)
                    bundle.counts[camera] = 0
            for cam_id in (1, 2):
                self.tracker_engine.reset_camera(cam_id)

            run = self.db.start_monitoring_run(name=name)
            self._active_run = run
            self.alert_manager.set_active_run(run.id)
            self.event_manager.set_active_run(run.id)
            self.occupancy_engine.set_active_run(run.id)
            for worker in self.workers.values():
                worker.set_recording_enabled(True, run_id=run.id)
            logger.info("Started new isolated monitoring session #%s (%s)", run.id, run.name)
            return run

    def _stop_run_locked(self, note: str = "") -> MonitoringRunOut | None:
        if self._active_run is None:
            return None
        run_id = self._active_run.id
        for worker in self.workers.values():
            worker.set_recording_enabled(False, run_id=None)
        stopped = self.db.stop_monitoring_run(run_id, note=note)
        self._active_run = None
        self.alert_manager.set_active_run(None)
        self.event_manager.set_active_run(None)
        self.occupancy_engine.stop_active_run()
        logger.info("Stopped monitoring session #%s cleanly", run_id)
        return stopped

    def stop_monitoring_session(self, note: str = "") -> MonitoringRunOut | None:
        """Stop the active monitoring session cleanly without merging into future sessions."""
        with self._session_lock:
            return self._stop_run_locked(note=note)

    def get_session_run_status(self) -> dict[str, Any]:
        active_id, display_id = self.occupancy_engine.get_run_state()
        active = self.db.get_monitoring_run(active_id) if active_id is not None else None
        display = self.db.get_monitoring_run(display_id) if display_id is not None else None
        return {
            "running": active is not None,
            "active_run": active,
            "display_run": display,
            "require_manual_session": self.config.require_manual_session,
        }

    def _on_camera_status_change(self, camera_id: int, status: ConnectionStatus, error: str) -> None:
        if status in (ConnectionStatus.RECONNECTING, ConnectionStatus.ERROR):
            if camera_id not in self._disconnect_since:
                self._disconnect_since[camera_id] = time.monotonic()
        elif status == ConnectionStatus.DISCONNECTED:
            self._disconnect_since.pop(camera_id, None)
            self._was_disconnected_alerted.discard(camera_id)
        elif status == ConnectionStatus.CONNECTED:
            self._disconnect_since.pop(camera_id, None)
            if camera_id in self._was_disconnected_alerted:
                self._was_disconnected_alerted.discard(camera_id)
                cam = self.camera_manager.get_camera_status(camera_id)
                cam_name = cam.name if cam else f"Camera {camera_id}"
                self.alert_manager.emit_alert(
                    category=AlertCategory.CAMERA_RECONNECTED,
                    severity=AlertSeverity.INFO,
                    title=f"Camera {camera_id} Reconnected",
                    message=f"{cam_name} RTSP stream restored.",
                    camera_id=camera_id,
                    dedup_key=f"cam_reconn_{camera_id}",
                    dedup_window_sec=5.0,
                )

    def _housekeeping_loop(self) -> None:
        while not self._housekeeping_stop.is_set():
            try:
                self.occupancy_engine.check_periodic_rules()
                self.rule_engine.evaluate(self.occupancy_engine.get_summary(),
                                          run_id=self._active_run.id if self._active_run else None)
                if self.config.rfid_mode != "disabled":
                    self.rfid_manager.check_pending_timeouts()
                    self.rfid_manager.poll_adapter()

                now_m = time.monotonic()
                grace = self.config.alerts.camera_disconnect_grace_seconds
                for cam_id, since in list(self._disconnect_since.items()):
                    if (now_m - since) >= grace:
                        cam = self.camera_manager.get_camera_status(cam_id)
                        if cam and cam.connection_status in (ConnectionStatus.RECONNECTING, ConnectionStatus.ERROR):
                            self._was_disconnected_alerted.add(cam_id)
                            self.alert_manager.emit_alert(
                                category=AlertCategory.CAMERA_DISCONNECTED,
                                severity=AlertSeverity.CRITICAL,
                                title=f"Camera {cam_id} Disconnected",
                                message=f"{cam.name} lost RTSP stream ({cam.last_error or 'reconnecting'}).",
                                camera_id=cam_id,
                                dedup_key=f"cam_disc_{cam_id}",
                                dedup_window_sec=30.0,
                            )
            except Exception:
                logger.exception("Housekeeping tick failed")
            self._housekeeping_stop.wait(1.0)

    def update_settings(self, patch: SettingsUpdate) -> dict[str, Any]:
        data = patch.model_dump(exclude_none=True)
        for k, v in data.items():
            if hasattr(self.config.ai, k):
                setattr(self.config.ai, k, v)
            elif hasattr(self.config.crossing, k):
                setattr(self.config.crossing, k, v)
            elif hasattr(self.config.snapshots, k):
                setattr(self.config.snapshots, k, v)
            elif hasattr(self.config.alerts, k):
                setattr(self.config.alerts, k, v)
            elif hasattr(self.config.preferences, k):
                setattr(self.config.preferences, k, v)
            elif k == "snapshot_storage_dir":
                new_dir = Path(str(v).strip())
                self.config.paths.snapshots_dir = new_dir
                self.snapshot_manager.set_snapshots_root(new_dir)
                self.db.set_setting("snapshot_storage_dir", str(new_dir))
            elif k == "rfid_mode":
                self.config.rfid_mode = str(v)

        self.db.set_setting("ai_config", vars(self.config.ai))
        self.db.set_setting("crossing_thresholds", vars(self.config.crossing))
        self.db.set_setting("snapshot_config", vars(self.config.snapshots))
        self.db.set_setting("alert_thresholds", vars(self.config.alerts))
        self.db.set_setting("app_preferences", vars(self.config.preferences))
        self.db.set_setting("rfid_mode", self.config.rfid_mode)

        if isinstance(self.detector, HumanDetectionEngine):
            self.detector.reload_config(self.config.ai)

        tracker_type: Literal["bytetrack", "botsort"] = (
            "botsort" if self.config.ai.tracker_type == "botsort" else "bytetrack"
        )
        self.tracker_engine.reconfigure(
            tracker_type,
            int(self.config.ai.inference_fps),
            track_buffer=int(self.config.ai.track_buffer),
        )
        self.outside_validator.update_settings(
            thresholds=self.config.crossing,
            keypoint_confidence=self.config.ai.keypoint_confidence,
            require_pose=self.config.ai.use_pose_for_full_body,
        )
        self.outside_line_engine.update_settings(self.config.crossing)
        self.inside_line_engine.update_settings(self.config.crossing)
        for worker in self.workers.values():
            bundle = getattr(worker, "bundle", None)
            worker.set_inference_fps(bundle.cfg.fps if bundle else self.config.ai.inference_fps)

        self.snapshot_manager.update_config(self.config.snapshots)
        self.occupancy_engine.update_thresholds(self.config.alerts)
        self.alert_manager.update_thresholds(self.config.alerts)
        self.rfid_manager.set_match_window(self.config.alerts.rfid_match_window_seconds)
        self.event_manager.multi_person_window_seconds = self.config.alerts.multi_person_window_seconds
        self.event_manager.rfid_enabled = self.config.rfid_mode != "disabled"

        if "rfid_mode" in data:
            adapter = None
            if self.config.rfid_mode == "file":
                adapter = FileDropRFIDAdapter(self.config.paths.data_dir / "rfid_scans.jsonl")
            self.rfid_manager.set_mode(self.config.rfid_mode, adapter=adapter)

        return self.get_settings_dict()

    def get_settings_dict(self, include_db_stats: bool = True) -> dict[str, Any]:
        bundle = getattr(getattr(self, "model_manager", None), "active", None)
        det_loaded = getattr(self.detector, "is_loaded", True)
        det_err = getattr(self.detector, "load_error", "")
        active_dev = getattr(self.detector, "active_device", "cpu")
        return {
            "ai": vars(self.config.ai),
            "crossing": vars(self.config.crossing),
            "snapshots": vars(self.config.snapshots),
            "alerts": vars(self.config.alerts),
            "preferences": vars(self.config.preferences),
            "snapshot_storage_dir": str(self.config.paths.snapshots_dir),
            "db_stats": self.db.get_db_stats() if include_db_stats else {},
            "rfid_mode": self.config.rfid_mode,
            "model_loaded": bool(bundle) or det_loaded,
            "active_model": "YOLO11n-Seg ONNX" if bundle else getattr(self.detector, "active_model", self.config.ai.detection_model),
            "model_error": det_err,
            "active_device": bundle.cfg.provider if bundle else active_dev,
        }
