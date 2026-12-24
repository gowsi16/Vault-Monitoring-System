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
from vault_monitor.events.camera_rules import CameraPolicies
from vault_monitor.events.session_labels import SessionLabels
from vault_monitor.events.tamper_detector import CameraTamperDetector
from vault_monitor.model_manager.pipeline_controller import PipelineStageController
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
        self.occupancy_engine.rule_engine = self.rule_engine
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
        # Cross-camera matching is a core identity invariant, not an optional
        # display feature.  Both doorway workers therefore share one gallery.
        self.enable_cross_camera_identity()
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
        from vault_monitor.events.process_verification import ProcessVerificationService
        self.process_verification = ProcessVerificationService(self.db)
        self.event_manager.rule_engine = self.rule_engine

        self._last_cam_statuses: dict[int, ConnectionStatus] = {}
        self.camera_manager = CameraManager(
            db=self.db,
            on_status_change=self._on_camera_status_change,
        )
        self.tamper_detector = CameraTamperDetector()
        self.policies = CameraPolicies(self.db)
        self.assignments = self.db.get_setting("camera_models", {})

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
            camera_id=2,
            thresholds=self.config.crossing,
            keypoint_confidence=self.config.ai.keypoint_confidence,
            require_pose=self.config.ai.use_pose_for_full_body,
        )
        self.outside_line_engine = InsideLineCrossingEngine(
            camera_id=2,
            thresholds=self.config.crossing,
            entry_event_type=EventType.OUTSIDE_ENTRY,
            exit_event_type=EventType.OUTSIDE_EXIT,
            segmentation_engine=self.segmentation_engine,
        )
        self.inside_line_engine = InsideLineCrossingEngine(
            camera_id=1,
            thresholds=self.config.crossing,
            entry_event_type=EventType.VAULT_ENTRY,
            exit_event_type=EventType.VAULT_EXIT,
            segmentation_engine=self.segmentation_engine,
        )

        self._session_lock = threading.RLock()
        # All cameras share one detector/model. A non-blocking gate prevents
        # workers from piling up behind inference and keeps frame age bounded.
        self.inference_gate = threading.Semaphore(1)
        self.outside_ids = set()
        self.vault_ids = set()
        self.person_reid.outside_ids = self.outside_ids
        self.rule_engine.outside_ids = self.outside_ids
        self.event_manager.vault_ids = self.vault_ids
        self.occupancy_engine.outside_ids = self.outside_ids
        self.occupancy_engine.vault_ids = self.vault_ids
        self.session_labels = SessionLabels(self.db)
        self.person_reid.session_labels = self.session_labels
        self._active_run: MonitoringRunOut | None = None
        self._disconnect_since: dict[int, float] = {}
        self._was_disconnected_alerted: set[int] = set()
        self._housekeeping_stop = threading.Event()
        self._housekeeping_thread: threading.Thread | None = None
        self._started = False
        self.workers: dict[int, CameraProcessingWorker] = {}
        self.pipeline_controller = PipelineStageController(self)
        self.snapshot_manager.is_capture_enabled = lambda: self.pipeline_controller.is_enabled("snapshot_capture")
        self.occupancy_engine.is_enabled_fn = lambda: self.pipeline_controller.is_enabled("occupancy_management")
        self.sync_camera_workers(self.camera_manager.configured_camera_count)

        self.interrupted_sessions_on_startup: list[MonitoringRunOut] = []
        if self.config.require_manual_session:
            # Recover interrupted sessions cleanly without fabricating exits or duplicating runs
            self.interrupted_sessions_on_startup = self.db.recover_interrupted_runs(
                "Interrupted session recovered safely on startup"
            )
            if self.interrupted_sessions_on_startup:
                self.alert_manager.emit_alert(
                    category=AlertCategory.INCOMPLETE_SESSION,
                    severity=AlertSeverity.WARNING,
                    title="Interrupted Monitoring Session Recovered",
                    message=(
                        f"Recovered {len(self.interrupted_sessions_on_startup)} interrupted monitoring "
                        "session(s) on startup. Review in Session History or verify initial occupancy."
                    ),
                )

    def _make_worker(self, cam_id: int, role: CameraRole, recording_enabled: bool, run_id: int | None) -> CameraProcessingWorker:
        bundle = getattr(getattr(self, "model_manager", None), "active", None)
        configured_fps = bundle.cfg.fps if bundle else self.config.ai.inference_fps
        active_count = max(1, self.camera_manager.configured_camera_count)
        # Keep the aggregate inference demand bounded as cameras are added.
        eff_fps = min(float(configured_fps), max(2.0, 30.0 / active_count))
        outside = role == CameraRole.OUTSIDE_ROOM
        inside = role == CameraRole.VAULT_ROOM
        validator = line = None
        if outside or inside:
            line = InsideLineCrossingEngine(
                camera_id=cam_id, thresholds=self.config.crossing,
                entry_event_type=EventType.OUTSIDE_ENTRY if outside else EventType.VAULT_ENTRY,
                exit_event_type=EventType.OUTSIDE_EXIT if outside else EventType.VAULT_EXIT,
                segmentation_engine=self.segmentation_engine)
        if outside:
            validator = OutsidePolygonArrivalValidator(
                camera_id=cam_id, thresholds=self.config.crossing,
                keypoint_confidence=self.config.ai.keypoint_confidence,
                require_pose=self.config.ai.use_pose_for_full_body)
            if cam_id == 2:
                self.outside_validator, self.outside_line_engine = validator, line
        if inside and cam_id == 1:
            self.inside_line_engine = line
        w = CameraProcessingWorker(
            camera_id=cam_id,
            camera_role=role,
            camera_manager=self.camera_manager,
            detector=self.detector,
            tracker_engine=self.tracker_engine,
            polygon_manager=self.polygon_manager,
            outside_validator=validator,
            outside_line_engine=line if outside else None,
            inside_line_engine=line if inside else None,
            event_manager=self.event_manager,
            occupancy_engine=self.occupancy_engine,
            alert_manager=self.alert_manager,
            person_reid=self.person_reid,
            inference_fps=eff_fps,
            recording_enabled=recording_enabled,
            stage_checker=self.pipeline_controller.is_enabled,
            tamper_detector=self.tamper_detector,
            inference_gate=self.inference_gate,
        )
        w.snapshot_interval = self.db.get_setting(f"snapshot_interval_{cam_id}", 0)
        w.session_labels = self.session_labels
        w.policies = self.policies
        w.assignment = self.assignments.get(str(cam_id), "Managed")
        w.set_recording_enabled(recording_enabled, run_id=run_id)
        if bundle is not None:
            w.bundle = bundle
        return w

    def configure_camera(self, config, *, apply=False, snapshot_interval=None):
        """Stop the old source before activating its replacement role and stream."""
        with self._session_lock:
            saved = self.camera_manager.save_camera_config(config)
            if snapshot_interval is not None:
                self.db.set_setting(f"snapshot_interval_{config.id}", snapshot_interval)
            self.sync_camera_workers()
            worker = self.workers.get(config.id)
            if worker:
                with worker.frame_lock:
                    worker.clear_live()
                    if snapshot_interval is not None:
                        worker.snapshot_interval = snapshot_interval
                if config.enabled and (apply or (self._started and self._active_run)):
                    self.camera_manager.restart_camera(config.id)
            return self.camera_manager.get_camera_status(config.id) or saved

    def sync_camera_workers(self, count: int | None = None) -> int:
        with self._session_lock:
            return self._sync_workers(count)

    def _sync_workers(self, count):
        eff_count = self.camera_manager.set_camera_count(count) if count is not None else self.camera_manager.configured_camera_count
        cams = {c.id: c for c in self.db.get_cameras(only_configured=True)}
        rec_enabled = (self._active_run is not None) if self.config.require_manual_session else True
        run_id = self._active_run.id if self._active_run is not None else None

        # Stop & remove workers above eff_count without touching DB history
        for cid in list(self.workers.keys()):
            if cid > eff_count or (cid in cams and cams[cid].role != self.workers[cid].camera_role):
                old = self.workers[cid]
                old.stop()
                old.set_recording_enabled(False)
                self.tracker_engine.reset_camera(cid)
                if getattr(old, "bundle", None):
                    old.bundle.tracker.reset_camera(cid)
                self.person_reid.invalidate_camera(cid)
                self.tamper_detector.reset_camera(cid)
                self.occupancy_engine.update_live_tracks(cid, [])
                with self.event_manager.event_lock:
                    self.event_manager.registries.pop(cid, None)
                    candidates = self.event_manager.candidates
                    retained = [item for item in candidates if item["camera"] != cid]
                    candidates.clear()
                    candidates.extend(retained)
                self.outside_ids.discard(cid)
                self.vault_ids.discard(cid)
                self.workers.pop(cid, None)

        # Create missing workers 1..eff_count and update roles
        for cid in range(1, eff_count + 1):
            cam = cams.get(cid)
            default_role = (
                CameraRole.VAULT_ROOM if cid == 1 else (CameraRole.OUTSIDE_ROOM if cid == 2 else CameraRole.GENERAL_MONITORING)
            )
            role = cam.role if cam else default_role
            if role == CameraRole.OUTSIDE_ROOM:
                self.outside_ids.add(cid)
            elif role == CameraRole.VAULT_ROOM:
                self.vault_ids.add(cid)
            w = self.workers.get(cid)
            if w is None:
                w = self._make_worker(cid, role, rec_enabled, run_id)
                self.workers[cid] = w
                if self._started:
                    w.start()
            else:
                w.camera_role = role
        return eff_count

    def assign_model(self, cid, model):
        if model not in ("Managed", "Original", "Disabled"):
            raise ValueError(model)
        with self._session_lock:
            worker = self.workers[cid]
            with worker.frame_lock:
                assignments = {**self.assignments, str(cid): model}
                self.db.set_setting("camera_models", assignments)
                self.assignments = assignments
                worker.assignment = model
                worker.clear_live()
                self.person_reid.invalidate_camera(cid)
                for engine in (worker.outside_validator, worker.outside_line_engine, worker.inside_line_engine):
                    if engine:
                        engine.reset()
                self.tracker_engine.reset_camera(cid)
                if getattr(worker, "bundle", None):
                    worker.bundle.tracker.reset_camera(cid)

    def set_camera_count(self, count: int) -> int:
        return self.sync_camera_workers(count)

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
        """Share verified outside observations across doorway workers."""
        if self.person_reid.cross_camera is not None:
            return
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
        self.person_reid.stop_async_worker()
        self.camera_manager.stop_all()
        logger.info("VaultSystemCoordinator stopped")

    def _collect_camera_init_summary(self, run_id: int) -> list[dict[str, Any]]:
        summary: list[dict[str, Any]] = []
        for cam in self.camera_manager.get_all_camera_statuses(only_configured=True):
            if cam.enabled and self._started:
                handler = self.camera_manager._handlers.get(cam.id)
                if handler and handler.rtsp_url and cam.connection_status == ConnectionStatus.DISCONNECTED:
                    self.camera_manager.connect_camera(cam.id)
                    cam = self.camera_manager.get_camera_status(cam.id) or cam
            summary.append(
                {
                    "camera_id": cam.id,
                    "name": cam.name,
                    "role": cam.role.value,
                    "model": self.workers[cam.id].assignment,
                    "rules": [r.id for r in self.policies.assigned(self.workers[cam.id])],
                    "enabled": cam.enabled,
                    "status": cam.connection_status.value,
                    "last_error": cam.last_error or "",
                }
            )
            self.db.log_camera_connection(
                camera_id=cam.id,
                camera_name=cam.name,
                event_type="INITIALIZED",
                new_status=cam.connection_status.value,
                run_id=run_id,
                detail="Enabled" if cam.enabled else "Disabled",
            )
        return summary

    def _collect_pipeline_init_summary(self) -> tuple[dict[str, Any], list[str]]:
        failures: list[str] = []
        stages_list: list[dict[str, Any]] = []
        for st in self.pipeline_controller.get_stage_snapshots():
            stages_list.append(
                {
                    "step": st.step,
                    "key": st.key,
                    "name": st.name,
                    "model_name": st.model_name,
                    "enabled": st.enabled,
                    "load_state": st.load_state,
                    "status": st.status,
                }
            )
            if st.enabled and st.load_state == "Failed":
                failures.append(f"{st.name} model failed to load")
        summary = {
            "stages": stages_list,
            "enabled_count": sum(1 for s in stages_list if s["enabled"]),
            "total_stages": len(stages_list),
            "tampering_enabled": self.pipeline_controller.is_enabled("camera_tampering"),
            "rule_engine_loaded": self.rule_engine is not None,
        }
        return summary, failures

    def _verify_initial_occupancy(self, run_id: int) -> tuple[str, int, list[Any]]:
        """Step 5: Check unresolved prior visits & live observations without fabricating entries."""
        unresolved = self.db.list_unfinished_prior_visits(exclude_run_id=run_id)
        if not unresolved:
            return "Verified (Empty)", 0, []
        return "Verification Required", 0, unresolved

    def verify_occupancy_operator(
        self,
        run_id: int,
        carry_forward_visit_ids: list[int],
        close_visit_ids: list[int],
        operator_note: str = "Verified by operator",
    ) -> MonitoringRunOut | None:
        """Carry forward verified occupants (preserving original entry time & ID) and close exited ones."""
        with self._session_lock:
            carried = 0
            for vid in carry_forward_visit_ids:
                res = self.db.carry_forward_visit(prior_visit_id=vid, target_run_id=run_id)
                if res is not None:
                    carried += 1
            for vid in close_visit_ids:
                self.db.reconcile_session(vid, target_status="RECONCILED")
            status_txt = f"Verified ({carried} Inside)" if carried > 0 else "Verified (0 Inside)"
            return self.db.set_run_occupancy_verification(run_id, status_txt, initial_occupancy_count=carried)

    def start_monitoring_session(self, name: str | None = None) -> MonitoringRunOut:
        """Create one run per start transition while preserving permanent profiles and history."""
        with self._session_lock:
            if self._active_run is not None:
                return self._active_run
            self.sync_camera_workers()

            # Step 1 — Generate Session (INITIALIZING)
            run = self.db.begin_initializing_run(name=name)

            # Step 2 — Initialize Cameras
            cam_summary = self._collect_camera_init_summary(run.id)

            # Step 3 — Initialize AI Pipeline & Rule Engine
            pipe_summary, failures = self._collect_pipeline_init_summary()
            if failures:
                failed = self.db.fail_monitoring_run_init(
                    run.id,
                    "; ".join(failures),
                    camera_init_summary=cam_summary,
                    pipeline_init_summary=pipe_summary,
                )
                return failed or run

            # Step 4 — Initialize Fresh Monitoring State (preserving Person Gallery & History)
            self._was_disconnected_alerted.clear()
            self._disconnect_since = {cid: time.monotonic() for cid in list(self._disconnect_since)}
            self.rule_engine._crowd_since = None
            self.rule_engine._outside_track_first_seen.clear()
            self.session_labels.begin(run.id)
            for worker in self.workers.values():
                worker.set_recording_enabled(False)
                self.tamper_detector.reset_camera(worker.camera_id)
                for engine in (worker.outside_validator, worker.outside_line_engine, worker.inside_line_engine):
                    if engine:
                        engine.reset()
            self.person_reid.reset_runtime_caches(run_id=run.id)
            bundle = getattr(getattr(self, "model_manager", None), "active", None)
            if bundle:
                for camera in list(self.workers.keys()):
                    bundle.tracker.reset_camera(camera)
                    bundle.counts[camera] = 0
            for cam_id in list(self.workers.keys()):
                self.tracker_engine.reset_camera(cam_id)

            self.alert_manager.set_active_run(run.id)
            self.event_manager.set_active_run(run.id)
            self.occupancy_engine.set_active_run(run.id)

            # Step 5 — Occupancy Verification (never blind-resets unexited occupants)
            occ_ver_status, init_occ_cnt, _unresolved = self._verify_initial_occupancy(run.id)

            # Step 6 — Activate Session
            activated = self.db.activate_monitoring_run(
                run.id,
                camera_init_summary=cam_summary,
                pipeline_init_summary=pipe_summary,
                occupancy_verification_status=occ_ver_status,
                initial_occupancy_count=init_occ_cnt,
            ) or run
            self._active_run = activated
            for worker in self.workers.values():
                worker.set_recording_enabled(True, run_id=activated.id)
            logger.info("Activated monitoring session %s (%s) [Occupancy: %s]", activated.session_code, activated.name, occ_ver_status)
            return activated

    def _stop_run_locked(self, note: str = "") -> MonitoringRunOut | None:
        if self._active_run is None:
            return None
        run_id = self._active_run.id
        for worker in self.workers.values():
            worker.set_recording_enabled(False, run_id=None)
        stopped = self.db.stop_monitoring_run(run_id, note=note)
        for cam in self.camera_manager.get_all_camera_statuses(only_configured=True):
            self.db.log_camera_connection(
                camera_id=cam.id,
                camera_name=cam.name,
                event_type="SESSION_END",
                new_status=cam.connection_status.value,
                run_id=run_id,
                detail="Session completed",
            )
        self._active_run = None
        self.person_reid.stop_async_worker()
        self.session_labels.begin(None)
        self.alert_manager.set_active_run(None)
        self.event_manager.set_active_run(None)
        self.occupancy_engine.stop_active_run()
        logger.info("Stopped monitoring session #%s cleanly", run_id)
        return stopped

    def stop_monitoring_session(self, note: str = "") -> MonitoringRunOut | None:
        """Stop the active monitoring session cleanly without fabricating exits or merging runs."""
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
            "interrupted_sessions": self.interrupted_sessions_on_startup,
        }

    def _on_camera_status_change(self, camera_id: int, status: ConnectionStatus, error: str) -> None:
        cam = self.camera_manager.get_camera_status(camera_id)
        cam_name = cam.name if cam else f"Camera {camera_id:02d}"
        prev = self._last_cam_statuses.get(camera_id)
        self._last_cam_statuses[camera_id] = status
        eff_run_id = self._active_run.id if self._active_run is not None else None
        if hasattr(self, "db") and prev != status:
            self.db.log_camera_connection(
                camera_id=camera_id,
                camera_name=cam_name,
                event_type=status.value,
                previous_status=prev.value if prev else "",
                new_status=status.value,
                run_id=eff_run_id,
                detail=error or status.value,
            )
        if hasattr(self, "tamper_detector"):
            self.tamper_detector.update_connection_status(camera_id, status)
        if status in (ConnectionStatus.RECONNECTING, ConnectionStatus.ERROR):
            if camera_id not in self._disconnect_since:
                self._disconnect_since[camera_id] = time.monotonic()
        elif status == ConnectionStatus.DISCONNECTED:
            self._disconnect_since.pop(camera_id, None)
            self._was_disconnected_alerted.discard(camera_id)
        elif status == ConnectionStatus.CONNECTED:
            self._disconnect_since.pop(camera_id, None)
            if self.config.require_manual_session and eff_run_id is None:
                self._was_disconnected_alerted.discard(camera_id)
                return
            if camera_id in self._was_disconnected_alerted:
                self._was_disconnected_alerted.discard(camera_id)
                self.alert_manager.emit_alert(
                    category=AlertCategory.CAMERA_RECONNECTED,
                    severity=AlertSeverity.INFO,
                    title=f"Camera {camera_id} Reconnected",
                    message=f"{cam_name} RTSP stream restored.",
                    camera_id=camera_id,
                    dedup_key=f"cam_reconn_{camera_id}",
                    dedup_window_sec=5.0,
                    run_id=eff_run_id,
                )

    def _housekeeping_loop(self) -> None:
        while not self._housekeeping_stop.is_set():
            try:
                if self.config.require_manual_session and self._active_run is None:
                    self._housekeeping_stop.wait(1)
                    continue
                with self._session_lock:
                    if self.config.require_manual_session and self._active_run is None:
                        continue
                    self.occupancy_engine.check_periodic_rules()
                    if self.vault_ids or self.outside_ids:
                        self.rule_engine.evaluate(
                            self.occupancy_engine.get_summary(),
                            camera_id=min(self.vault_ids or self.outside_ids),
                            run_id=self._active_run.id if self._active_run else None,
                        )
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
                            eff_run = self._active_run.id if self._active_run else None
                            if self.rule_engine.settings.camera_offline_enabled:
                                self.rule_engine.record_policy_event(
                                    "Camera Offline",
                                    f"{cam.name} lost RTSP stream ({cam.last_error or 'reconnecting'}).",
                                    severity=AlertSeverity.CRITICAL,
                                    run_id=eff_run,
                                    camera_id=cam_id,
                                    camera_name=cam.name,
                                    dedup_key=f"cam_offline_{cam_id}",
                                    dedup_window_sec=30.0,
                                )
                            self.alert_manager.emit_alert(
                                category=AlertCategory.CAMERA_DISCONNECTED,
                                severity=AlertSeverity.CRITICAL,
                                title=f"Camera {cam_id} Disconnected",
                                message=f"{cam.name} lost RTSP stream ({cam.last_error or 'reconnecting'}).",
                                camera_id=cam_id,
                                dedup_key=f"cam_disc_{cam_id}",
                                dedup_window_sec=30.0,
                                run_id=eff_run,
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
