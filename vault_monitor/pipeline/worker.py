"""Per-camera background AI processing worker."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from vault_monitor.ai.detector import DetectorProtocol, HumanDetectionEngine
from vault_monitor.ai.tracker import PersonTrackingEngine
from vault_monitor.camera.manager import CameraManager
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.events.event_manager import EntryExitEventManager
from vault_monitor.events.occupancy_engine import OccupancyMonitoringEngine
from vault_monitor.events.person_reid import PermanentPersonReIDService
from vault_monitor.events.tamper_detector import CameraTamperDetector
from vault_monitor.models.schemas import (
    AlertCategory,
    AlertSeverity,
    Camera2LinesSchema,
    CameraRole,
    ConnectionStatus,
    EventStatus,
    EventType,
    PolygonROISchema,
    ROIConfigSchema,
    TamperingStatus,
    TrackedPerson,
)
from vault_monitor.roi.line_crossing import InsideLineCrossingEngine, OutsidePolygonArrivalValidator
from vault_monitor.roi.polygon_manager import PolygonROIManager, signed_distance_to_polygon

logger = logging.getLogger(__name__)


@dataclass
class CameraProcessedView:
    camera_id: int
    raw_frame: np.ndarray | None = None
    frame_width: int = 0
    frame_height: int = 0
    tracked_persons: list[TrackedPerson] = field(default_factory=list)
    roi: PolygonROISchema | None = None
    lines_cfg: Camera2LinesSchema | None = None
    roi_cfg: ROIConfigSchema | None = None
    inference_ms: float = 0.0
    updated_at: datetime | None = None
    tamper_status: str = TamperingStatus.DISCONNECTED.value
    tamper_detail: str = ""


class CameraProcessingWorker:
    """Runs human detection, per-camera tracking, and ROI/line processing independently per camera."""

    def __init__(
        self,
        camera_id: int,
        camera_role: CameraRole,
        camera_manager: CameraManager,
        detector: DetectorProtocol,
        tracker_engine: PersonTrackingEngine,
        polygon_manager: PolygonROIManager,
        outside_validator: OutsidePolygonArrivalValidator | None = None,
        outside_line_engine: InsideLineCrossingEngine | None = None,
        inside_line_engine: InsideLineCrossingEngine | None = None,
        event_manager: EntryExitEventManager | None = None,
        occupancy_engine: OccupancyMonitoringEngine | None = None,
        alert_manager: AlertManager | None = None,
        person_reid: PermanentPersonReIDService | None = None,
        inference_fps: float = 10.0,
        on_frame_processed: Callable[[CameraProcessedView], None] | None = None,
        recording_enabled: bool = True,
        stage_checker: Callable[[str], bool] | None = None,
        tamper_detector: CameraTamperDetector | None = None,
        inference_gate: threading.Semaphore | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.camera_role = camera_role
        self.camera_manager = camera_manager
        self.detector = detector
        self.tracker_engine = tracker_engine
        self.polygon_manager = polygon_manager
        self.outside_validator = outside_validator
        self.outside_line_engine = outside_line_engine
        self.inside_line_engine = inside_line_engine
        self.event_manager = event_manager
        self.occupancy_engine = occupancy_engine
        self.alert_manager = alert_manager
        self.person_reid = person_reid
        self.inference_fps = max(1.0, float(inference_fps))
        self._on_frame_processed = on_frame_processed
        self.stage_checker = stage_checker
        self.tamper_detector = tamper_detector
        self.inference_gate = inference_gate

        self._recording_enabled: bool = recording_enabled
        self.frame_lock = threading.RLock()
        self.snapshot_interval = 0
        self.next_snapshot = 0
        self.session_labels = None
        self.policies = None
        self.policy_state = {}
        self.tamper_until = 0
        self.policy_version = None
        self.assignment = "Managed"
        self.detection_status = "Detection Stopped"
        self._run_id: int | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest_view = CameraProcessedView(camera_id=camera_id)
        self._last_processed_seq: int = -1
        self._schedule_offset = (camera_id - 1) * (1.0 / self.inference_fps) / 5.0

    def _stage_enabled(self, key: str) -> bool:
        return True if self.stage_checker is None else bool(self.stage_checker(key))

    def _save_tamper_evidence(self, frame: np.ndarray | None, now_dt: datetime, tamper_type: str) -> str | None:
        if frame is None or frame.size == 0 or self.event_manager is None:
            return None
        snap_mgr = getattr(self.event_manager, "snapshot_manager", None)
        if snap_mgr is None:
            return None
        try:
            import cv2
            from pathlib import Path

            t_dir = Path(snap_mgr.snapshots_root) / "tampering" / now_dt.strftime("%Y-%m-%d")
            t_dir.mkdir(parents=True, exist_ok=True)
            safe_t = "".join(ch if ch.isalnum() else "_" for ch in (tamper_type or "tamper")).strip("_").lower()
            out_path = t_dir / f"cam{self.camera_id}_{safe_t}_{now_dt.strftime('%H%M%S_%f')}.png"
            return str(out_path) if cv2.imwrite(str(out_path), frame) else None
        except Exception:
            return None

    def _evaluate_tampering(self, frame: np.ndarray | None, now_dt: datetime, cam_name: str = "") -> tuple[str, str]:
        if not self._stage_enabled("camera_tampering"):
            return "Disabled", "Tampering detection stage disabled"
        if self.tamper_detector is None:
            return TamperingStatus.NORMAL.value, "Normal"
        cam_cfg = self.camera_manager.get_camera_status(self.camera_id)
        conn_st = cam_cfg.connection_status if cam_cfg else ConnectionStatus.CONNECTED
        if frame is not None and frame.size > 0 and conn_st != ConnectionStatus.CONNECTED:
            conn_st = ConnectionStatus.CONNECTED
        prev_status = self.tamper_detector.get_state(self.camera_id).status
        tst = self.tamper_detector.evaluate_frame(self.camera_id, frame, conn_status=conn_st, now_dt=now_dt)

        db = getattr(self.event_manager, "db", None)
        with self._lock:
            eff_run_id = self._run_id if self._recording_enabled else None

        if tst.status == TamperingStatus.SUSPECTED and prev_status != TamperingStatus.SUSPECTED:
            if db is not None and hasattr(db, "record_tampering_event"):
                db.record_tampering_event(
                    camera_id=self.camera_id,
                    camera_name=cam_name or f"Camera {self.camera_id:02d}",
                    tampering_type=tst.tampering_type or "Signal Anomaly",
                    run_id=eff_run_id,
                    detection_time=tst.detected_at or now_dt,
                    severity="WARNING",
                    event_status="Suspected",
                    detail=tst.detail,
                )
        elif tst.status == TamperingStatus.CONFIRMED:
            if prev_status != TamperingStatus.CONFIRMED and db is not None and hasattr(db, "record_tampering_event"):
                ev_snap = self._save_tamper_evidence(frame, now_dt, tst.tampering_type)
                db.record_tampering_event(
                    camera_id=self.camera_id,
                    camera_name=cam_name or f"Camera {self.camera_id:02d}",
                    tampering_type=tst.tampering_type or "Signal Tampering",
                    run_id=eff_run_id,
                    detection_time=tst.detected_at or now_dt,
                    confirmation_time=tst.confirmed_at or now_dt,
                    severity="CRITICAL",
                    event_status="Confirmed",
                    evidence_snapshot_path=ev_snap,
                    detail=tst.detail,
                )
            if self.alert_manager is not None:
                self.alert_manager.emit_alert(
                    category=AlertCategory.CAMERA_TAMPERING,
                    severity=AlertSeverity.CRITICAL,
                    title=f"Camera {self.camera_id} Tampering Confirmed",
                    message=f"{cam_name or f'Camera {self.camera_id}'}: {tst.detail}",
                    camera_id=self.camera_id,
                    dedup_key=f"tamper_c{self.camera_id}",
                    dedup_window_sec=20.0,
                    timestamp=now_dt,
                    run_id=eff_run_id,
                )
        elif tst.status == TamperingStatus.RECOVERING and prev_status != TamperingStatus.RECOVERING:
            if db is not None and hasattr(db, "record_tampering_event"):
                db.record_tampering_event(
                    camera_id=self.camera_id,
                    camera_name=cam_name or f"Camera {self.camera_id:02d}",
                    tampering_type=tst.tampering_type or "Signal Tampering",
                    run_id=eff_run_id,
                    severity="WARNING",
                    event_status="Recovering",
                    detail=tst.detail,
                )
        elif tst.status == TamperingStatus.NORMAL and prev_status in (
            TamperingStatus.SUSPECTED,
            TamperingStatus.CONFIRMED,
            TamperingStatus.RECOVERING,
        ):
            if db is not None and hasattr(db, "resolve_tampering_event"):
                db.resolve_tampering_event(self.camera_id, recovery_time=now_dt, status="Recovered", run_id=eff_run_id)

        return tst.status.value, tst.detail

    def clear_live(self):
        self.policy_state.clear()
        self.detection_status = "Detection Stopped"
        with self._lock:
            self._latest_view = CameraProcessedView(camera_id=self.camera_id)
        if self.occupancy_engine:
            self.occupancy_engine.update_live_tracks(self.camera_id, [])

    def set_recording_enabled(self, enabled: bool, run_id: int | None = None) -> None:
        with self.frame_lock, self._lock:
            self.policy_state.clear()
            self.detection_status = "Detection Stopped"
            self.tamper_until = 0
            self.next_snapshot = 0
            self._recording_enabled = enabled
            self._run_id = run_id if enabled else None
            self.record_from = time.monotonic()
            if not enabled:
                self._latest_view = CameraProcessedView(camera_id=self.camera_id)

    def start(self) -> None:
        self.stop()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"AIWorker-Cam{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def set_inference_fps(self, fps: float) -> None:
        self.inference_fps = max(1.0, float(fps))

    def get_latest_view(self) -> CameraProcessedView:
        with self._lock:
            return self._latest_view

    def process_single_frame(
        self,
        frame: np.ndarray,
        camera_name: str,
        now_dt: datetime | None = None,
        now_mono: float | None = None,
        *,
        async_reid: bool = False,
    ) -> CameraProcessedView:
        """Process one frame synchronously (used by worker thread and deterministic tests)."""
        t0 = time.perf_counter()
        now_dt = now_dt or datetime.utcnow()
        now_m = now_mono if now_mono is not None else time.monotonic()
        h, w = frame.shape[:2]

        roi: PolygonROISchema = self.polygon_manager.get_polygon(self.camera_id)
        lines_cfg: Camera2LinesSchema = self.polygon_manager.get_camera_lines(self.camera_id)
        roi_cfg: ROIConfigSchema = self.polygon_manager.get_roi_config(self.camera_id)

        doorway = self.camera_role in (CameraRole.OUTSIDE_ROOM, CameraRole.VAULT_ROOM)
        tamper_status, tamper_detail = ("Disabled", "")
        custom_tamper = self.policies and self.policies.mode(self.camera_id) == "Custom" and any(
            r.tamper and r.camera == self.camera_id and r.role == self.camera_role.value
            for r in self.policies.rules)
        if (doorway or self.camera_id in (1, 2)) and not custom_tamper:
            tamper_status, tamper_detail = self._evaluate_tampering(frame, now_dt, camera_name)

        with self._lock:
            rec_enabled = self._recording_enabled
            eff_run_id = self._run_id

        if not rec_enabled:
            view = CameraProcessedView(
                camera_id=self.camera_id,
                raw_frame=frame,
                frame_width=w,
                frame_height=h,
                tracked_persons=[],
                roi=roi,
                lines_cfg=lines_cfg,
                roi_cfg=roi_cfg,
                inference_ms=0.0,
                updated_at=now_dt,
                tamper_status=tamper_status,
                tamper_detail=tamper_detail,
            )
            with self._lock:
                self._latest_view = view
            return view

        det_enabled = self.assignment != "Disabled" and self._stage_enabled("person_detection")
        trk_enabled = self._stage_enabled("person_tracking")
        mov_enabled = self._stage_enabled("movement_analysis")
        reid_enabled = self._stage_enabled("person_reid")
        match_enabled = self._stage_enabled("identity_matching")
        ee_enabled = self._stage_enabled("entry_exit_engine")
        occ_enabled = self._stage_enabled("occupancy_management")

        bundle = getattr(self, "bundle", None) if self.assignment == "Managed" else None
        detections = []
        if not det_enabled:
            tracked = []
        elif not doorway or not trk_enabled:
            detections = ([p for p, _ in bundle.models["detector"].run(frame)] if bundle
                          else self.detector.detect(frame))
            tracked = [TrackedPerson(self.camera_id, i, d.bbox, d.confidence)
                       for i, d in enumerate(detections, 1)]
        elif bundle:
            tracked = bundle.track(self.camera_id, frame)
            detections = [p for p, _ in bundle.local.results]
        elif isinstance(self.detector, HumanDetectionEngine):
            detections = self.detector.detect(frame, tracking=True)
            tracked = self.tracker_engine.get_tracker(self.camera_id).update(
                detections, frame, minimum_confidence=self.detector.config.detection_confidence)
        else:
            detections = self.detector.detect(frame)
            tracked = self.tracker_engine.update(self.camera_id, detections, frame)

        if det_enabled and not bundle and getattr(getattr(self.detector, "inference", None), "error", None):
            raise RuntimeError(self.detector.inference.error)
        if isinstance(self.detector, HumanDetectionEngine) and not bundle:
            detections = [d for d in detections if d.confidence >= self.detector.config.detection_confidence]
        self.detection_status = "Detection Active" if det_enabled else "Detection Stopped"
        if (not doorway and tracked and self.snapshot_interval and now_m >= self.next_snapshot
                and eff_run_id and self._stage_enabled("snapshot_capture")):
            self.next_snapshot = now_m + self.snapshot_interval
            try:
                path = self.event_manager.snapshot_manager.capture_confirmed_snapshot(
                    frame, self.camera_id, camera_name, 0, EventType.GENERAL_DETECTION,
                    EventStatus.CONFIRMED, now_dt, f"{eff_run_id}_{self.camera_id}_{now_dt.isoformat()}")
                if path:
                    self.event_manager.db.save_general_snapshot(
                        eff_run_id, self.camera_id, camera_name, now_dt, path,
                        max(person.confidence for person in tracked))
            except Exception:
                logger.exception("Unable to save general snapshot for camera %s", self.camera_id)
        if doorway and self.policies:
            try:
                self.policies.evaluate(self, frame, detections, roi_cfg, camera_name, now_dt, now_m)
            except Exception:
                logger.exception("Policy evaluation failed for camera %s", self.camera_id)
        if custom_tamper and self._stage_enabled("camera_tampering") and any(
                r.tamper for r in self.policies.assigned(self)):
            tamper_status = (TamperingStatus.CONFIRMED.value if now_m < self.tamper_until
                             else TamperingStatus.NORMAL.value)
            tamper_detail = "Camera rules"
        crossing_results = []

        if mov_enabled and trk_enabled and det_enabled:
            if self.camera_role == CameraRole.OUTSIDE_ROOM:
                has_doorway_lines = (
                    len(roi_cfg.polygon_points) >= 3
                    and (
                        (bool(roi_cfg.outer_line or roi_cfg.entry_line) and bool(roi_cfg.inner_line or roi_cfg.exit_line))
                        or (len(roi_cfg.inside_region) >= 3 and len(roi_cfg.outside_region) >= 3)
                    )
                )
                if has_doorway_lines and self.outside_line_engine is not None:
                    tracked, crossing_results = self.outside_line_engine.process_frame(
                        tracked_persons=tracked,
                        lines_cfg=lines_cfg,
                        frame_width=w,
                        frame_height=h,
                        raw_frame=frame,
                        now_dt=now_dt,
                        now_mono=now_m,
                        roi=roi,
                        roi_cfg=roi_cfg,
                        preserve_existing_state=False,
                    )
                elif self.outside_validator is not None:
                    tracked, crossing_results = self.outside_validator.process_frame(
                        tracked_persons=tracked,
                        roi=roi,
                        frame_width=w,
                        frame_height=h,
                        raw_frame=frame,
                        now_dt=now_dt,
                        now_mono=now_m,
                    )
            elif self.camera_role == CameraRole.VAULT_ROOM:
                if self.inside_line_engine is not None:
                    tracked, crossing_results = self.inside_line_engine.process_frame(
                        tracked_persons=tracked,
                        lines_cfg=lines_cfg,
                        frame_width=w,
                        frame_height=h,
                        raw_frame=frame,
                        now_dt=now_dt,
                        now_mono=now_m,
                        roi=roi,
                        roi_cfg=roi_cfg,
                        preserve_existing_state=False,
                    )

        # A doorway polygon describes a passage, not the floor area of either room.
        region = roi_cfg.outside_region if self.camera_role == CameraRole.OUTSIDE_ROOM else roi_cfg.inside_region
        if doorway and len(region) >= 3:
            polygon = [(pt.x*w, pt.y*h) for pt in region]
            for person in tracked:
                x1, _, x2, y2 = person.bbox
                foot = (min(w-1, max(0, (x1+x2)/2)), min(h-1, max(0, y2)))
                person.room_visible = signed_distance_to_polygon(foot, polygon) <= .005*min(w,h)

        if self.occupancy_engine is not None:
            self.occupancy_engine.update_live_tracks(
                self.camera_id,
                tracked,
                now_mono=now_m,
                has_polygon=(len(roi_cfg.polygon_points) >= 3),
                detection_count=len(detections),
            )

        # Keep the buffered passage image when available. A disappearance can be
        # confirmed after the person has left, when a new frame would be misleading.
        for crossing in crossing_results:
            if (crossing.event_status != EventStatus.CONFIRMED
                    or crossing.event_type not in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT,
                                                   EventType.OUTSIDE_ENTRY, EventType.OUTSIDE_EXIT)
                    or (crossing.frame_snapshot is not None and crossing.frame_snapshot.size)):
                continue
            visible = next((p for p in tracked if p.camera_id == crossing.camera_id
                            and p.track_id == crossing.track_id), None)
            if visible is not None:
                crossing.frame_snapshot = frame.copy()
                crossing.snapshot_time = now_dt
                crossing.snapshot_bbox = visible.bbox
                crossing.keypoints = visible.keypoints

        is_doorway_camera = doorway and trk_enabled and det_enabled
        if bundle and crossing_results:
            bundle.local.skip = False
        if self.person_reid is not None and (is_doorway_camera or crossing_results):
            try:
                if async_reid and not crossing_results and reid_enabled and match_enabled:
                    self.person_reid.enqueue_observe_frame(
                        self.camera_id,
                        tracked,
                        frame,
                        now_dt,
                        camera_name=camera_name,
                        allow_detection_capture=True,
                        run_id=eff_run_id,
                        extract_reid=reid_enabled,
                        match_identity=match_enabled,
                    )
                else:
                    self.person_reid.observe_frame(
                        self.camera_id,
                        tracked,
                        frame,
                        now_dt,
                        camera_name=camera_name,
                        allow_detection_capture=True,
                        run_id=eff_run_id,
                        extract_reid=reid_enabled,
                        match_identity=match_enabled,
                    )
            except Exception:
                # A failed appearance observation must not discard a confirmed crossing
                # or associate it with a stale identity from an earlier frame.
                logger.exception("Identity processing failed for camera %s", self.camera_id)
                self.person_reid.invalidate_camera(self.camera_id)
                for person in tracked:
                    person.identity_label = "Unknown"
                    person.identity_score = None
                    person.activity_message = ""
        elif not is_doorway_camera:
            # General monitoring cameras (e.g., Cameras 3–5): cleanly label live detections & count
            for person in tracked:
                if not person.identity_label:
                    person.identity_label = f"Track {person.track_id}"
                person.activity_message = f"Cam {self.camera_id:02d} Track {person.track_id} detected"

        if self.event_manager is not None and ee_enabled and is_doorway_camera and (mov_enabled or tracked):
            self.event_manager.process_people(
                self.camera_id, camera_name, tracked, frame, now_m, now_dt,
                crossing_results, eff_run_id,
                eff_run_id is None and (len(roi_cfg.inside_region) >= 3 or bool(roi_cfg.inner_line and roi_cfg.outer_line)),
            )

        if eff_run_id and self.session_labels and is_doorway_camera and self.person_reid:
            for person in tracked:
                identity = self.person_reid.get_person_for_track(self.camera_id, person.track_id)
                if identity and identity.get("person_id"):
                    person.identity_label = self.session_labels.label(eff_run_id, identity["person_id"])
        if bundle:
            bundle.measure("pipeline", t0)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        view = CameraProcessedView(
            camera_id=self.camera_id,
            raw_frame=frame,
            frame_width=w,
            frame_height=h,
            tracked_persons=tracked,
            roi=roi,
            lines_cfg=lines_cfg,
            roi_cfg=roi_cfg,
            inference_ms=round(inf_ms, 1),
            updated_at=now_dt,
            tamper_status=tamper_status,
            tamper_detail=tamper_detail,
        )
        with self._lock:
            self._latest_view = view
        if self._on_frame_processed:
            try:
                self._on_frame_processed(view)
            except Exception:
                logger.exception("Error in on_frame_processed callback for cam %s", self.camera_id)
        return view

    def _run(self) -> None:
        if self._schedule_offset:
            self._stop_event.wait(self._schedule_offset)
        while not self._stop_event.is_set():
            try:
                self._poll_frame()
            except Exception:
                logger.exception("Camera %s polling failed", self.camera_id)
                self._stop_event.wait(1)

    def _poll_frame(self):
        interval = 1.0 / max(1.0, self.inference_fps)
        t0 = time.monotonic()
        pkt = self.camera_manager.get_latest_frame(self.camera_id)
        if pkt is not None and pkt.sequence != self._last_processed_seq:
            cam_cfg = self.camera_manager.get_camera_status(self.camera_id)
            cam_name = cam_cfg.name if cam_cfg else f"Camera {self.camera_id}"
            try:
                with self.frame_lock:
                    if self._stop_event.is_set():
                        return
                    if self._run_id and pkt.monotonic_ts < self.record_from:
                        return
                    gate = self.inference_gate
                    acquired = gate.acquire(blocking=False) if gate is not None else True
                    if acquired:
                        self._last_processed_seq = pkt.sequence
                        try:
                            self.process_single_frame(pkt.frame, cam_name, pkt.timestamp, pkt.monotonic_ts, async_reid=True)
                        finally:
                            if gate is not None:
                                gate.release()
            except Exception as exc:
                self.clear_live()
                self.detection_status = "Inference Error"
                logger.exception("Unhandled error processing frame on Camera %s", self.camera_id)
                if self.alert_manager:
                    self.alert_manager.emit_alert(
                        category=AlertCategory.PROCESSING_FAILURE,
                        severity=AlertSeverity.CRITICAL,
                        title=f"Camera {self.camera_id} Processing Failure",
                        message=f"{cam_name} detection/tracking error: {exc}",
                        camera_id=self.camera_id,
                        dedup_key=f"proc_err_c{self.camera_id}",
                        dedup_window_sec=30.0,
                    )
        else:
            cam_cfg = self.camera_manager.get_camera_status(self.camera_id)
            if cam_cfg and cam_cfg.connection_status.value in ("DISCONNECTED", "UNCONFIGURED", "ERROR", "RECONNECTING", "DISABLED"):
                if self.detection_status != "Detection Stopped":
                    self.clear_live()
                if self.tamper_detector is not None and self._stage_enabled("camera_tampering"):
                    self.tamper_detector.update_connection_status(self.camera_id, cam_cfg.connection_status)
                if self.occupancy_engine is not None and self._stage_enabled("occupancy_management"):
                    self.occupancy_engine.update_live_tracks(self.camera_id, [])

        elapsed = time.monotonic() - t0
        wait_s = max(0.01, interval - elapsed)
        self._stop_event.wait(wait_s)

    def preview_roi_detections(self, frame: np.ndarray) -> list[TrackedPerson]:
        """Dry-run ROI test/preview inference (never creates events, sessions, or DB entries)."""
        if self.assignment == "Disabled" or frame is None or frame.size == 0 or not self._stage_enabled("person_detection"):
            return []
        bundle = getattr(self, "bundle", None) if self.assignment == "Managed" else None
        if bundle is not None:
            try:
                dets = [p for p, _ in bundle.models["detector"].run(frame)]
            except Exception:
                return []
        elif isinstance(self.detector, HumanDetectionEngine):
            dets = self.detector.detect(frame, tracking=False)
        else:
            dets = self.detector.detect(frame)
        return [
            TrackedPerson(
                camera_id=self.camera_id,
                track_id=idx + 1,
                bbox=d.bbox,
                confidence=d.confidence,
                identity_label=f"Preview {idx + 1}",
            )
            for idx, d in enumerate(dets)
        ]
