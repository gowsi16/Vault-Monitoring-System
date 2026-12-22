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
from vault_monitor.models.schemas import (
    AlertCategory,
    AlertSeverity,
    Camera2LinesSchema,
    CameraRole,
    EventStatus,
    EventType,
    PolygonROISchema,
    ROIConfigSchema,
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

        self._recording_enabled: bool = recording_enabled
        self.frame_lock = threading.Lock()
        self._run_id: int | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest_view = CameraProcessedView(camera_id=camera_id)
        self._last_processed_seq: int = -1

    def set_recording_enabled(self, enabled: bool, run_id: int | None = None) -> None:
        with self._lock:
            self._recording_enabled = enabled
            self._run_id = run_id if enabled else None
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
    ) -> CameraProcessedView:
        """Process one frame synchronously (used by worker thread and deterministic tests)."""
        t0 = time.perf_counter()
        now_dt = now_dt or datetime.utcnow()
        now_m = now_mono if now_mono is not None else time.monotonic()
        h, w = frame.shape[:2]

        roi: PolygonROISchema = self.polygon_manager.get_polygon(self.camera_id)
        lines_cfg: Camera2LinesSchema = self.polygon_manager.get_camera_lines(self.camera_id)
        roi_cfg: ROIConfigSchema = self.polygon_manager.get_roi_config(self.camera_id)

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
            )
            with self._lock:
                self._latest_view = view
            return view

        bundle = getattr(self, "bundle", None)
        if bundle:
            tracked = bundle.track(self.camera_id, frame)
        elif isinstance(self.detector, HumanDetectionEngine):
            detections = self.detector.detect(frame, tracking=True)
            tracked = self.tracker_engine.get_tracker(self.camera_id).update(
                detections, frame, minimum_confidence=self.detector.config.detection_confidence)
        else:
            detections = self.detector.detect(frame)
            tracked = self.tracker_engine.update(self.camera_id, detections, frame)

        crossing_results = []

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
        else:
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
        region = roi_cfg.outside_region if self.camera_id == 1 else roi_cfg.inside_region
        if len(region) >= 3:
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

        if bundle and crossing_results:
            bundle.local.skip = False
        if self.person_reid is not None:
            try:
                self.person_reid.observe_frame(
                    self.camera_id,
                    tracked,
                    frame,
                    now_dt,
                    camera_name=camera_name,
                    allow_detection_capture=True,
                    run_id=eff_run_id,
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

        if self.event_manager is not None:
            self.event_manager.process_people(
                self.camera_id, camera_name, tracked, frame, now_m, now_dt,
                crossing_results, eff_run_id,
                len(roi_cfg.inside_region) >= 3 or bool(roi_cfg.inner_line and roi_cfg.outer_line),
            )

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
        while not self._stop_event.is_set():
            interval = 1.0 / max(1.0, self.inference_fps)
            t0 = time.monotonic()
            pkt = self.camera_manager.get_latest_frame(self.camera_id)
            if pkt is not None and pkt.sequence != self._last_processed_seq:
                self._last_processed_seq = pkt.sequence
                cam_cfg = self.camera_manager.get_camera_status(self.camera_id)
                cam_name = cam_cfg.name if cam_cfg else f"Camera {self.camera_id}"
                try:
                    with self.frame_lock:
                        self.process_single_frame(pkt.frame, cam_name, pkt.timestamp, pkt.monotonic_ts)
                except Exception as exc:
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
                if cam_cfg and cam_cfg.connection_status.value in ("DISCONNECTED", "UNCONFIGURED", "ERROR"):
                    if self.occupancy_engine is not None:
                        self.occupancy_engine.update_live_tracks(self.camera_id, [])

            elapsed = time.monotonic() - t0
            wait_s = max(0.01, interval - elapsed)
            self._stop_event.wait(wait_s)
