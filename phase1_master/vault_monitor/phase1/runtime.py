"""Reuses the existing acquisition, detector, tracking and camera configuration."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path

import cv2

from vault_monitor.config import AIConfig, RuntimeConfig
from vault_monitor.camera.manager import CameraManager
from vault_monitor.database.manager import DatabaseManager
from vault_monitor.security import CredentialCipher
from vault_monitor.events.tamper_detector import CameraTamperDetector
from vault_monitor.models.schemas import TamperingStatus
from .config import Phase1Config, DISABLED_FEATURES
from .storage import Store
from .session import SessionManager
from .geometry import Crossing, inside, foot
from .capture import CaptureModels, CaptureManager
from .reports import ReportGenerator

logger = logging.getLogger(__name__)


class Phase1Runtime:
    def __init__(self, config=None, detector=None):
        self.config = config or RuntimeConfig()
        self.cipher = CredentialCipher(self.config.paths.key_path)
        self.db = DatabaseManager(self.config.paths.db_path, self.cipher)
        self.settings = Phase1Config.model_validate(self.db.get_setting("phase1", {}))
        self.store = Store(self.config.paths.db_path, self.config.paths.data_dir / "sessions", self.cipher)
        self.reports = ReportGenerator(self.store)
        self.sessions = SessionManager(self.store, self.settings, on_closed=self.reports.submit)
        self.camera_manager = CameraManager(self.db)
        self.detector_override = detector
        self.detector = None
        self.tracker = None
        self.capture_models = None
        self.capture = CaptureManager(self.sessions, self.settings)
        self.crossing = Crossing(self.settings)
        self.signal_monitor = CameraTamperDetector(suspect_frames=1)
        self.signal_status = {}
        self.stop_event = threading.Event()
        self.thread = None
        self.lock = threading.RLock()
        self.boot = uuid.uuid4().hex
        self.frames = {}
        self.processed = {}
        self.inside_confirmation = {}
        self.sequences = {}
        self.recorded_at = {}
        self.status = "NOT STARTED"
        self.inference_ms = {}
        self._closed = False

    def configure(self, settings):
        with self.lock, self.sessions.lock:
            if self.sessions.current:
                raise ValueError("Settings cannot change during an active session")
            self.db.set_setting("phase1", settings.model_dump())
            self.settings = settings
            self.sessions.cfg = settings
            self.sessions.health = {settings.entrance_camera: False, settings.vault_camera: False}
            self.sessions.visible = {settings.entrance_camera: 0, settings.vault_camera: 0}
            self.sessions.last_frames.clear()
            self.sessions.candidates.clear()
            self.crossing = Crossing(settings)
            self.signal_monitor = CameraTamperDetector(suspect_frames=1)
            self.capture = CaptureManager(self.sessions, settings)
            self.inside_confirmation.clear()
            self.detector = self.tracker = self.capture_models = None
            if self.thread and self.thread.is_alive():
                self.camera_manager.stop_all()
                self._start_cameras()

    def _start_cameras(self):
        for cid in (self.settings.entrance_camera, self.settings.vault_camera):
            resolved = self.db.get_camera_resolved_rtsp(cid)
            if resolved and resolved["enabled"] and resolved["rtsp_url"]:
                if resolved["rtsp_url"].startswith("sim://"):
                    self.status = "CONFIGURATION REQUIRED - synthetic streams disabled in Phase 1"
                else:
                    self.camera_manager.connect_camera(cid)

    def _models(self):
        if self.detector is not None:
            return True
        from vault_monitor.ai.detector import HumanDetectionEngine
        from vault_monitor.ai.tracker import PersonTrackingEngine
        c = self.settings
        model = Path(c.person_model)
        if not model.is_absolute():
            model = self.config.paths.models_dir / model
        if not self.detector_override and not model.is_file():
            self.status = "PERSON MODEL UNAVAILABLE - configure local weights"
            return False
        # Explicit local YOLO path prevents implicit model downloads and keeps
        # the large RF-DETR / identity stack outside the Phase 1 working set.
        self.detector = self.detector_override or HumanDetectionEngine(
            AIConfig(detector_backend="yolo", detection_model=str(model), device=c.compute_device,
                     detection_confidence=c.confidence, imgsz=c.inference_resolution, use_pose_for_full_body=False),
            self.config.paths.models_dir)
        self.tracker = PersonTrackingEngine("bytetrack", int(c.inference_fps), c.track_buffer)
        self.capture_models = CaptureModels(c, self.config.paths.models_dir)
        self.status = "MONITORING"
        return True

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.status = "WAITING FOR CAMERAS"
        self._start_cameras()
        self.thread = threading.Thread(target=self._run, name="Phase1Inference", daemon=True)
        self.thread.start()

    def _run(self):
        last_retention = 0
        while not self.stop_event.is_set():
            began = time.monotonic()
            with self.lock:
                for cid in (self.settings.entrance_camera, self.settings.vault_camera):
                    try:
                        packet = self.camera_manager.get_latest_frame(cid)
                        if packet is None or began-packet.monotonic_ts > self.settings.stale_seconds:
                            self.sessions.health_changed(cid, False)
                            continue
                        if self.sequences.get(cid) == packet.sequence:
                            continue
                        self.sequences[cid] = packet.sequence
                        if not self._models():
                            self.sessions.health_changed(cid, False)
                            continue
                        self._process(cid, packet.frame, packet.monotonic_ts)
                    except Exception:
                        # No raw camera URL, sensitive image or exception content in logs.
                        logger.error("Phase 1 camera processing failed for camera %s", cid)
                        self.status = "PROCESSING FAILURE"
                        self.sessions.health_changed(cid, False)
                self.sessions.tick()
            if began-last_retention > 3600:
                self.store.expire(self.settings.retention_days)
                last_retention = began
            self.stop_event.wait(max(.01, 1/self.settings.inference_fps-(time.monotonic()-began)))

    def _process(self, cid, frame, acquired=None):
        started = time.monotonic()
        signal = self.signal_monitor.evaluate_frame(cid, frame)
        self.signal_status[cid] = signal.detail
        detections = self.detector.detect(frame)
        inference = getattr(self.detector, "inference", None)
        if inference is not None and getattr(inference, "error", None):
            raise RuntimeError("Detector unavailable")
        if acquired is not None and time.monotonic()-acquired > self.settings.stale_seconds:
            self.sessions.health_changed(cid, False)
            return
        tracks = self.tracker.update(cid, detections, frame)
        self.inference_ms[cid] = (time.monotonic()-started)*1000
        h, w = frame.shape[:2]
        c = self.settings
        people = [dict(track_id=p.track_id, bbox=(p.bbox[0]/w,p.bbox[1]/h,p.bbox[2]/w,p.bbox[3]/h), confidence=p.confidence)
                  for p in tracks if p.confidence >= c.confidence]
        ignored = c.ignored_entrance if cid == c.entrance_camera else c.ignored_vault
        people = [p for p in people if not inside(foot(p["bbox"]), ignored)]
        self.sessions.health_changed(cid, signal.status == TamperingStatus.NORMAL)
        self.frames[cid] = (frame.copy(), started)
        self.processed[cid] = people
        self.status = "MONITORING"
        if cid == c.entrance_camera:
            entrance = [p for p in people if inside(foot(p["bbox"]), c.entrance_roi)]
            mapping = self.sessions.entrance(entrance, frame)
            with self.sessions.lock:
                person, needed = self.capture.select(entrance, mapping)
                if person and needed:
                    # Detect cards too while looking for face, to reject printed faces.
                    found = self.capture_models.detect(frame, needed | {"id_card"})
                    self.capture.process(person, found, needed, frame, started)
        else:
            for p in people:
                crossed = self.crossing.observe(p["track_id"], p["bbox"], started)
                if crossed:
                    kind, seq = crossed
                    self.sessions.movement(kind, p["track_id"], f"{self.boot}:{cid}:{seq}", frame)
            self.crossing.prune(started)
            present = {p["track_id"] for p in people}
            self.inside_confirmation = {k: v for k,v in self.inside_confirmation.items() if k in present}
            count = 0
            for p in people:
                tid = p["track_id"]
                if inside(foot(p["bbox"]), c.inside_zone):
                    self.inside_confirmation[tid] = self.inside_confirmation.get(tid, 0)+1
                    if self.inside_confirmation[tid] >= c.crossing_frames:
                        count += 1
                else:
                    self.inside_confirmation[tid] = 0
                if inside(foot(p["bbox"]), c.restricted_zone):
                    with self.sessions.lock:
                        self.sessions._start("Restricted zone presence")
                        self.sessions.alert("RESTRICTED_ZONE", "Person detected in restricted zone")
            raw_inside = sum(inside(foot(p["bbox"]), c.inside_zone) for p in people)
            self.sessions.vault_frame(raw_inside, present, count)
        if c.recording_enabled and started-self.recorded_at.get(cid, 0) >= 1:
            with self.sessions.lock:
                if self.sessions.current:
                    self.store.image(self.sessions.current, f"recordings/cam{cid}/{time.time_ns()}", frame)
                    self.recorded_at[cid] = started

    def snapshot(self):
        with self.sessions.lock:
            state = self.sessions.snapshot()
            system = "DEGRADED - CAMERA OR PROCESSING UNAVAILABLE" if self.status == "MONITORING" and not all(state["cameras"].values()) else self.status
            state.update(system=system, branch_name=self.settings.branch_name, device_id=self.settings.device_id,
                         readiness=self.settings.readiness(), features=DISABLED_FEATURES,
                         capture_models=self.capture_models.status if self.capture_models else {"id_card":"NOT LOADED", "face":"NOT LOADED"},
                         capture_instruction=self.capture.message, inference_ms=dict(self.inference_ms),
                         signal_status=dict(self.signal_status),
                         camera_ids=[self.settings.entrance_camera, self.settings.vault_camera])
            return state

    def jpeg(self, cid):
        # Live feed uses the existing acquisition buffer, never waits for inference.
        packet = self.camera_manager.get_latest_frame(cid)
        if packet is None or time.monotonic()-packet.monotonic_ts > self.settings.stale_seconds:
            return None
        frame = packet.frame.copy()
        if self.settings.debug_overlay:
            h,w = frame.shape[:2]
            for p in self.processed.get(cid, []):
                x1,y1,x2,y2 = p["bbox"]
                cv2.rectangle(frame, (int(x1*w),int(y1*h)), (int(x2*w),int(y2*h)), (70,210,80), 2)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return encoded.tobytes() if ok else None

    def stop(self):
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        self.camera_manager.stop_all()
        if self.thread:
            self.thread.join()
        with self.sessions.lock:
            self.sessions._tick_time()
            self.sessions._save()
        self.reports.close()
        self.store.close()
        self.db._session_factory.kw["bind"].dispose()
