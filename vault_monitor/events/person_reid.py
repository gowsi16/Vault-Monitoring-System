"""Permanent Person Re-Identification, Segmentation, Appearance Analysis, and Snapshot QC Service."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Callable

import numpy as np

from vault_monitor.ai.appearance import compute_attribute_similarity, extract_appearance_features
from vault_monitor.ai.identity import Encoder
from vault_monitor.ai.segmentation import PersonSegmentationEngine, SegmentationResult, SegmenterProtocol
from vault_monitor.config import AIConfig, SnapshotConfig
from vault_monitor.database.person_db import PersonIdentityDB
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.events.snapshot_manager import SnapshotCaptureManager
from vault_monitor.events.snapshot_quality import (
    FrameCandidate,
    SnapshotQualityAssessment,
    evaluate_snapshot_quality,
    select_best_frame_candidate,
)
from vault_monitor.models.schemas import (
    ActivityStatus,
    AlertCategory,
    AlertSeverity,
    CrossingState,
    EventOut,
    EventType,
    LocationStatus,
    SessionOut,
    TrackedPerson,
)

logger = logging.getLogger(__name__)

CONFIRMED_REID_EVENTS = {
    EventType.VAULT_ENTRY,
    EventType.VAULT_EXIT,
    EventType.OUTSIDE_ENTRY,
    EventType.OUTSIDE_EXIT,
    EventType.OUTSIDE_ARRIVAL,
}

_NEUTRAL_COLOURS = {"Unknown", "Black", "White", "Grey", "Charcoal", "Dark"}


def format_activity_message(person_label: str, activity_status: str, camera_id: int) -> str:
    """Format clear human-readable movement description for live dashboard and timeline."""
    subject = (
        person_label
        if (person_label and not person_label.upper().startswith("UNKNOWN"))
        else "UNCERTAIN"
    )
    if activity_status == ActivityStatus.PERSON_DETECTED.value:
        cam_side = "inside camera" if camera_id == 1 else "entrance camera"
        return f"{subject} detected by {cam_side}."
    if activity_status == ActivityStatus.APPROACHING_VAULT.value:
        return f"{subject} is approaching the vault entrance."
    if activity_status == ActivityStatus.NEAR_ENTRANCE.value:
        return f"{subject} is near the entrance."
    if activity_status == ActivityStatus.ENTERING_VAULT.value:
        return f"{subject} is entering the vault."
    if activity_status == ActivityStatus.ENTERED_VAULT.value:
        return f"{subject} has fully entered the vault."
    if activity_status == ActivityStatus.INSIDE_VAULT.value:
        return f"{subject} is inside the vault."
    if activity_status == ActivityStatus.APPROACHING_EXIT.value:
        return f"{subject} is approaching the exit."
    if activity_status == ActivityStatus.NEAR_EXIT.value:
        return f"{subject} is near the exit."
    if activity_status == ActivityStatus.EXITING_VAULT.value:
        return f"{subject} is exiting the vault."
    if activity_status == ActivityStatus.EXITED_VAULT.value:
        return f"{subject} has fully exited the vault."
    if activity_status == ActivityStatus.PENDING_VERIFICATION.value:
        return f"{subject} movement or identity is pending verification."
    return f"{subject} is outside the vault."


@dataclass
class ReIDOutcome:
    """Result of identifying or registering a person for a confirmed entry/exit event."""

    permanent_person_id: int | None
    person_label: str
    verification_status: str  # MATCHED_EXISTING | NEW_PERSON_REGISTERED | UNCERTAIN
    similarity: float
    previous_vault_status: str
    updated_vault_status: str
    segmentation_status: str
    snapshot_path: str | None
    mask_path: str | None
    isolated_image_path: str | None
    quality_score: float
    quality_warning: str
    appearance_features: dict[str, Any]
    report: dict[str, Any] | None = None


@dataclass
class _DetectTrackState:
    frames_seen: int = 0
    initial_snapped: bool = False
    report_logged: bool = False
    last_recheck_mono: float = 0.0
    last_seen_mono: float = 0.0
    last_similarity: float = 0.0
    last_verification: str = ""
    last_snapshot_path: str | None = None
    last_activity_status: str = ""
    last_activity_pid: int | None = None


@dataclass
class _PendingRetry:
    event_id: int
    camera_id: int
    camera_name: str
    event_type: EventType
    track_id: int
    session_id: int | None
    run_id: int | None
    created_monotonic: float
    expires_at: float
    best_quality: float
    was_blurry: bool
    is_synthetic_flat: bool
    permanent_person_id: int | None
    person_label: str
    previous_vault_status: str
    updated_vault_status: str


def _cosine_similarity(vec_a: list[float] | np.ndarray, vec_b: list[float] | np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float32).ravel()
    b = np.asarray(vec_b, dtype=np.float32).ravel()
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(a, b) / (na * nb)))))


def _has_distinct_colour_conflict(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> bool:
    u_a = str(feat_a.get("upper_body", {}).get("shirt_colour", "Unknown")).split()[0]
    u_b = str(feat_b.get("upper_body", {}).get("shirt_colour", "Unknown")).split()[0]
    if u_a not in _NEUTRAL_COLOURS and u_b not in _NEUTRAL_COLOURS and u_a != u_b:
        return True
    l_a = str(feat_a.get("lower_body", {}).get("pant_colour", "Unknown")).split()[0]
    l_b = str(feat_b.get("lower_body", {}).get("pant_colour", "Unknown")).split()[0]
    if l_a not in _NEUTRAL_COLOURS and l_b not in _NEUTRAL_COLOURS and l_a != l_b:
        return True
    return False


def _body_similarity(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> float:
    """Small, deliberately conservative body/build cue independent of clothing colour."""
    wa = float(feat_a.get("aspect_wh") or 0.0)
    wb = float(feat_b.get("aspect_wh") or 0.0)
    if wa <= 0 or wb <= 0:
        return 0.5
    return float(max(0.0, min(1.0, 1.0 - abs(wa - wb) / 0.45)))


class PermanentPersonReIDService:
    """Orchestrates person segmentation, appearance extraction, OSNet Re-ID, and quality retries."""

    def __init__(
        self,
        person_db: PersonIdentityDB,
        segmentation_engine: PersonSegmentationEngine | SegmenterProtocol,
        snapshot_manager: SnapshotCaptureManager,
        ai_config: AIConfig | None = None,
        snapshot_config: SnapshotConfig | None = None,
        alert_manager: AlertManager | None = None,
        encoder: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, str] | None] | None = None,
    ) -> None:
        self.person_db = person_db
        self.segmentation_engine = segmentation_engine
        self.snapshot_manager = snapshot_manager
        self.ai_config = ai_config or AIConfig()
        self.snapshot_config = snapshot_config or SnapshotConfig()
        self.alert_manager = alert_manager
        self.encoder: Callable[[np.ndarray], Any] = encoder if encoder is not None else Encoder()

        self._lock = threading.RLock()
        self._recent_frames: dict[int, deque[tuple[float, datetime, np.ndarray, dict[int, tuple[tuple[float, float, float, float], float, list[tuple[float, float, float]] | None]]]]] = {}
        self._session_person_map: dict[int, tuple[int, str]] = {}
        self._visible = {}
        self._gallery = {}
        self.cross_camera = None
        self.verified_samples = {}
        self._track_person_map: dict[tuple[int, int], tuple[int, str, float, float]] = {}
        self._detect_states: dict[tuple[int, int], _DetectTrackState] = {}
        self._processed_events: set[int] = set()
        self._pending_retries: dict[tuple[int, int], _PendingRetry] = {}
        # Ephemeral, session-scoped learned appearance profiles.  The permanent DB is
        # still used for history, but these samples are the only ones eligible for
        # adaptive live learning in the active run.
        self._active_run_id: int | None = None
        self._session_min_person_id: int = 0
        self.session_labels: Any = None
        self._learned_profiles: dict[int, dict[str, Any]] = {}
        self._identity_status: dict[tuple[int, int], str] = {}
        self._async_lock = threading.Lock()
        self._async_event = threading.Event()
        self._async_pending: dict[int, tuple[Any, ...]] = {}
        self._async_stop = threading.Event()
        self._async_thread: threading.Thread | None = None

    def _session_person_label_num(self, run_id: int | None, pid: int | None) -> int | str:
        if pid is None:
            return "?"
        if run_id and self.session_labels is not None:
            lbl = self.session_labels.label(run_id, pid, "")
            if lbl.startswith("Person "):
                return lbl.split(" ", 1)[1]
        return int(pid)

    def start_async_worker(self) -> None:
        with self._async_lock:
            if self._async_thread is not None and self._async_thread.is_alive():
                return
            self._async_stop.clear()
            self._async_thread = threading.Thread(target=self._async_worker_loop, name="osnet-reid-worker", daemon=True)
            self._async_thread.start()

    def stop_async_worker(self) -> None:
        with self._async_lock:
            self._async_pending.clear()
            self._async_stop.set()
            self._async_event.set()
            t = self._async_thread
            self._async_thread = None
        if t is not None and t.is_alive():
            t.join(timeout=2.0)

    def _async_worker_loop(self) -> None:
        while not self._async_stop.is_set():
            self._async_event.wait(timeout=0.25)
            while not self._async_stop.is_set():
                with self._async_lock:
                    if not self._async_pending:
                        self._async_event.clear()
                        break
                    cam_id = next(iter(self._async_pending))
                    item = self._async_pending.pop(cam_id)
                (
                    _cam_id,
                    tracked_copy,
                    frame_bgr,
                    now_dt,
                    camera_name,
                    allow_capture,
                    run_id,
                    extract_reid,
                    match_identity,
                ) = item
                if run_id != self._active_run_id:
                    continue
                try:
                    self.observe_frame(
                        camera_id=_cam_id,
                        tracked_persons=tracked_copy,
                        frame_bgr=frame_bgr,
                        now_dt=now_dt,
                        camera_name=camera_name,
                        allow_detection_capture=allow_capture,
                        run_id=run_id,
                        extract_reid=extract_reid,
                        match_identity=match_identity,
                    )
                except Exception:
                    logger.exception("Async OSNet Re-ID failed for camera %s", _cam_id)
                    self.invalidate_camera(_cam_id)

    def enqueue_observe_frame(
        self,
        camera_id: int,
        tracked_persons: list[TrackedPerson],
        frame_bgr: np.ndarray,
        now_dt: datetime,
        camera_name: str = "",
        allow_detection_capture: bool = False,
        run_id: int | None = None,
        extract_reid: bool = True,
        match_identity: bool = True,
    ) -> None:
        """Coalescing non-blocking queue keeping at most one pending frame per camera."""
        if not tracked_persons or frame_bgr is None or frame_bgr.size == 0:
            self.apply_live_identities(camera_id, tracked_persons, run_id=run_id)
            return
        self.start_async_worker()
        cloned = [replace(p) for p in tracked_persons]
        with self._async_lock:
            self._async_pending[int(camera_id)] = (
                int(camera_id),
                cloned,
                frame_bgr.copy(),
                now_dt,
                camera_name,
                allow_detection_capture,
                run_id,
                extract_reid,
                match_identity,
            )
            self._async_event.set()
        self.apply_live_identities(camera_id, tracked_persons, run_id=run_id)

    def apply_live_identities(
        self,
        camera_id: int,
        tracked_persons: list[TrackedPerson],
        run_id: int | None = None,
    ) -> None:
        """Populate cached Re-ID labels, scores, and live progress onto tracked persons in O(N)."""
        eff_run = run_id if run_id is not None else self._active_run_id
        with self._lock:
            for p in tracked_persons:
                tid = int(p.track_id)
                mapped = self._track_person_map.get((camera_id, tid))
                if mapped:
                    pid, label, sim, _ = mapped
                    if eff_run and self.session_labels is not None:
                        label = self.session_labels.label(eff_run, pid, label)
                    p.identity_label = label
                    p.identity_score = float(sim) if sim else None
                elif not p.identity_label:
                    p.identity_label = "Unknown"
                    p.identity_score = None
                live_status = self._identity_status.get((camera_id, tid))
                if live_status:
                    if not (mapped and live_status.startswith(("Detecting", "Person Detected"))):
                        p.activity_message = live_status
                elif mapped is None:
                    p.activity_message = "Detecting Person"

    def update_config(
        self,
        ai_config: AIConfig | None = None,
        snapshot_config: SnapshotConfig | None = None,
    ) -> None:
        with self._lock:
            if ai_config is not None:
                self.ai_config = ai_config
            if snapshot_config is not None:
                self.snapshot_config = snapshot_config

    def reset_runtime_caches(self, run_id: int | None = None) -> None:
        """Clear ephemeral per-run buffers without touching persistent person DB history."""
        with self._async_lock:
            self._async_pending.clear()
        with self._lock:
            self._recent_frames.clear()
            self.verified_samples.clear()
            if self.cross_camera is not None:
                if run_id is not None and hasattr(self.cross_camera, "begin_session"):
                    self.cross_camera.begin_session(run_id)
                else:
                    with self.cross_camera.lock:
                        self.cross_camera.windows.clear()
                        self.cross_camera.history.clear()
                        self.cross_camera.last_frame.clear()
            self._visible.clear()
            self._gallery.clear()
            self._session_person_map.clear()
            self._track_person_map.clear()
            self._detect_states.clear()
            self._pending_retries.clear()
            self._active_run_id = run_id
            if run_id is not None:
                self._session_min_person_id = max(
                    (int(p["person_id"]) for p in self.person_db.list_persons(include_embeddings=False)),
                    default=0,
                )
            else:
                self._session_min_person_id = 0
            self._learned_profiles.clear()
            self._identity_status.clear()

    def set_identity_status(self, camera_id: int, track_id: int, status: str) -> None:
        with self._lock:
            self._identity_status[(int(camera_id), int(track_id))] = status

    def identity_status(self, camera_id: int, track_id: int) -> str | None:
        with self._lock:
            return self._identity_status.get((int(camera_id), int(track_id)))

    def _learn_observation(self, pid: int, embedding: list[float] | None,
                           features: dict[str, Any], camera_id: int, track_id: int,
                           quality: float) -> None:
        """Add a deduplicated, quality-approved observation to the live profile."""
        if not embedding or quality < 0.35:
            return
        with self._lock:
            profile = self._learned_profiles.setdefault(pid, {"embeddings": [], "features": features,
                                                               "cameras": set(), "tracks": set()})
            if any(_cosine_similarity(embedding, old) > 0.995 for old in profile["embeddings"]):
                return
            if len(profile["embeddings"]) < 12:
                profile["embeddings"].append(list(embedding))
            profile["cameras"].add(int(camera_id))
            profile["tracks"].add((int(camera_id), int(track_id)))

    def invalidate_camera(self, camera_id: int) -> None:
        """Discard stale track evidence if a camera's identity pass failed."""
        with self._lock:
            self.verified_samples.pop(camera_id, None)
            self._recent_frames.pop(camera_id, None)
            self._visible.pop(camera_id, None)
            for cache in (self._track_person_map, self._detect_states, self._pending_retries):
                for key in list(cache):
                    if key[0] == camera_id:
                        cache.pop(key)
            if self.cross_camera is not None:
                self.cross_camera.clear_camera(camera_id)

    def get_person_label_for_session(self, session_id: int) -> dict[str, Any] | None:
        with self._lock:
            mapped = self._session_person_map.get(session_id)
        if not mapped:
            return None
        pid, label = mapped
        person = self.person_db.get_person(pid)
        if person:
            return person
        return {"person_id": pid, "person_label": label}

    def get_person_for_track(self, camera_id: int, track_id: int) -> dict[str, Any] | None:
        """Return currently resolved permanent identity info (label, similarity) for a live track."""
        with self._lock:
            mapped = self._track_person_map.get((camera_id, track_id))
            dst = self._detect_states.get((camera_id, track_id))
        if mapped:
            pid, label, sim, _ = mapped
            return {"person_id": pid, "person_label": label, "similarity": sim}
        if self.cross_camera is None and dst and dst.last_verification:
            return {"person_id": None, "person_label": dst.last_verification, "similarity": dst.last_similarity}
        return None

    def get_live_track_identity(
        self,
        camera_id: int,
        track_id: int,
        tracked_person: TrackedPerson | None = None,
    ) -> dict[str, Any]:
        """Thread-safe snapshot of permanent identity and matching state for UI monitoring."""
        with self._lock:
            mapped = self._track_person_map.get((camera_id, track_id))
            dst = self._detect_states.get((camera_id, track_id))
            verified_entry = self.verified_samples.get(camera_id, {}).get(track_id) if self.cross_camera else None
            snap_path = dst.last_snapshot_path if dst else None

        if self.cross_camera is not None:
            if verified_entry is not None:
                v_pid, v_score, _ = verified_entry
                if v_pid is not None:
                    num = self._session_person_label_num(self._active_run_id, v_pid)
                    return {
                        "person_id": int(v_pid),
                        "person_label": f"Person {num}",
                        "matching_status": "Matched",
                        "similarity": float(v_score) if v_score is not None else None,
                        "snapshot_path": snap_path,
                    }
                collected, required = self.cross_camera.get_track_matching_progress(camera_id, track_id)
                if v_score is not None and float(v_score) >= 0.45:
                    return {
                        "person_id": None,
                        "person_label": "Unknown",
                        "matching_status": "Low Confidence",
                        "similarity": float(v_score),
                        "snapshot_path": snap_path,
                    }
                if collected < required:
                    return {
                        "person_id": None,
                        "person_label": "Unknown",
                        "matching_status": "Matching...",
                        "similarity": None,
                        "snapshot_path": snap_path,
                    }
                return {
                    "person_id": None,
                    "person_label": "Unknown",
                    "matching_status": "Unknown",
                    "similarity": None,
                    "snapshot_path": snap_path,
                }
            if mapped:
                pid, label, sim, _ = mapped
                return {
                    "person_id": int(pid),
                    "person_label": label,
                    "matching_status": "Matched",
                    "similarity": float(sim) if sim and sim > 0.0 else None,
                    "snapshot_path": snap_path,
                }
            collected, required = self.cross_camera.get_track_matching_progress(camera_id, track_id)
            return {
                "person_id": None,
                "person_label": "Unknown",
                "matching_status": "Matching..." if collected < required or tracked_person is not None else "Unknown",
                "similarity": None,
                "snapshot_path": snap_path,
            }

        if mapped:
            pid, label, sim, _ = mapped
            is_new_reg = dst is not None and dst.last_verification == "NEW_PERSON_REGISTERED"
            eff_sim = None if is_new_reg else (float(sim) if sim and sim > 0.0 else None)
            return {
                "person_id": int(pid),
                "person_label": label,
                "matching_status": "Matched",
                "similarity": eff_sim,
                "snapshot_path": snap_path,
            }
        if dst is not None:
            if dst.last_verification == "UNCERTAIN":
                if dst.last_similarity >= 0.45:
                    return {
                        "person_id": None,
                        "person_label": "Unknown",
                        "matching_status": "Low Confidence",
                        "similarity": float(dst.last_similarity),
                        "snapshot_path": snap_path,
                    }
                return {
                    "person_id": None,
                    "person_label": "Unknown",
                    "matching_status": "Unknown",
                    "similarity": None,
                    "snapshot_path": snap_path,
                }
            if not dst.initial_snapped:
                return {
                    "person_id": None,
                    "person_label": "Unknown",
                    "matching_status": "Matching...",
                    "similarity": None,
                    "snapshot_path": snap_path,
                }
        return {
            "person_id": None,
            "person_label": "Unknown",
            "matching_status": "Matching..." if tracked_person is not None else "Unknown",
            "similarity": None,
            "snapshot_path": snap_path,
        }

    def observe_frame(
        self,
        camera_id: int,
        tracked_persons: list[TrackedPerson],
        frame_bgr: np.ndarray,
        now_dt: datetime,
        camera_name: str = "",
        allow_detection_capture: bool = False,
        run_id: int | None = None,
        extract_reid: bool = True,
        match_identity: bool = True,
    ) -> None:
        """Record recent candidates, run retry QC upgrades, and auto-snap/recheck detected persons."""
        if not extract_reid:
            for person in tracked_persons:
                person.identity_label = "Unknown"
                person.identity_score = None
                person.activity_message = f"Track {person.track_id} | Re-ID disabled"
            return

        if not match_identity:
            for person in tracked_persons:
                person.identity_label = "Unknown"
                person.identity_score = None
                person.activity_message = f"Track {person.track_id} | Matching disabled"
            return

        if self.cross_camera is not None:
            self.cross_camera.outside_ids = getattr(self, "outside_ids", {2})
            answers = self.cross_camera.process(self, camera_id, tracked_persons, frame_bgr, now_dt, run_id)
            with self._lock:
                self.verified_samples[camera_id] = answers
                for key in list(self._track_person_map):
                    if key[0] == camera_id:
                        del self._track_person_map[key]
                for person in tracked_persons:
                    tid = person.track_id
                    pid, score, _ = answers[tid]
                    options = self.cross_camera.options
                    person.identity_label = f"Person {pid}" if pid else (options.unknown if options else "Unknown")
                    person.identity_score = score
                    if pid:
                        self._track_person_map[camera_id, tid] = (
                            pid, person.identity_label, score or 0., time.monotonic())
        now_m = time.monotonic()
        track_meta: dict[int, tuple[tuple[float, float, float, float], float, list[tuple[float, float, float]] | None]] = {
            int(p.track_id): (tuple(p.bbox), float(p.confidence), p.keypoints)
            for p in tracked_persons
        }

        expired: list[tuple[tuple[int, int], _PendingRetry]] = []
        upgrades: list[tuple[tuple[int, int], _PendingRetry, tuple[tuple[float, float, float, float], float, list[tuple[float, float, float]] | None], SnapshotQualityAssessment]] = []
        detect_tasks: list[tuple[TrackedPerson, bool]] = []
        min_det_frames = max(5 if self.cross_camera else 1, int(getattr(self.ai_config, "detect_snap_min_frames", 4)))
        recheck_sec = max(1.0, float(getattr(self.ai_config, "recheck_interval_seconds", 3.0)))

        with self._lock:
            self._visible[camera_id] = set(track_meta)
            buf = self._recent_frames.get(camera_id)
            if buf is None:
                buf = deque(maxlen=6)
                self._recent_frames[camera_id] = buf
            while buf and (now_m - buf[0][0]) > 2.5:
                buf.popleft()
            buf.append((now_m, now_dt, frame_bgr, track_meta))

            # Prune stale track mappings older than 2 minutes & detection states > 15s
            stale_tracks = [k for k, v in self._track_person_map.items() if (now_m - v[3]) > 120.0]
            for k in stale_tracks:
                self._track_person_map.pop(k, None)
            stale_det = [k for k, v in self._detect_states.items() if (now_m - v.last_seen_mono) > 15.0]
            for k in stale_det:
                self._detect_states.pop(k, None)

            for key, pending in list(self._pending_retries.items()):
                if key[0] != camera_id:
                    continue
                if now_m >= pending.expires_at:
                    expired.append((key, pending))
                    self._pending_retries.pop(key, None)
                    continue
                meta = track_meta.get(pending.track_id)
                if meta is None:
                    continue
                assessment = evaluate_snapshot_quality(
                    frame_bgr=frame_bgr,
                    bbox=meta[0],
                    confidence=meta[1],
                    min_blur_variance=self.snapshot_config.min_blur_variance,
                    keypoints=meta[2],
                )
                if (not assessment.is_blurry) and (
                    pending.was_blurry or assessment.quality_score > pending.best_quality + 0.05
                ):
                    upgrades.append((key, pending, meta, assessment))

            if allow_detection_capture and frame_bgr is not None and frame_bgr.size > 0:
                for p in tracked_persons:
                    dkey = (camera_id, int(p.track_id))
                    if self.cross_camera is None and dkey not in self._identity_status and dkey not in self._track_person_map:
                        self._identity_status[dkey] = "Detecting Person"
                    bw = p.bbox[2] - p.bbox[0]
                    bh = p.bbox[3] - p.bbox[1]
                    if bw < 20.0 or bh < 50.0:
                        continue
                    dkey = (camera_id, int(p.track_id))
                    dst = self._detect_states.get(dkey)
                    if dst is None:
                        dst = _DetectTrackState(last_seen_mono=now_m)
                        self._detect_states[dkey] = dst
                    dst.frames_seen += 1
                    dst.last_seen_mono = now_m

                    in_doorway_transition = p.crossing_state in (
                        CrossingState.ENTERING_DOORWAY,
                        CrossingState.EXITING_DOORWAY,
                    )
                    if not dst.initial_snapped:
                        if dst.frames_seen >= min_det_frames and not in_doorway_transition:
                            detect_tasks.append((p, False))
                    elif (now_m - dst.last_recheck_mono) >= recheck_sec and not in_doorway_transition:
                        dst.last_recheck_mono = now_m
                        detect_tasks.append((p, True))

        # Apply retry quality upgrades outside frame-buffer lock
        for key, pending, meta, assessment in upgrades:
            self._apply_retry_upgrade(key, pending, frame_bgr, meta, assessment, now_dt)

        # Execute live detection snap / person_db storage / periodic recheck
        for person, is_recheck in detect_tasks:
            dkey = (camera_id, int(person.track_id))
            if self.cross_camera is None and not is_recheck and dkey not in self._track_person_map:
                self.set_identity_status(camera_id, int(person.track_id), "Capturing Appearance")
            self._process_detection_and_recheck(
                camera_id=camera_id,
                camera_name=camera_name or f"Camera {camera_id}",
                person=person,
                frame_bgr=frame_bgr,
                now_dt=now_dt,
                now_m=now_m,
                is_recheck=is_recheck,
                run_id=run_id,
            )

        # Populate live movement descriptions and record chronological stage transitions
        eff_cam_name = camera_name or f"Camera {camera_id}"
        activity_records: list[tuple[int | None, str, int, str, str, str]] = []
        with self._lock:
            for p in tracked_persons:
                tid = int(p.track_id)
                mapped = self._track_person_map.get((camera_id, tid))
                pid = mapped[0] if mapped else None
                label = mapped[1] if mapped else "UNCERTAIN"
                act_status = p.activity_status or (
                    ActivityStatus.PERSON_DETECTED.value if camera_id in getattr(self, "outside_ids", {2}) else ActivityStatus.OUTSIDE_VAULT.value
                )
                loc_status = p.location_status or LocationStatus.OUTSIDE.value
                msg = format_activity_message(label, act_status, camera_id)
                p.activity_status = act_status
                p.location_status = loc_status
                p.activity_message = msg
                dst = self._detect_states.get((camera_id, tid))
                if self.cross_camera is None:
                    if pid is not None:
                        p.identity_label = label
                        if mapped and mapped[2] and not (dst is not None and dst.last_verification == "NEW_PERSON_REGISTERED"):
                            p.identity_score = float(mapped[2])
                    elif not p.identity_label:
                        p.identity_label = "Unknown"
                        p.identity_score = None
                live_status = self._identity_status.get((camera_id, tid))
                if live_status and not (pid is not None and live_status.startswith(("Detecting", "Person Detected"))):
                    if "UNCERTAIN" in str(msg) and "UNCERTAIN" not in live_status:
                        p.activity_message = f"{msg} | {live_status}"
                    else:
                        p.activity_message = live_status

                if pid is not None or act_status == ActivityStatus.PENDING_VERIFICATION.value:
                    prev_act = dst.last_activity_status if dst is not None else ""
                    prev_pid = dst.last_activity_pid if dst is not None else None
                    if prev_act != act_status or prev_pid != pid:
                        if dst is None:
                            dst = _DetectTrackState(last_seen_mono=now_m)
                            self._detect_states[(camera_id, tid)] = dst
                        dst.last_activity_status = act_status
                        dst.last_activity_pid = pid
                        activity_records.append((pid, label, tid, loc_status, act_status, msg))

        for pid, label, tid, loc_status, act_status, msg in activity_records:
            self.person_db.record_activity(
                run_id=run_id,
                person_id=pid,
                person_label=label,
                camera_id=camera_id,
                camera_name=eff_cam_name,
                track_id=tid,
                timestamp=now_dt,
                location_status=loc_status,
                activity_status=act_status,
                description=msg,
                update_location=False,
            )

        # Emit image quality warnings for retries that expired still blurry
        for _, pending in expired:
            if pending.was_blurry and not pending.is_synthetic_flat and self.alert_manager is not None:
                self.alert_manager.emit_alert(
                    category=AlertCategory.PROCESSING_FAILURE,
                    severity=AlertSeverity.WARNING,
                    title="Snapshot Quality Warning",
                    message=(
                        f"Usable sharp full-body snapshot unavailable for Event #{pending.event_id} "
                        f"({pending.camera_name} track {pending.track_id}) within retry window."
                    ),
                    camera_id=pending.camera_id,
                    event_id=pending.event_id,
                    session_id=pending.session_id,
                    track_id=pending.track_id,
                    dedup_key=f"snap_qc_warn_{pending.event_id}",
                    dedup_window_sec=30.0,
                    timestamp=now_dt,
                    run_id=pending.run_id,
                )

    def _collect_track_candidates(
        self,
        camera_id: int,
        track_id: int,
        fallback_frame: np.ndarray | None,
        fallback_bbox: tuple[float, float, float, float] | None,
        fallback_conf: float,
        fallback_ts: datetime,
        fallback_kps: list[tuple[float, float, float]] | None,
    ) -> list[FrameCandidate]:
        candidates: list[FrameCandidate] = []
        with self._lock:
            buf = list(self._recent_frames.get(camera_id, ()))
        for _, ts, frm, meta in buf:
            item = meta.get(track_id)
            if item is not None:
                candidates.append(
                    FrameCandidate(
                        frame=frm,
                        bbox=item[0],
                        confidence=item[1],
                        timestamp=ts,
                        keypoints=item[2],
                    )
                )
        if fallback_frame is not None and fallback_bbox is not None:
            candidates.append(
                FrameCandidate(
                    frame=fallback_frame,
                    bbox=fallback_bbox,
                    confidence=fallback_conf,
                    timestamp=fallback_ts,
                    keypoints=fallback_kps,
                )
            )
        return candidates

    def _extract_features_and_embedding(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
        seg_override: SegmentationResult | None = None,
    ) -> tuple[SegmentationResult, dict[str, Any], list[float] | None]:
        seg = (
            seg_override
            if (seg_override is not None and seg_override.segmented)
            else self.segmentation_engine.segment_person(frame_bgr, bbox)
        )
        features = extract_appearance_features(seg.raw_crop_bgr, mask_crop=seg.mask_crop)
        emb_input = seg.isolated_crop_bgr if seg.segmented else seg.raw_crop_bgr
        emb_mask = seg.mask_crop if seg.segmented else None
        emb_list: list[float] | None = None
        try:
            if isinstance(self.encoder, Encoder):
                encoded = self.encoder(emb_input, mask=emb_mask)
                if encoded is None and seg.segmented:
                    encoded = self.encoder(seg.raw_crop_bgr)
            else:
                encoded = self.encoder(emb_input)
                if encoded is None and seg.segmented:
                    encoded = self.encoder(seg.raw_crop_bgr)
            if encoded is not None and len(encoded) >= 1 and encoded[0] is not None:
                deep = np.asarray(encoded[0], dtype=np.float32).ravel()
                if deep.size > 0 and np.linalg.norm(deep) > 1e-8:
                    emb_list = [float(x) for x in deep.tolist()]
        except Exception:
            logger.exception("OSNet embedding extraction failed")
        return seg, features, emb_list

    def confirm_crossing_activity(self, event, pid, label, session):
        if session:
            with self._lock:
                self._session_person_map[session.id] = pid, label
        entering = event.event_type == EventType.VAULT_ENTRY
        status = ActivityStatus.ENTERED_VAULT if entering else ActivityStatus.EXITED_VAULT
        self.person_db.record_activity(
            run_id=event.run_id,
            person_id=pid, person_label=label, camera_id=event.camera_id, camera_name=event.camera_name,
            track_id=event.track_id, timestamp=event.timestamp,
            location_status=LocationStatus.INSIDE.value if entering else LocationStatus.OUTSIDE.value,
            activity_status=status.value, description=format_activity_message(label, status.value, event.camera_id),
            update_location=True,
        )

    def active_identities(self, sessions):
        with self._lock:
            if self.cross_camera is not None:
                return {s.id: s.permanent_person_id for s in sessions if s.permanent_person_id}
            return {s.id: self._session_person_map[s.id][0] for s in sessions
                    if s.id in self._session_person_map}

    def _remember(self, pid, camera, track, embedding):
        if not embedding:
            return
        with self._lock:
            gallery = self._gallery.setdefault(pid, {})
            samples = gallery.setdefault((camera, track), deque(maxlen=5))
            if not any(_cosine_similarity(embedding, e) > .995 for e in samples):
                samples.append(embedding)
            if len(gallery) > 4:
                del gallery[next(iter(gallery))]

    def _score_candidate(
        self,
        emb_list: list[float],
        features: dict[str, Any],
        person: dict[str, Any],
    ) -> float:
        p_embs = person.get("osnet_embeddings") or []
        if not p_embs:
            return 0.0
        # Adapted from Surendirakrishna/reidentification's top_k_tracks strategy.
        with self._lock:
            tracks = [list(samples) for samples in self._gallery.get(person["person_id"], {}).values()]
            learned = list((self._learned_profiles.get(person["person_id"]) or {}).get("embeddings") or [])
        if not tracks and learned:
            tracks = [learned]
        scores = [np.mean(sorted((_cosine_similarity(emb_list, e) for e in samples),
                                 reverse=True)[:3]) for samples in tracks or [p_embs]]
        deep_sim = float(np.mean(sorted(scores, reverse=True)[:3]))
        p_feat = person.get("appearance_features") or {}
        attr_sim = compute_attribute_similarity(features, p_feat) if p_feat else deep_sim
        body_sim = _body_similarity(features, p_feat) if p_feat else 0.5
        # Configurable initial engineering weights: OSNet 65%, appearance 25%, body 10%.
        weights = np.asarray([
            float(self.ai_config.reid_weight),
            float(self.ai_config.appearance_weight),
            float(self.ai_config.body_weight),
        ], dtype=np.float32)
        weights = weights / max(float(weights.sum()), 1e-8)
        combined = float(weights[0]) * deep_sim + float(weights[1]) * attr_sim + float(weights[2]) * body_sim
        if p_feat and _has_distinct_colour_conflict(features, p_feat):
            combined *= 0.85
        return float(max(0.0, min(1.0, combined)))

    def _resolve_identity(
        self,
        emb_list: list[float] | None,
        features: dict[str, Any],
        camera_id: int,
        track_id: int,
        session_id: int | None,
        event_type: EventType | None = None,
    ) -> tuple[int | None, str, str, float, str]:
        """Match against registered permanent people without ever forcing a dubious identity."""
        persons = self.person_db.list_persons(include_embeddings=True)
        if self._active_run_id is not None and self._session_min_person_id > 0:
            persons = [p for p in persons if int(p["person_id"]) > self._session_min_person_id]
        with self._lock:
            occupied = {v[0] for (cam, tid), v in self._track_person_map.items()
                        if cam == camera_id and tid != track_id and tid in self._visible.get(cam, ())}
        persons = [p for p in persons if p["person_id"] not in occupied]
        # An exit is a constrained association: never match against people already outside,
        # and never let a stale camera-track continuity hint override this state.
        if event_type == EventType.VAULT_EXIT:
            persons = [p for p in persons if str(p.get("vault_status", "")).upper() == "INSIDE"]

        # Continuity hints from active vault session or active per-camera tracker ID
        continuity_pid: int | None = None
        with self._lock:
            if session_id is not None and session_id in self._session_person_map:
                continuity_pid = self._session_person_map[session_id][0]
            elif (camera_id, track_id) in self._track_person_map:
                continuity_pid = self._track_person_map[(camera_id, track_id)][0]

        if event_type == EventType.VAULT_EXIT:
            continuity_pid = None
            if not persons or not emb_list:
                return None, "UNCERTAIN", "UNCERTAIN", 0.0, "OUTSIDE"

        if emb_list is None:
            # Flat/small/unusable crop for OSNet -> never invent matches across distinct visits
            if continuity_pid is not None:
                matched = next((p for p in persons if p["person_id"] == continuity_pid), None)
                if matched:
                    p_feat = matched.get("appearance_features") or {}
                    attr_sim = compute_attribute_similarity(features, p_feat) if p_feat else 0.75
                    if not (p_feat and _has_distinct_colour_conflict(features, p_feat)):
                        return (
                            matched["person_id"],
                            matched["person_label"],
                            "MATCHED_EXISTING",
                            round(attr_sim, 4),
                            matched.get("vault_status", "OUTSIDE"),
                        )
            return None, "UNCERTAIN", "UNCERTAIN", 0.0, "OUTSIDE"

        if not persons:
            return None, "", "NEW_PERSON_REGISTERED", 1.0, "OUTSIDE"

        scored: list[tuple[float, dict[str, Any]]] = []
        for p in persons:
            s = self._score_candidate(emb_list, features, p)
            scored.append((s, p))
        scored.sort(key=lambda item: item[0], reverse=True)

        best_score, best_person = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0

        # Continuity boost validation: confirm existing session/track unless appearance strongly contradicts
        if continuity_pid is not None:
            cont_item = next(((s, p) for s, p in scored if p["person_id"] == continuity_pid), None)
            if cont_item is not None:
                c_score, c_person = cont_item
                if (event_type != EventType.VAULT_EXIT or str(c_person.get("vault_status", "")).upper() == "INSIDE") and c_score >= 0.55 and not _has_distinct_colour_conflict(features, c_person.get("appearance_features") or {}):
                    return (
                        c_person["person_id"],
                        c_person["person_label"],
                        "MATCHED_EXISTING",
                        round(c_score, 4),
                        c_person.get("vault_status", "OUTSIDE"),
                    )

        match_thresh = float(self.ai_config.reid_match_threshold)
        uncertain_thresh = float(self.ai_config.reid_uncertain_threshold)
        margin_thresh = float(self.ai_config.reid_margin_threshold)

        if best_score >= match_thresh:
            if len(scored) > 1 and (best_score - second_score) < margin_thresh:
                return (
                    None,
                    "UNCERTAIN",
                    "UNCERTAIN",
                    round(best_score, 4),
                    "OUTSIDE",
                )
            return (
                best_person["person_id"],
                best_person["person_label"],
                "MATCHED_EXISTING",
                round(best_score, 4),
                best_person.get("vault_status", "OUTSIDE"),
            )

        if best_score >= uncertain_thresh or event_type == EventType.VAULT_EXIT:
            return (
                None,
                "UNCERTAIN",
                "UNCERTAIN",
                round(best_score, 4),
                "OUTSIDE",
            )

        return None, "", "NEW_PERSON_REGISTERED", round(1.0 - best_score, 4), "OUTSIDE"

    def process_confirmed_event(
        self,
        event: EventOut,
        raw_frame: np.ndarray | None,
        bbox: tuple[float, float, float, float] | None,
        keypoints: list[tuple[float, float, float]] | None = None,
        session: SessionOut | None = None,
        run_id: int | None = None,
        seg_result: SegmentationResult | None = None,
        eligible_exit_ids: set[int] | None = None,
        paired_entry_time: datetime | None = None,
    ) -> ReIDOutcome | None:
        """Run full Snapshot QC -> Segmentation -> Appearance -> OSNet Re-ID for a confirmed crossing."""
        if event.event_type not in CONFIRMED_REID_EVENTS:
            return None
        with self._lock:
            if event.id in self._processed_events:
                return None
            self._processed_events.add(event.id)

        if raw_frame is None or bbox is None:
            return None

        det_conf = float(getattr(event, "detection_confidence", 1.0))
        candidates = self._collect_track_candidates(
            camera_id=event.camera_id,
            track_id=event.track_id,
            fallback_frame=raw_frame,
            fallback_bbox=bbox,
            fallback_conf=det_conf,
            fallback_ts=event.timestamp,
            fallback_kps=keypoints,
        )
        best_cand, assessment = select_best_frame_candidate(
            candidates,
            min_blur_variance=self.snapshot_config.min_blur_variance,
        )
        chosen_frame = best_cand.frame if best_cand is not None else raw_frame
        chosen_bbox = best_cand.bbox if best_cand is not None else bbox
        if assessment is None:
            assessment = evaluate_snapshot_quality(
                chosen_frame,
                chosen_bbox,
                confidence=det_conf,
                min_blur_variance=self.snapshot_config.min_blur_variance,
                keypoints=keypoints,
            )

        seg_override = seg_result if (seg_result is not None and chosen_frame is raw_frame) else None
        seg, features, emb_list = self._extract_features_and_embedding(
            chosen_frame, chosen_bbox, seg_override=seg_override
        )
        best_frame_copy = chosen_frame if best_cand is not None and best_cand.frame is not raw_frame else None
        iso_to_save = seg.isolated_rgba if seg.isolated_rgba is not None else seg.isolated_crop_bgr
        assets = self.snapshot_manager.save_identity_assets(
            event_id=event.id,
            timestamp=event.timestamp,
            isolated_image=iso_to_save,
            mask_crop=seg.mask_crop,
            best_frame=best_frame_copy,
        )
        effective_snap = event.snapshot_path or assets["best_snapshot_path"]

        session_id = session.id if session is not None else event.session_id
        pid, label, verif_status, sim, prev_status, emb_list = self._multi_frame_resolve(
            emb_list=emb_list,
            features=features,
            candidates=candidates,
            chosen_frame=chosen_frame,
            camera_id=event.camera_id,
            track_id=event.track_id,
            session_id=session_id,
            event_type=event.event_type,
        )

        is_vault_entry = event.event_type == EventType.VAULT_ENTRY
        is_vault_exit = event.event_type == EventType.VAULT_EXIT
        if is_vault_exit and eligible_exit_ids is not None and pid not in eligible_exit_ids:
            pid, label, verif_status = None, "UNCERTAIN", "UNCERTAIN"
        if is_vault_entry:
            updated_status = "INSIDE"
        elif is_vault_exit:
            updated_status = "OUTSIDE"
        else:
            updated_status = prev_status or "OUTSIDE"

        if verif_status == "NEW_PERSON_REGISTERED":
            created = self.person_db.register_new_person(
                timestamp=event.timestamp,
                vault_status=updated_status,
                quality_score=assessment.quality_score,
                original_snapshot_path=event.snapshot_path or effective_snap,
                best_snapshot_path=effective_snap,
                mask_path=assets["mask_path"],
                isolated_image_path=assets["isolated_image_path"],
                embedding=emb_list,
                appearance_features=features,
                is_vault_entry=is_vault_entry,
                is_vault_exit=is_vault_exit,
            )
            pid = int(created["person_id"])
            label = str(created["person_label"])
            sim = 1.0
        elif verif_status == "MATCHED_EXISTING" and pid is not None:
            self.person_db.update_person_observation(
                person_id=pid,
                timestamp=event.timestamp,
                updated_vault_status=updated_status,
                similarity=sim,
                quality_score=assessment.quality_score,
                snapshot_path=effective_snap,
                mask_path=assets["mask_path"],
                isolated_image_path=assets["isolated_image_path"],
                embedding=emb_list,
                appearance_features=features,
                is_vault_entry=is_vault_entry,
                is_vault_exit=is_vault_exit,
                # A recognized exit without a matching entry has no known duration.
                exit_dwell_seconds=(
                    max(0., (event.timestamp - paired_entry_time).total_seconds()) if paired_entry_time
                    else (0. if self.cross_camera is not None else None)
                ),
            )
        else:
            updated_status = "UNCERTAIN"
            with self._lock:
                self._track_person_map.pop((event.camera_id, event.track_id), None)

        is_vault_entry = event.event_type == EventType.VAULT_ENTRY
        is_vault_exit = event.event_type == EventType.VAULT_EXIT
        confirmed_act = (
            ActivityStatus.ENTERED_VAULT.value
            if is_vault_entry
            else (
                ActivityStatus.EXITED_VAULT.value
                if is_vault_exit
                else (
                    ActivityStatus.ENTERING_VAULT.value
                    if event.event_type == EventType.OUTSIDE_ENTRY
                    else (
                        ActivityStatus.OUTSIDE_VAULT.value
                        if event.event_type == EventType.OUTSIDE_EXIT
                        else ActivityStatus.NEAR_ENTRANCE.value
                    )
                )
            )
        )
        confirmed_loc = (
            LocationStatus.INSIDE.value
            if is_vault_entry
            else (LocationStatus.OUTSIDE.value if (is_vault_exit or updated_status == "OUTSIDE") else LocationStatus.UNKNOWN.value)
        )
        eff_label = label if pid is not None else "UNCERTAIN"
        act_msg = format_activity_message(eff_label, confirmed_act, event.camera_id)

        if pid is not None:
            self._remember(pid, event.camera_id, event.track_id, emb_list)
            now_m = time.monotonic()
            with self._lock:
                self._track_person_map[(event.camera_id, event.track_id)] = (pid, label, round(float(sim), 4), now_m)
                dst = self._detect_states.get((event.camera_id, event.track_id))
                if dst is not None:
                    dst.initial_snapped = True
                    dst.report_logged = True
                    dst.last_recheck_mono = now_m
                    dst.last_similarity = float(sim)
                    dst.last_verification = label
                    dst.last_activity_status = confirmed_act
                    dst.last_activity_pid = pid
                if session_id is not None:
                    self._session_person_map[session_id] = (pid, label)

        self.person_db.record_activity(
            run_id=run_id or event.run_id,
            person_id=pid,
            person_label=eff_label,
            camera_id=event.camera_id,
            camera_name=event.camera_name,
            track_id=event.track_id,
            timestamp=event.timestamp,
            location_status=confirmed_loc,
            activity_status=confirmed_act if pid is not None else ActivityStatus.PENDING_VERIFICATION.value,
            description=act_msg,
            update_location=(is_vault_entry or is_vault_exit),
        )

        report = self.person_db.create_identity_report(
            event_id=event.id,
            run_id=run_id if run_id is not None else event.run_id,
            timestamp=event.timestamp,
            camera_id=event.camera_id,
            camera_name=event.camera_name,
            event_type=event.event_type.value,
            permanent_person_id=pid,
            person_label=label,
            track_id=event.track_id,
            snapshot_path=effective_snap,
            mask_path=assets["mask_path"],
            isolated_image_path=assets["isolated_image_path"],
            segmentation_status=seg.status,
            appearance_similarity=sim,
            identity_verification_status=verif_status,
            previous_vault_status=prev_status,
            updated_vault_status=updated_status,
            quality_score=assessment.quality_score,
            quality_warning=assessment.warning,
            appearance_summary=str(features.get("summary", "")),
            appearance_features=features,
        )

        if effective_snap or assets["isolated_image_path"]:
            self.person_db.record_observation(
                run_id=run_id or event.run_id,
                person_id=pid,
                camera_id=event.camera_id,
                camera_name=event.camera_name,
                track_id=event.track_id,
                timestamp=event.timestamp,
                original_snapshot=event.snapshot_path or effective_snap,
                segmented_image=assets["isolated_image_path"],
                segmentation_mask=assets["mask_path"],
                bbox=chosen_bbox,
                embedding=emb_list,
                appearance_attributes=features,
                quality_score=assessment.quality_score,
                similarity_score=sim,
                verification_status=verif_status,
            )

        # Schedule short retry window if the captured frame was blurry or clipped (except synthetic flat frames)
        if self.cross_camera is None and (assessment.is_blurry or not assessment.is_full_body) and not assessment.is_synthetic_flat:
            retry_window = max(0.2, float(self.snapshot_config.retry_window_seconds))
            now_m = time.monotonic()
            with self._lock:
                self._pending_retries[(event.camera_id, event.track_id)] = _PendingRetry(
                    event_id=event.id,
                    camera_id=event.camera_id,
                    camera_name=event.camera_name,
                    event_type=event.event_type,
                    track_id=event.track_id,
                    session_id=session_id,
                    run_id=run_id if run_id is not None else event.run_id,
                    created_monotonic=now_m,
                    expires_at=now_m + retry_window,
                    best_quality=assessment.quality_score,
                    was_blurry=assessment.is_blurry,
                    is_synthetic_flat=assessment.is_synthetic_flat,
                    permanent_person_id=pid,
                    person_label=label,
                    previous_vault_status=prev_status,
                    updated_vault_status=updated_status,
                )

        return ReIDOutcome(
            permanent_person_id=pid,
            person_label=label,
            verification_status=verif_status,
            similarity=sim,
            previous_vault_status=prev_status,
            updated_vault_status=updated_status,
            segmentation_status=seg.status,
            snapshot_path=effective_snap,
            mask_path=assets["mask_path"],
            isolated_image_path=assets["isolated_image_path"],
            quality_score=assessment.quality_score,
            quality_warning=assessment.warning,
            appearance_features=features,
            report=report,
        )

    def _multi_frame_resolve(
        self,
        emb_list: list[float] | None,
        features: dict[str, Any],
        candidates: list[FrameCandidate],
        chosen_frame: np.ndarray,
        camera_id: int,
        track_id: int,
        session_id: int | None,
        event_type: EventType | None = None,
    ) -> tuple[int | None, str, str, float, str, list[float] | None]:
        """Resolve using primary frame first, then aggregate extra buffered frames if uncertain."""
        if self.cross_camera is not None:
            match = self.get_person_for_track(camera_id, track_id)
            pid = match["person_id"] if match else None
            person = self.person_db.get_person(pid) if pid else None
            if person:
                return (pid, person["person_label"], "MATCHED_EXISTING", match["similarity"],
                        person["current_status"], emb_list)
            return None, "Unknown", "UNCERTAIN", 0., "UNKNOWN", emb_list
        pid, label, verif, sim, prev = self._resolve_identity(
            emb_list=emb_list,
            features=features,
            camera_id=camera_id,
            track_id=track_id,
            session_id=session_id,
            event_type=event_type,
        )
        if verif != "UNCERTAIN" or emb_list is None or len(candidates) <= 1:
            return pid, label, verif, sim, prev, emb_list

        embs = [np.asarray(emb_list, dtype=np.float32)]
        votes = []
        extras = [c for c in candidates if c.frame is not chosen_frame][-2:]
        for cand in extras:
            _, attrs, ex_emb = self._extract_features_and_embedding(cand.frame, cand.bbox)
            if ex_emb is not None:
                embs.append(np.asarray(ex_emb, dtype=np.float32))
                if event_type == EventType.VAULT_EXIT:
                    vote = self._resolve_identity(ex_emb, attrs, camera_id, track_id, session_id, event_type)
                    votes.append((*vote, ex_emb))
        if len(votes) == 2 and votes[0][0] is not None and votes[0][0] == votes[1][0]:
            return max(votes, key=lambda v: v[3])
        if len(embs) <= 1:
            return pid, label, verif, sim, prev, emb_list

        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
        norm = float(np.linalg.norm(mean_emb))
        if norm < 1e-8:
            return pid, label, verif, sim, prev, emb_list
        fused = [float(x) for x in (mean_emb / norm).tolist()]
        pid2, label2, verif2, sim2, prev2 = self._resolve_identity(
            emb_list=fused,
            features=features,
            camera_id=camera_id,
            track_id=track_id,
            session_id=session_id,
            event_type=event_type,
        )
        return pid2, label2, verif2, sim2, prev2, fused

    def record_uncertain_crossing(
        self,
        camera_id: int,
        camera_name: str,
        track_id: int,
        timestamp: datetime,
        reason: str = "",
        run_id: int | None = None,
    ) -> None:
        """Record an unconfirmed / partial movement transition as PENDING_VERIFICATION."""
        with self._lock:
            mapped = self._track_person_map.get((camera_id, int(track_id)))
            dst = self._detect_states.get((camera_id, int(track_id)))
            if dst is not None:
                dst.last_activity_status = ActivityStatus.PENDING_VERIFICATION.value
        pid = mapped[0] if mapped else None
        label = mapped[1] if mapped else "UNCERTAIN"
        msg = format_activity_message(label, ActivityStatus.PENDING_VERIFICATION.value, camera_id)
        if reason:
            msg = f"{msg} ({reason})"
        self.person_db.record_activity(
            run_id=run_id,
            person_id=pid,
            person_label=label,
            camera_id=camera_id,
            camera_name=camera_name or f"Camera {camera_id}",
            track_id=int(track_id),
            timestamp=timestamp,
            location_status=LocationStatus.UNKNOWN.value,
            activity_status=ActivityStatus.PENDING_VERIFICATION.value,
            description=msg,
            update_location=False,
        )

    def compare_observations(self, obs_id_a: int, obs_id_b: int) -> dict[str, Any] | None:
        """Compare two persisted person_observations snapshots with configured Re-ID thresholds."""
        return self.person_db.compare_observations_by_id(
            observation_id_a=obs_id_a,
            observation_id_b=obs_id_b,
            match_threshold=float(self.ai_config.reid_match_threshold),
            uncertain_threshold=float(self.ai_config.reid_uncertain_threshold),
        )

    def _apply_retry_upgrade(
        self,
        key: tuple[int, int],
        pending: _PendingRetry,
        frame_bgr: np.ndarray,
        meta: tuple[tuple[float, float, float, float], float, list[tuple[float, float, float]] | None],
        assessment: SnapshotQualityAssessment,
        now_dt: datetime,
    ) -> None:
        bbox, _, _ = meta
        seg, features, emb_list = self._extract_features_and_embedding(frame_bgr, bbox)
        iso_to_save = seg.isolated_rgba if seg.isolated_rgba is not None else seg.isolated_crop_bgr
        assets = self.snapshot_manager.save_identity_assets(
            event_id=pending.event_id,
            timestamp=now_dt,
            isolated_image=iso_to_save,
            mask_crop=seg.mask_crop,
            best_frame=frame_bgr,
            suffix="_retry",
        )
        new_snap = assets["best_snapshot_path"] or ""

        pid = pending.permanent_person_id
        label = pending.person_label
        sim: float | None = None
        verif_status: str | None = None
        updated_status = pending.updated_vault_status

        # If previously unknown/uncertain due to blur, re-attempt identity resolution with sharp frame
        # A later image can improve exit media but cannot close a visit independently.
        if pid is None and emb_list is not None and pending.event_type != EventType.VAULT_EXIT:
            resolved_pid, resolved_label, resolved_status, resolved_sim, prev_status = self._resolve_identity(
                emb_list=emb_list,
                features=features,
                camera_id=pending.camera_id,
                track_id=pending.track_id,
                session_id=pending.session_id,
            )
            is_entry = pending.event_type == EventType.VAULT_ENTRY
            is_exit = pending.event_type == EventType.VAULT_EXIT
            next_status = "INSIDE" if is_entry else ("OUTSIDE" if is_exit else prev_status)
            if resolved_status == "NEW_PERSON_REGISTERED":
                created = self.person_db.register_new_person(
                    timestamp=now_dt,
                    vault_status=next_status,
                    quality_score=assessment.quality_score,
                    original_snapshot_path=new_snap,
                    best_snapshot_path=new_snap,
                    mask_path=assets["mask_path"],
                    isolated_image_path=assets["isolated_image_path"],
                    embedding=emb_list,
                    appearance_features=features,
                    is_vault_entry=is_entry,
                    is_vault_exit=is_exit,
                )
                pid = int(created["person_id"])
                label = str(created["person_label"])
                sim = 1.0
                verif_status = "NEW_PERSON_REGISTERED"
                updated_status = next_status
            elif resolved_status == "MATCHED_EXISTING" and resolved_pid is not None:
                pid = resolved_pid
                label = resolved_label
                sim = resolved_sim
                verif_status = "MATCHED_EXISTING"
                updated_status = next_status
                self.person_db.update_person_observation(
                    person_id=pid,
                    timestamp=now_dt,
                    updated_vault_status=next_status,
                    similarity=resolved_sim,
                    quality_score=assessment.quality_score,
                    snapshot_path=new_snap,
                    mask_path=assets["mask_path"],
                    isolated_image_path=assets["isolated_image_path"],
                    embedding=emb_list,
                    appearance_features=features,
                    is_vault_entry=is_entry,
                    is_vault_exit=is_exit,
                )
        elif pid is not None:
            self.person_db.update_person_observation(
                person_id=pid,
                timestamp=now_dt,
                updated_vault_status=updated_status,
                similarity=1.0,
                quality_score=assessment.quality_score,
                snapshot_path=new_snap,
                mask_path=assets["mask_path"],
                isolated_image_path=assets["isolated_image_path"],
                embedding=emb_list,
                appearance_features=features,
            )

        if pid is not None:
            with self._lock:
                self._track_person_map[(pending.camera_id, pending.track_id)] = (
                    pid,
                    label,
                    round(float(sim if sim is not None else 1.0), 4),
                    time.monotonic(),
                )
                if pending.session_id is not None:
                    self._session_person_map[pending.session_id] = (pid, label)

        self.person_db.upgrade_report_media(
            event_id=pending.event_id,
            snapshot_path=new_snap,
            mask_path=assets["mask_path"],
            isolated_image_path=assets["isolated_image_path"],
            segmentation_status=seg.status,
            quality_score=assessment.quality_score,
            quality_warning=assessment.warning,
            appearance_summary=str(features.get("summary", "")),
            appearance_features=features,
            permanent_person_id=pid,
            person_label=label,
            similarity=sim,
            verification_status=verif_status,
            updated_vault_status=updated_status,
        )

        with self._lock:
            curr = self._pending_retries.get(key)
            if curr is not None and curr.event_id == pending.event_id:
                curr.best_quality = assessment.quality_score
                curr.was_blurry = assessment.is_blurry
                curr.permanent_person_id = pid
                curr.person_label = label
                curr.updated_vault_status = updated_status
                if not assessment.is_blurry and assessment.is_full_body:
                    self._pending_retries.pop(key, None)

    def register_detected_person(
        self,
        camera_id: int,
        camera_name: str,
        track_id: int,
        bbox: tuple[float, float, float, float] | None,
        frame_bgr: np.ndarray | None,
        timestamp: datetime,
        confidence: float = 1.0,
        crossing_state: CrossingState = CrossingState.INSIDE,
        session: SessionOut | None = None,
        run_id: int | None = None,
    ) -> ReIDOutcome | None:
        """Immediately capture a detection snapshot, store in Person DB, and bind to session/track."""
        if self.cross_camera is not None:
            match = self.get_person_for_track(camera_id, track_id)
            if match and session:
                with self._lock:
                    self._session_person_map[session.id] = match["person_id"], match["person_label"]
            return None
        if frame_bgr is None or bbox is None:
            return None
        person = TrackedPerson(
            camera_id=camera_id,
            track_id=track_id,
            bbox=tuple(bbox),
            confidence=confidence,
            crossing_state=crossing_state,
        )
        return self._process_detection_and_recheck(
            camera_id=camera_id,
            camera_name=camera_name,
            person=person,
            frame_bgr=frame_bgr,
            now_dt=timestamp,
            now_m=time.monotonic(),
            is_recheck=False,
            session=session,
            run_id=run_id,
            force_capture=True,
        )

    def _process_detection_and_recheck(
        self,
        camera_id: int,
        camera_name: str,
        person: TrackedPerson,
        frame_bgr: np.ndarray,
        now_dt: datetime,
        now_m: float,
        is_recheck: bool = False,
        session: SessionOut | None = None,
        run_id: int | None = None,
        force_capture: bool = False,
    ) -> ReIDOutcome | None:
        """Capture detection snapshot, segment & extract OSNet/appearance, store or recheck in Person DB."""
        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 1, int(round(person.bbox[0]))))
        y1 = max(0, min(h - 1, int(round(person.bbox[1]))))
        x2 = max(x1 + 1, min(w, int(round(person.bbox[2]))))
        y2 = max(y1 + 1, min(h, int(round(person.bbox[3]))))
        raw_crop = frame_bgr[y1:y2, x1:x2]
        if raw_crop.size == 0 or float(raw_crop.std()) < 4.0:
            return None

        assessment = evaluate_snapshot_quality(
            frame_bgr,
            person.bbox,
            confidence=person.confidence,
            min_blur_variance=self.snapshot_config.min_blur_variance,
            keypoints=person.keypoints,
        )
        min_det_frames = max(5 if self.cross_camera else 1, int(getattr(self.ai_config, "detect_snap_min_frames", 4)))
        with self._lock:
            dst = self._detect_states.get((camera_id, int(person.track_id)))
            frames_seen = dst.frames_seen if dst is not None else min_det_frames
        if not force_capture and not is_recheck and assessment.is_blurry and frames_seen < (min_det_frames + 2):
            return None

        # Reuse this frame's segmented crop. Re-running YOLO on the full scene here
        # can select a different person and delays the next doorway observation.
        if self.cross_camera is not None:
            evidence = self.verified_samples.get(camera_id, {}).get(person.track_id)
            sample = evidence[2] if evidence else None
            if sample is None or sample.captured != now_dt:
                return None
            features = sample.attributes
            emb_list = sample.encoded[0].tolist()
            mask_crop = sample.mask
            iso_to_save = np.dstack((sample.image, mask_crop))
            seg_status = "SEGMENTED"
        else:
            self.set_identity_status(camera_id, int(person.track_id), "Extracting Features")
            seg, features, emb_list = self._extract_features_and_embedding(frame_bgr, person.bbox)
            iso_to_save = seg.isolated_rgba if seg.isolated_rgba is not None else seg.isolated_crop_bgr
            mask_crop = seg.mask_crop
            seg_status = seg.status
        if emb_list is None:
            self.set_identity_status(camera_id, int(person.track_id), "Identification Failed")
            return None

        if self.cross_camera is None and (camera_id, int(person.track_id)) not in self._track_person_map:
            self.set_identity_status(camera_id, int(person.track_id), "Identifying Person")

        session_id = session.id if session is not None else None
        candidates = self._collect_track_candidates(
            camera_id=camera_id,
            track_id=int(person.track_id),
            fallback_frame=frame_bgr,
            fallback_bbox=person.bbox,
            fallback_conf=person.confidence,
            fallback_ts=now_dt,
            fallback_kps=person.keypoints,
        )
        pid, label, verif_status, sim, prev_status, emb_list = self._multi_frame_resolve(
            emb_list=emb_list,
            features=features,
            candidates=candidates,
            chosen_frame=frame_bgr,
            camera_id=camera_id,
            track_id=int(person.track_id),
            session_id=session_id,
        )

        # Avoid premature UNKNOWN report during first couple stabilization frames
        if (
            not force_capture
            and not is_recheck
            and verif_status == "UNCERTAIN"
            and frames_seen < (min_det_frames + 2)
        ):
            return None

        ts_slug = now_dt.strftime("%H%M%S_%f")[:-3]
        assets = self.snapshot_manager.save_identity_assets(
            event_id=0,
            timestamp=now_dt,
            isolated_image=iso_to_save,
            mask_crop=mask_crop,
            best_frame=frame_bgr,
            prefix=f"det_c{camera_id}_t{person.track_id}_{ts_slug}",
        )
        det_snap_path = assets["best_snapshot_path"]
        default_status = "INSIDE" if (session is not None or (camera_id not in getattr(self, "outside_ids", {2}) and person.crossing_state == CrossingState.INSIDE)) else "OUTSIDE"
        updated_status = default_status

        if verif_status == "NEW_PERSON_REGISTERED":
            if self.cross_camera is None and (camera_id, int(person.track_id)) not in self._track_person_map:
                self.set_identity_status(camera_id, int(person.track_id), "Identifying Person")
            created = self.person_db.register_new_person(
                timestamp=now_dt,
                vault_status=default_status,
                quality_score=assessment.quality_score,
                original_snapshot_path=det_snap_path,
                best_snapshot_path=det_snap_path,
                mask_path=assets["mask_path"],
                isolated_image_path=assets["isolated_image_path"],
                embedding=emb_list,
                appearance_features=features,
                is_vault_entry=False,
                is_vault_exit=False,
            )
            pid = int(created["person_id"])
            label = str(created["person_label"])
            sim = 1.0
            prev_status = default_status
            updated_status = default_status
        elif verif_status == "MATCHED_EXISTING" and pid is not None:
            if self.cross_camera is None and (camera_id, int(person.track_id)) not in self._track_person_map:
                self.set_identity_status(camera_id, int(person.track_id), "Identifying Person")
            updated_status = "INSIDE" if session is not None else (prev_status or default_status)
            emb_to_store = None if (is_recheck and sim >= 0.96) else emb_list
            self.person_db.update_person_observation(
                person_id=pid,
                timestamp=now_dt,
                updated_vault_status=updated_status,
                similarity=sim,
                quality_score=assessment.quality_score,
                snapshot_path=det_snap_path,
                mask_path=assets["mask_path"],
                isolated_image_path=assets["isolated_image_path"],
                embedding=emb_to_store,
                appearance_features=features,
                is_vault_entry=False,
                is_vault_exit=False,
            )
        else:
            updated_status = "PENDING VERIFICATION"

        resolved_after_unknown = False
        with self._lock:
            dkey = (camera_id, int(person.track_id))
            dst = self._detect_states.get(dkey)
            if dst is None:
                dst = _DetectTrackState(frames_seen=frames_seen, last_seen_mono=now_m)
                self._detect_states[dkey] = dst
            prev_verif = dst.last_verification
            dst.initial_snapped = True
            dst.last_recheck_mono = now_m
            dst.last_similarity = float(sim)
            dst.last_verification = verif_status
            if det_snap_path:
                dst.last_snapshot_path = det_snap_path
            resolved_after_unknown = bool(
                prev_verif == "UNCERTAIN" and pid is not None and verif_status == "MATCHED_EXISTING"
            )
            if pid is not None:
                self._track_person_map[dkey] = (pid, label, round(float(sim), 4), now_m)
                self._remember(pid, camera_id, person.track_id, emb_list)
                self._learn_observation(pid, emb_list, features, camera_id, person.track_id, assessment.quality_score)
                disp_num = self._session_person_label_num(run_id, pid)
                self._identity_status[dkey] = f"Person {disp_num} Identified"
                if session_id is not None:
                    self._session_person_map[session_id] = (pid, label)
            else:
                self._identity_status[dkey] = "UNCERTAIN | Unknown Person"
            should_log_report = (not dst.report_logged) or resolved_after_unknown
            if should_log_report:
                dst.report_logged = True

        self.person_db.record_observation(
            run_id=run_id,
            person_id=pid,
            camera_id=camera_id,
            camera_name=camera_name,
            track_id=int(person.track_id),
            timestamp=now_dt,
            original_snapshot=det_snap_path,
            segmented_image=assets["isolated_image_path"],
            segmentation_mask=assets["mask_path"],
            bbox=person.bbox,
            embedding=emb_list,
            appearance_attributes=features,
            quality_score=assessment.quality_score,
            similarity_score=sim,
            verification_status=verif_status,
        )

        report = None
        if should_log_report:
            report = self.person_db.create_identity_report(
                event_id=0,
                run_id=run_id,
                timestamp=now_dt,
                camera_id=camera_id,
                camera_name=camera_name,
                event_type="PERSON DETECTED",
                permanent_person_id=pid,
                person_label=label,
                track_id=int(person.track_id),
                snapshot_path=det_snap_path,
                mask_path=assets["mask_path"],
                isolated_image_path=assets["isolated_image_path"],
                segmentation_status=seg_status,
                appearance_similarity=sim,
                identity_verification_status=verif_status,
                previous_vault_status=prev_status,
                updated_vault_status=updated_status,
                quality_score=assessment.quality_score,
                quality_warning=assessment.warning,
                appearance_summary=str(features.get("summary", "")),
                appearance_features=features,
            )

        return ReIDOutcome(
            permanent_person_id=pid,
            person_label=label,
            verification_status=verif_status,
            similarity=sim,
            previous_vault_status=prev_status,
            updated_vault_status=updated_status,
            segmentation_status=seg_status,
            snapshot_path=det_snap_path,
            mask_path=assets["mask_path"],
            isolated_image_path=assets["isolated_image_path"],
            quality_score=assessment.quality_score,
            quality_warning=assessment.warning,
            appearance_features=features,
            report=report,
        )
