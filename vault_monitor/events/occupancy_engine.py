"""Session Manager & Occupancy Engine — multi-person vault sessions, duration tracking, and incomplete detection."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any, Callable

from vault_monitor.config import AlertThresholds
from vault_monitor.database.manager import DatabaseManager
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.models.schemas import (
    AlertCategory,
    AlertSeverity,
    CrossingState,
    EventType,
    SessionOut,
    SessionStatus,
    TrackedPerson,
)

logger = logging.getLogger(__name__)


class OccupancyMonitoringEngine:
    """Manages per-person monitoring sessions inside the vault and live outside/inside occupancy."""

    def __init__(
        self,
        db: DatabaseManager,
        alert_manager: AlertManager,
        thresholds: AlertThresholds | None = None,
        require_manual_session: bool = False,
    ) -> None:
        self.db = db
        self.alert_manager = alert_manager
        self.thresholds = thresholds or AlertThresholds()
        self._require_manual_session = require_manual_session
        self.is_enabled_fn: Callable[[], bool] | None = None
        self.rule_engine: Any = None
        self._lock = threading.RLock()

        self._active_run_id: int | None = None
        self._display_run_id: int | None = None

        # Live visual tracks per camera
        self._counts = {}
        self._live_tracks: dict[int, list[TrackedPerson]] = {1: [], 2: []}
        self._cam2_track_last_seen: dict[tuple[int, int], float] = {}
        self._approaching_vault_count: int = 0
        self._has_polygon = {}

        self._last_arrival_info: dict[str, Any] | None = None
        self._last_outside_entry_info: dict[str, Any] | None = None
        self._last_outside_exit_info: dict[str, Any] | None = None
        self._last_entry_info: dict[str, Any] | None = None
        self._last_exit_info: dict[str, Any] | None = None
        self._recent_cam1_candidates: list[dict[str, Any]] = []
        self._startup_recovery: dict[str, Any] = {}

        if not self._require_manual_session:
            self._restore_from_db()

    def set_active_run(self, run_id: int | None) -> None:
        """Start tracking a brand-new isolated monitoring run from 0 (never merges prior runs)."""
        with self._lock:
            self._counts.clear()
            self._active_run_id = run_id
            if run_id is not None:
                self._display_run_id = run_id
                self._live_tracks = {1: [], 2: []}
                self._cam2_track_last_seen.clear()
                self._approaching_vault_count = 0
                self._last_arrival_info = None
                self._last_outside_entry_info = None
                self._last_outside_exit_info = None
                self._last_entry_info = None
                self._last_exit_info = None
                self._recent_cam1_candidates.clear()

    def stop_active_run(self) -> None:
        """Stop recording events; keep stopped run summary visible until next Start Session."""
        with self._lock:
            self._counts.clear()
            self._active_run_id = None
            self._live_tracks = {1: [], 2: []}
            self._cam2_track_last_seen.clear()
            self._approaching_vault_count = 0

    def get_run_state(self) -> tuple[int | None, int | None]:
        with self._lock:
            return self._active_run_id, self._display_run_id

    def _restore_from_db(self) -> None:
        recovery = self.db.recover_on_startup()
        self._startup_recovery = recovery
        recent_events = self.db.list_events(limit=60)
        for ev in recent_events:
            if ev.event_type in (EventType.OUTSIDE_ARRIVAL, EventType.ENTRY_ATTEMPT) and self._last_arrival_info is None:
                self._last_arrival_info = {
                    "timestamp": ev.timestamp,
                    "snapshot_path": ev.snapshot_path,
                    "track_id": ev.track_id,
                    "event_id": ev.id,
                }
            if ev.event_type == EventType.OUTSIDE_ENTRY and self._last_outside_entry_info is None:
                self._last_outside_entry_info = {
                    "timestamp": ev.timestamp,
                    "snapshot_path": ev.snapshot_path,
                    "track_id": ev.track_id,
                    "event_id": ev.id,
                }
            if ev.event_type == EventType.OUTSIDE_EXIT and self._last_outside_exit_info is None:
                self._last_outside_exit_info = {
                    "timestamp": ev.timestamp,
                    "snapshot_path": ev.snapshot_path,
                    "track_id": ev.track_id,
                    "event_id": ev.id,
                }
            if ev.event_type == EventType.VAULT_ENTRY and self._last_entry_info is None:
                self._last_entry_info = {
                    "timestamp": ev.timestamp,
                    "snapshot_path": ev.snapshot_path,
                    "track_id": ev.track_id,
                    "event_id": ev.id,
                }
            if ev.event_type == EventType.VAULT_EXIT and self._last_exit_info is None:
                self._last_exit_info = {
                    "timestamp": ev.timestamp,
                    "snapshot_path": ev.snapshot_path,
                    "track_id": ev.track_id,
                    "event_id": ev.id,
                }

        if recovery["recovered_active_sessions"] > 0 or recovery["stale_sessions_flagged"] > 0:
            self.alert_manager.emit_alert(
                category=AlertCategory.INCOMPLETE_SESSION,
                severity=AlertSeverity.WARNING,
                title="Active Sessions Recovered on Startup",
                message=(
                    f"Preserved {recovery['recovered_active_sessions']} active vault session(s); "
                    f"flagged {recovery['stale_sessions_flagged']} stale session(s) as INCOMPLETE."
                ),
            )

    def update_thresholds(self, thresholds: AlertThresholds) -> None:
        with self._lock:
            self.thresholds = thresholds

    def update_live_tracks(
        self,
        camera_id: int,
        tracked: list[TrackedPerson],
        now_mono: float | None = None,
        has_polygon: bool = False,
        detection_count: int | None = None,
    ) -> None:
        with self._lock:
            self._counts[camera_id] = len(tracked) if detection_count is None else detection_count
        if self.is_enabled_fn is not None and not self.is_enabled_fn():
            return
        now_m = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            self._live_tracks[camera_id] = list(tracked)
            self._has_polygon[camera_id] = has_polygon
            if camera_id in getattr(self, "outside_ids", {1}):
                self._approaching_vault_count = sum(
                    1
                    for cid in tuple(getattr(self, "outside_ids", {1}))
                    for p in self._live_tracks.get(cid, [])
                    if p.crossing_state
                    in (
                        CrossingState.APPROACHING,
                        CrossingState.APPROACHING_ENTRY,
                        CrossingState.ENTERING_POLYGON,
                        CrossingState.ENTERING_DOORWAY,
                        CrossingState.INSIDE_ZONE,
                        CrossingState.EVENT_REGISTERED,
                    )
                )
            elif camera_id in getattr(self, "vault_ids", {2}):
                for p in tracked:
                    self._cam2_track_last_seen[camera_id, p.track_id] = now_m
                # Keep dictionary bounded
                if len(self._cam2_track_last_seen) > 1000:
                    cutoff = now_m - 600.0
                    self._cam2_track_last_seen = {
                        k: v for k, v in self._cam2_track_last_seen.items() if v >= cutoff
                    }

    def register_outside_arrival(
        self,
        timestamp: datetime,
        event_id: int,
        track_id: int,
        snapshot_path: str | None = None,
    ) -> None:
        with self._lock:
            self._last_arrival_info = {
                "timestamp": timestamp,
                "snapshot_path": snapshot_path,
                "track_id": track_id,
                "event_id": event_id,
            }
            self._record_cam1_candidate("ENTRY", timestamp, track_id, snapshot_path)

    def register_outside_line_event(
        self,
        event_type: EventType,
        timestamp: datetime,
        event_id: int,
        track_id: int,
        snapshot_path: str | None = None,
    ) -> None:
        payload = {
            "timestamp": timestamp,
            "snapshot_path": snapshot_path,
            "track_id": track_id,
            "event_id": event_id,
        }
        with self._lock:
            if event_type == EventType.OUTSIDE_ENTRY:
                self._last_outside_entry_info = payload
                self._record_cam1_candidate("ENTRY", timestamp, track_id, snapshot_path)
            elif event_type == EventType.OUTSIDE_EXIT:
                self._last_outside_exit_info = payload
                self._record_cam1_candidate("EXIT", timestamp, track_id, snapshot_path)

    def _record_cam1_candidate(
        self,
        direction: str,
        timestamp: datetime,
        track_id: int,
        snapshot_path: str | None,
    ) -> None:
        self._recent_cam1_candidates.append(
            {
                "direction": direction,
                "timestamp": timestamp,
                "track_id": track_id,
                "snapshot_path": snapshot_path,
                "consumed": False,
            }
        )
        if len(self._recent_cam1_candidates) > 40:
            self._recent_cam1_candidates = self._recent_cam1_candidates[-30:]

    def match_cross_camera_candidate(
        self,
        direction: str,
        event_time: datetime,
        window_sec: float = 15.0,
    ) -> dict[str, Any] | None:
        """Correlate Cam 2 traversal with recent Cam 1 doorway candidate by time & direction (never by ID)."""
        with self._lock:
            for cand in reversed(self._recent_cam1_candidates):
                if cand["consumed"] or cand["direction"] != direction:
                    continue
                if abs((event_time - cand["timestamp"]).total_seconds()) <= window_sec:
                    cand["consumed"] = True
                    return dict(cand)
        return None

    def register_vault_entry(
        self,
        camera_id: int,
        track_id: int,
        entry_time: datetime,
        entry_event_id: int,
        snapshot_path: str | None = None,
        run_id: int | None = None,
        outside_candidate: dict | None = None,
    ) -> SessionOut:
        with self._lock:
            eff_run_id = run_id if run_id is not None else self._active_run_id
            cam1_match = outside_candidate if outside_candidate is not None else self.match_cross_camera_candidate("ENTRY", entry_time)
            session = self.db.create_session(
                camera_id=camera_id,
                track_id=track_id,
                entry_time=entry_time,
                entry_event_id=entry_event_id,
                entry_snapshot_path=snapshot_path,
                outside_arrival_time=cam1_match["timestamp"] if cam1_match else None,
                outside_snapshot_path=cam1_match["snapshot_path"] if cam1_match else None,
                run_id=eff_run_id,
            )
            self._cam2_track_last_seen[camera_id, track_id] = time.monotonic()
            self._last_entry_info = {
                "timestamp": entry_time,
                "snapshot_path": snapshot_path,
                "track_id": track_id,
                "event_id": entry_event_id,
            }
            return session

    def register_vault_exit(
        self,
        camera_id: int,
        track_id: int,
        exit_time: datetime,
        exit_event_id: int,
        snapshot_path: str | None = None,
        run_id: int | None = None,
        identity_session: int | None = None,
    ) -> SessionOut | None:
        with self._lock:
            eff_run_id = run_id if run_id is not None else self._active_run_id
            active_sessions = self.db.get_active_sessions(run_id=eff_run_id)
            matches = [session for session in active_sessions
                       if (session.id == identity_session if identity_session is not None
                           else session.camera_id == camera_id and session.track_id == track_id)]
            target = matches[0] if len(matches) == 1 else None
            if target is None:
                self.alert_manager.emit_alert(
                    category=AlertCategory.INCOMPLETE_SESSION,
                    severity=AlertSeverity.WARNING,
                    title="Exit Line Crossed Without Matching Entry Session",
                    message=(
                        f"Camera {camera_id} detected VAULT EXIT (track {track_id}), "
                        "but no matching open INSIDE session existed."
                    ),
                    camera_id=camera_id,
                    event_id=exit_event_id,
                    track_id=track_id,
                    timestamp=exit_time,
                )
                if self.rule_engine is not None and self.rule_engine.settings.unknown_exit_enabled:
                    self.rule_engine.record_policy_event(
                        "Unusual Entry / Exit",
                        f"Camera {camera_id} detected VAULT EXIT (track {track_id}) without a matching active INSIDE visit.",
                        severity=AlertSeverity.WARNING,
                        run_id=eff_run_id,
                        camera_id=camera_id,
                        track_id=track_id,
                        evidence_path=snapshot_path,
                        detection_time=exit_time,
                        dedup_key=f"unmatched_exit_{exit_event_id}",
                        dedup_window_sec=5.0,
                    )
                return None

            completed = self.db.complete_session(
                session_id=target.id,
                exit_time=exit_time,
                exit_event_id=exit_event_id,
                exit_snapshot_path=snapshot_path,
            )
            self._last_exit_info = {
                "timestamp": exit_time,
                "snapshot_path": snapshot_path,
                "track_id": track_id,
                "event_id": exit_event_id,
            }
            return completed

    def check_periodic_rules(self, now_dt: datetime | None = None, now_mono: float | None = None) -> None:
        """Check Camera 2 session interruptions (mark INCOMPLETE without dropping count) and extended stay."""
        now_dt = now_dt or datetime.utcnow()
        now_m = now_mono if now_mono is not None else time.monotonic()

        with self._lock:
            if self._require_manual_session and self._active_run_id is None:
                return
            active = self.db.get_active_sessions(run_id=self._active_run_id)
            ext_limit = self.thresholds.extended_stay_seconds
            interruption_limit = max(1.0, float(self.thresholds.tracking_interruption_seconds))
            visible_cam2 = {(cid, p.track_id) for cid in tuple(getattr(self, "vault_ids", {2}))
                            for p in self._live_tracks.get(cid, [])}

            for sess in active:
                stay = (now_dt - sess.entry_time).total_seconds()
                if stay >= ext_limit and not self.db.is_session_extended_alerted(sess.id):
                    self.db.mark_session_extended_alerted(sess.id)
                    self.alert_manager.emit_alert(
                        category=AlertCategory.EXTENDED_STAY,
                        severity=AlertSeverity.WARNING,
                        title="Extended Stay Inside Vault",
                        message=(
                            f"Session #{sess.id} (track {sess.track_id}) has remained inside vault "
                            f"for {int(stay)}s (limit {ext_limit}s)."
                        ),
                        camera_id=sess.camera_id,
                        session_id=sess.id,
                        track_id=sess.track_id,
                        dedup_key=f"ext_stay_{sess.id}",
                        dedup_window_sec=60.0,
                        timestamp=now_dt,
                    )

                # If a person with an INSIDE session disappears from Camera 2 view without crossing EXIT LINE,
                # flag the session as INCOMPLETE rather than silently assuming an exit.
                if sess.status == SessionStatus.INSIDE.value and (sess.camera_id, sess.track_id) not in visible_cam2:
                    last_seen = self._cam2_track_last_seen.get((sess.camera_id, sess.track_id))
                    if last_seen is not None and (now_m - last_seen) >= interruption_limit:
                        self.db.flag_session_incomplete(
                            sess.id,
                            reason=f"Track {sess.track_id} disappeared > {interruption_limit:.1f}s without crossing EXIT LINE",
                            status=SessionStatus.INCOMPLETE.value,
                        )
                        self.alert_manager.emit_alert(
                            category=AlertCategory.INCOMPLETE_SESSION,
                            severity=AlertSeverity.WARNING,
                            title="Incomplete Tracking Session Flagged",
                            message=(
                                f"Session #{sess.id} (track {sess.track_id}) lost Camera {sess.camera_id} tracking without "
                                "crossing EXIT LINE. Marked INCOMPLETE (count preserved until reconciled)."
                            ),
                            camera_id=sess.camera_id,
                            session_id=sess.id,
                            track_id=sess.track_id,
                            dedup_key=f"incomp_sess_{sess.id}",
                            dedup_window_sec=30.0,
                            timestamp=now_dt,
                        )

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            if self._require_manual_session and self._display_run_id is None:
                return {
                    "outside_room_occupancy": 0,
                    "approaching_vault_count": 0,
                    "vault_occupancy": 0,
                    "people_currently_inside": 0,
                    "unresolved_visits": 0,
                    "vault_visual_count": 0,
                    "outside_arrivals_today": 0,
                    "outside_entries_today": 0,
                    "outside_exits_today": 0,
                    "vault_entries_today": 0,
                    "vault_exits_today": 0,
                    "active_sessions": [],
                    "latest_arrival": None,
                    "latest_outside_entry": None,
                    "latest_outside_exit": None,
                    "latest_entry": None,
                    "latest_exit": None,
                    "last_entry_timestamp": None,
                    "last_exit_timestamp": None,
                    "outside_track_ids": [],
                    "vault_track_ids": [],
                    "pending_entries_count": 0,
                    "pending_exits_count": 0,
                    "pending_events_count": 0,
                    "live_tracks_details": [],
                    "startup_recovery": self._startup_recovery,
                    "session_running": False,
                    "active_run_id": None,
                    "display_run_id": None,
                    "display_run": None,
                    "camera_counts": {},
                }

            eff_run_id = self._display_run_id
            active_sessions = self.db.get_active_sessions(run_id=eff_run_id)
            session_by_tid = {(s.camera_id, s.track_id): s for s in active_sessions}
            cam1_tracks = [p for cid in tuple(getattr(self, "outside_ids", {1})) for p in self._live_tracks.get(cid, [])]
            cam2_tracks = [p for cid in tuple(getattr(self, "vault_ids", {2})) for p in self._live_tracks.get(cid, [])]
            cam1_zone_tracks = [
                p for p in cam1_tracks
                if (p.room_visible if p.room_visible is not None else
                    not self._has_polygon.get(p.camera_id) or p.crossing_state in (
                        CrossingState.OUTSIDE, CrossingState.APPROACHING_ENTRY,
                        CrossingState.EXIT_CONFIRMED, CrossingState.EVENT_REGISTERED,
                        CrossingState.INSIDE_ZONE, CrossingState.APPROACHING,
                        CrossingState.ENTERING_POLYGON, CrossingState.FULL_BODY_INSIDE))
            ]
            cam2_inside_states = {
                CrossingState.INSIDE,
                CrossingState.APPROACHING_EXIT,
                CrossingState.EXITING_DOORWAY,
                CrossingState.INSIDE_ZONE,
                CrossingState.FULL_BODY_INSIDE,
                CrossingState.EVENT_REGISTERED,
            }
            cam2_zone_tracks = (
                [
                    p
                    for p in cam2_tracks
                    if (p.room_visible if p.room_visible is not None else
                        not self._has_polygon.get(p.camera_id) or p.crossing_state in cam2_inside_states)
                ]
            )
            pending_entries = [
                p
                for p in (cam1_tracks + cam2_tracks)
                if p.crossing_state in (CrossingState.ENTERING_DOORWAY, CrossingState.ENTERING_POLYGON)
            ]
            pending_exits = [
                p
                for p in (cam1_tracks + cam2_tracks)
                if p.crossing_state in (CrossingState.EXITING_DOORWAY, CrossingState.EXIT_ENTERING_POLYGON)
            ]
            all_live_tracks: list[TrackedPerson] = []
            for cid in sorted(self._live_tracks.keys()):
                if cid in getattr(self, "outside_ids", {1}) or cid in getattr(self, "vault_ids", {2}):
                    all_live_tracks.extend(self._live_tracks.get(cid, []))
            live_details: list[dict[str, Any]] = []
            for p in all_live_tracks:
                sess = session_by_tid.get((p.camera_id, p.track_id))
                live_details.append(
                    {
                        "camera_id": p.camera_id,
                        "track_id": p.track_id,
                        "state": p.crossing_state.value,
                        "inside_seconds": round(sess.duration_seconds, 1) if sess else 0.0,
                        "entry_time": sess.entry_time.strftime("%H:%M:%S") if sess else "—",
                        "session_id": sess.id if sess else None,
                    }
                )
            today_counts = self.db.get_today_event_counts(run_id=eff_run_id)
            display_run = self.db.get_monitoring_run(eff_run_id) if eff_run_id is not None else None
            live_recording = (self._active_run_id is not None) if (self._require_manual_session or eff_run_id is not None) else True
            obs_ids: set[str] = {
                f"P{s.permanent_person_id}" if s.permanent_person_id else f"T{s.track_id}"
                for s in active_sessions
            }
            if live_recording:
                for p in all_live_tracks:
                    obs_ids.add(p.identity_label if getattr(p, "identity_label", "") and not str(p.identity_label).startswith("Unknown") else f"C{p.camera_id}T{p.track_id}")
            if display_run is not None:
                total_observed = max(display_run.total_people_observed, len(obs_ids))
            else:
                total_observed = len(obs_ids)
            return {
                "outside_room_occupancy": len(cam1_zone_tracks) if live_recording else 0,
                "approaching_vault_count": self._approaching_vault_count if live_recording else 0,
                "vault_occupancy": len(active_sessions),
                "people_currently_inside": len(active_sessions),
                "unresolved_visits": sum(s.status != SessionStatus.INSIDE.value for s in active_sessions),
                "vault_visual_count": len(cam2_zone_tracks) if live_recording else 0,
                "total_people_observed": total_observed,
                "occupancy_verification_status": (
                    display_run.occupancy_verification_status if display_run is not None else "Not Started"
                ),
                "outside_arrivals_today": today_counts["outside_arrivals_today"],
                "outside_entries_today": today_counts["outside_entries_today"],
                "outside_exits_today": today_counts["outside_exits_today"],
                "vault_entries_today": today_counts["vault_entries_today"],
                "vault_exits_today": today_counts["vault_exits_today"],
                "pending_entries_count": len(pending_entries) if live_recording else 0,
                "pending_exits_count": len(pending_exits) if live_recording else 0,
                "pending_events_count": (len(pending_entries) + len(pending_exits)) if live_recording else 0,
                "live_tracks_details": live_details if live_recording else [],
                "active_sessions": active_sessions,
                "latest_arrival": self._last_arrival_info,
                "latest_outside_entry": self._last_outside_entry_info,
                "latest_outside_exit": self._last_outside_exit_info,
                "latest_entry": self._last_entry_info,
                "latest_exit": self._last_exit_info,
                "last_entry_timestamp": self._last_entry_info["timestamp"] if self._last_entry_info else None,
                "last_exit_timestamp": self._last_exit_info["timestamp"] if self._last_exit_info else None,
                "outside_track_ids": [p.track_id for p in cam1_zone_tracks],
                "vault_track_ids": [p.track_id for p in cam2_zone_tracks],
                "startup_recovery": self._startup_recovery,
                "session_running": self._active_run_id is not None,
                "active_run_id": self._active_run_id,
                "display_run_id": self._display_run_id,
                "display_run": display_run,
                "camera_counts": dict(self._counts) if live_recording else {},
            }
