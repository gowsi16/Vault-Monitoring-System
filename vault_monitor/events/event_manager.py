"""Event Manager — processes OUTSIDE ARRIVAL, VAULT ENTRY, and VAULT EXIT events cleanly."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any
from vault_monitor.ai.identity import Encoder, Registry, similarity
import threading
import time
from datetime import datetime

from vault_monitor.database.manager import DatabaseManager
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.events.occupancy_engine import OccupancyMonitoringEngine
from vault_monitor.events.rfid_manager import RFIDIntegrationManager
from vault_monitor.events.snapshot_manager import SnapshotCaptureManager
from vault_monitor.models.schemas import (
    AlertCategory,
    AlertSeverity,
    CrossingResult,
    EventOut,
    EventStatus,
    EventType,
    RFIDVerificationStatus,
)

logger = logging.getLogger(__name__)


class EntryExitEventManager:
    """Coordinates camera observations, snapshot capture, session updates, and optional future RFID."""

    def __init__(
        self,
        db: DatabaseManager,
        snapshot_manager: SnapshotCaptureManager,
        occupancy_engine: OccupancyMonitoringEngine,
        rfid_manager: RFIDIntegrationManager | None = None,
        alert_manager: AlertManager | None = None,
        multi_person_window_seconds: float = 3.0,
        rfid_enabled: bool = False,
        person_reid: Any = None,
    ) -> None:
        self.db = db
        self.snapshot_manager = snapshot_manager
        self.occupancy_engine = occupancy_engine
        self.rfid_manager = rfid_manager
        self.alert_manager = alert_manager
        self.person_reid = person_reid
        self.multi_person_window_seconds = multi_person_window_seconds
        self.rfid_enabled = rfid_enabled
        self._lock = threading.Lock()
        self._recent_vault_entries: list[tuple[float, int]] = []
        self.encoder = Encoder()
        self.registries = {i: Registry(self.encoder) for i in (1, 2)}
        self.candidates = deque(maxlen=64)
        self.event_lock = threading.Lock()
        self._active_run_id: int | None = None
        self._session_ref_paths: dict[int, str] = {}

    def get_person_reference_path(self, session_id: int | None) -> str | None:
        if session_id is None:
            return None
        with self._lock:
            return self._session_ref_paths.get(session_id)

    def _attach_person_reference(
        self,
        profile,
        session_id: int,
        camera_id: int,
        ts: datetime,
        run_id: int | None,
    ) -> None:
        if profile is None or session_id is None:
            return
        if profile.ref_image_path is None and getattr(profile, "crop", None) is not None:
            profile.ref_image_path = self.snapshot_manager.save_person_reference(
                profile.crop,
                camera_id=camera_id,
                person_number=profile.number,
                timestamp=ts,
                run_id=run_id,
            )
            profile.crop = None  # Release numpy buffer once persisted
        if getattr(profile, "ref_image_path", None):
            with self._lock:
                self._session_ref_paths[session_id] = profile.ref_image_path

    def set_active_run(self, run_id: int | None) -> None:
        with self._lock:
            self._active_run_id = run_id
            self._recent_vault_entries.clear()
            self.registries = {i: Registry(self.encoder) for i in (1, 2)}
            self.candidates.clear()
            self._session_ref_paths.clear()

    def process_people(self, camera, name, people, frame, now, ts, events, run, configured):
        registry = self.registries[camera]
        forced = {e.track_id for e in events}
        matches = registry.observe(people, frame, now, forced)
        if registry is not self.registries[camera] or run != self._active_run_id:
            return
        visible = {p.track_id for p in people}
        if camera == 2:
            # An entry may precede the second usable appearance sample.
            # Bind only while continuously tracked and matching the entry crop.
            for tid, (session, sample, start) in list(registry.unresolved.items()):
                if tid not in visible or now-start > 2 or tid in forced:
                    del registry.unresolved[tid]
                    continue
                profile = matches.get(tid)
                if profile and not profile.session and similarity(sample, profile.sample) >= .83:
                    profile.session = session
                    profile.exited = False
                    self.db.bind_person(session.id, tid, profile.label)
                    self._attach_person_reference(profile, session.id, camera, ts, run)
                    del registry.unresolved[tid]
            # Seed only tracks already inside at startup. A later track birth
            # (occlusion or ID switch) is never proof of a new occupant.
            if registry.initial_inside is None:
                registry.initial_inside = {p.track_id for p in people
                                           if p.crossing_state.value == "INSIDE"
                                           and p.room_visible is not False}
            registry.initial_inside.intersection_update(
                p.track_id for p in people if p.crossing_state.value == "INSIDE"
                and p.room_visible is not False)
            for tid, profile in list(matches.items()):
                if profile.session and profile.session.track_id != tid:
                    # A returning track cannot take over an unresolved entry.
                    # Also reject a jump from an inside visit onto an outside approach.
                    if (profile.zone in ("OUTSIDE", "APPROACHING_ENTRY", "ENTERING_DOORWAY")
                            or not self.db.bind_person(profile.session.id, tid, profile.label)):
                        profile.track = profile.session.track_id
                        matches.pop(tid)
                        registry.pending.pop(tid, None)
                        continue
                    profile.session.track_id = tid
                if (configured and tid in registry.initial_inside and tid not in forced
                        and not profile.session and not profile.exited
                        and not any(s.track_id == tid for s in self.db.get_active_sessions(run_id=run))):
                    # Already present at startup. First observation is the earliest known time.
                    registry.initial_inside.discard(tid)
                    profile.session = self.db.create_session(camera, tid, ts, None, run_id=run)
                    self.db.bind_person(profile.session.id, tid, profile.label)
                    self._attach_person_reference(profile, profile.session.id, camera, ts, run)
                    if self.person_reid is not None:
                        p_obj = next((p for p in people if p.track_id == tid), None)
                        if p_obj is not None:
                            self.person_reid.register_detected_person(
                                camera_id=camera,
                                camera_name=name,
                                track_id=tid,
                                bbox=p_obj.bbox,
                                frame_bgr=frame,
                                timestamp=ts,
                                confidence=p_obj.confidence,
                                crossing_state=p_obj.crossing_state,
                                session=profile.session,
                                run_id=run,
                            )
        for event in events:
            with self.event_lock:
                if registry is self.registries[camera]:
                    event.run_id = run
                    profile = matches.get(event.track_id)
                    if profile is None and event.event_type == EventType.VAULT_EXIT and event.track_id not in visible:
                        profile = next(
                            (p for p in registry.profiles.values()
                             if p.track == event.track_id and p.session is not None and not p.exited),
                            None,
                        )
                    self._associate(name, event, profile)
                    if event.event_type == EventType.VAULT_ENTRY and profile is None:
                        pending = registry.pending.get(event.track_id)
                        sessions = [s for s in self.db.get_active_sessions(run_id=run)
                                    if s.track_id == event.track_id and s.entry_time == ts]
                        if pending and len(sessions) == 1:
                            registry.unresolved[event.track_id] = (sessions[0], pending[1], now)

    def _associate(self, name, event, profile):
        """Pair only completed, same-direction doorway traversals, once per camera."""
        camera = event.camera_id
        if event.event_type == EventType.VAULT_EXIT and profile and not profile.session:
            profile = None
        paired = {}
        doorway = event.event_type in (EventType.OUTSIDE_ENTRY, EventType.OUTSIDE_EXIT,
                                       EventType.VAULT_ENTRY, EventType.VAULT_EXIT)
        if doorway and profile:
            with self._lock:
                scores = sorted(((similarity(profile.sample, item["sample"]), i)
                                 for i,item in enumerate(self.candidates)
                                 if item["camera"] != camera and item["direction"] == event.direction
                                 and abs((event.timestamp-item["timestamp"]).total_seconds()) <= 8),
                                reverse=True)
                if scores and scores[0][0] >= .80 and (len(scores)==1 or scores[0][0]-scores[1][0]>.07):
                    index = scores[0][1]
                    paired = self.candidates[index]
                    del self.candidates[index]
        label = (("CAM1 " if camera == 1 else "") + profile.label + f" | score {profile.score:.2f}"
                 if profile else "UNKNOWN | score unavailable")
        verification = (f"VERIFIED Cam{paired['camera']} event #{paired['id']}"
                        if paired else "UNVERIFIED")
        event.validation_reason += f" | {label} | {verification}"
        ev = self.handle_crossing(name, event, profile, paired)
        if not ev or not doorway or not profile:
            return
        if paired:
            self.db.update_event(paired["id"], validation_notes=paired["notes"].removesuffix(
                "UNVERIFIED") + f"VERIFIED Cam{camera} event #{ev.id}")
        else:
            with self._lock:
                if event.run_id == self._active_run_id:
                    self.candidates.append(dict(camera=camera, timestamp=event.timestamp,
                                                direction=event.direction, id=ev.id,
                                                notes=event.validation_reason,
                                                snapshot_path=ev.snapshot_path, sample=profile.sample))

    def handle_crossing(self, camera_name: str, crossing: CrossingResult, profile=None, outside=None) -> EventOut | None:
        """Persist confirmed arrival/entry/exit event, capture snapshot, update sessions, and emit alert."""
        ts = crossing.timestamp or datetime.utcnow()
        ms_slug = ts.strftime("%Y%m%d%H%M%S%f")[:-3]
        eff_run_id = crossing.run_id if crossing.run_id is not None else self._active_run_id
        run_prefix = f"r{eff_run_id}_" if eff_run_id is not None else ""
        dedup_key = f"{run_prefix}c{crossing.camera_id}_t{crossing.track_id}_{crossing.event_type.value}_{ms_slug}"

        if crossing.event_status == EventStatus.UNCERTAIN:
            if self.alert_manager is not None:
                self.alert_manager.emit_alert(
                    category=AlertCategory.UNCERTAIN_CROSSING,
                    severity=AlertSeverity.UNCERTAIN,
                    title="Movement Pending Verification",
                    message=(
                        f"{camera_name} detected incomplete or uncertain crossing "
                        f"(Track ID {crossing.track_id}: {crossing.validation_reason})."
                    ),
                    camera_id=crossing.camera_id,
                    track_id=crossing.track_id,
                    timestamp=ts,
                    run_id=eff_run_id,
                )
            if self.person_reid is not None:
                self.person_reid.record_uncertain_crossing(
                    camera_id=crossing.camera_id,
                    camera_name=camera_name,
                    track_id=crossing.track_id,
                    timestamp=ts,
                    reason=crossing.validation_reason,
                )
            return None

        try:
            snapshot_path = self.snapshot_manager.capture_confirmed_snapshot(
                frame=crossing.frame_snapshot,
                snapshot_time=crossing.snapshot_time,
                camera_id=crossing.camera_id,
                camera_name=camera_name,
                track_id=crossing.track_id,
                event_type=crossing.event_type,
                event_status=crossing.event_status,
                timestamp=ts,
                dedup_key=dedup_key,
            )
        except (OSError, ValueError):
            logger.exception("Cannot write snapshot for %s", dedup_key)
            snapshot_path = None
            crossing.validation_reason += " | SNAPSHOT WRITE FAILED"
            if self.alert_manager:
                self.alert_manager.emit_alert(
                    category=AlertCategory.PROCESSING_FAILURE, severity=AlertSeverity.CRITICAL,
                    title="Snapshot write failed", message=f"Check snapshot storage for {camera_name}",
                    camera_id=crossing.camera_id, timestamp=ts, run_id=eff_run_id)

        rfid_status = (
            RFIDVerificationStatus.PENDING
            if (self.rfid_enabled and crossing.event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT))
            else RFIDVerificationStatus.NOT_APPLICABLE
        )

        ev = self.db.create_event(
            camera_id=crossing.camera_id,
            camera_name=camera_name,
            track_id=crossing.track_id,
            event_type=crossing.event_type,
            event_status=EventStatus.CONFIRMED,
            timestamp=ts,
            detection_confidence=crossing.confidence,
            full_body_validated=crossing.full_body_validated,
            validation_notes=crossing.validation_reason,
            snapshot_path=snapshot_path,
            rfid_verification_status=rfid_status,
            dedup_key=dedup_key,
            run_id=eff_run_id,
        )
        if ev is None:
            return None

        session_id: int | None = None
        if crossing.event_type in (EventType.OUTSIDE_ARRIVAL, EventType.ENTRY_ATTEMPT):
            self.occupancy_engine.register_outside_arrival(
                timestamp=ts,
                event_id=ev.id,
                track_id=crossing.track_id,
                snapshot_path=snapshot_path,
            )
            if self.alert_manager:
                self.alert_manager.emit_alert(
                    category=AlertCategory.OUTSIDE_ARRIVAL,
                    severity=AlertSeverity.INFO,
                    title="Person Detected Outside",
                    message=f"{camera_name} detected arrival in Outside ROI (Track ID {crossing.track_id}, conf {crossing.confidence:.2f}).",
                    camera_id=crossing.camera_id,
                    event_id=ev.id,
                    track_id=crossing.track_id,
                    timestamp=ts,
                    run_id=eff_run_id,
                )

        elif crossing.event_type == EventType.OUTSIDE_ENTRY:
            self.occupancy_engine.register_outside_line_event(
                event_type=EventType.OUTSIDE_ENTRY,
                timestamp=ts,
                event_id=ev.id,
                track_id=crossing.track_id,
                snapshot_path=snapshot_path,
            )
            if self.alert_manager:
                self.alert_manager.emit_alert(
                    category=AlertCategory.OUTSIDE_ENTRY,
                    severity=AlertSeverity.INFO,
                    title="Outside Room Entry Crossed",
                    message=f"{camera_name} registered OUTSIDE ENTRY line crossing (Track ID {crossing.track_id}).",
                    camera_id=crossing.camera_id,
                    event_id=ev.id,
                    track_id=crossing.track_id,
                    timestamp=ts,
                    run_id=eff_run_id,
                )

        elif crossing.event_type == EventType.OUTSIDE_EXIT:
            self.occupancy_engine.register_outside_line_event(
                event_type=EventType.OUTSIDE_EXIT,
                timestamp=ts,
                event_id=ev.id,
                track_id=crossing.track_id,
                snapshot_path=snapshot_path,
            )
            if self.alert_manager:
                self.alert_manager.emit_alert(
                    category=AlertCategory.OUTSIDE_EXIT,
                    severity=AlertSeverity.INFO,
                    title="Outside Room Exit Crossed",
                    message=f"{camera_name} registered OUTSIDE EXIT line crossing (Track ID {crossing.track_id}).",
                    camera_id=crossing.camera_id,
                    event_id=ev.id,
                    track_id=crossing.track_id,
                    timestamp=ts,
                    run_id=eff_run_id,
                )

        elif crossing.event_type == EventType.VAULT_ENTRY:
            if profile and profile.session:
                # A complete return after an unresolved exit is still an entry,
                # but the same person cannot hold two open sessions.
                updated_ev = self.db.update_event(ev.id, session_id=profile.session.id)
                if self.person_reid is not None and updated_ev is not None:
                    self.person_reid.process_confirmed_event(
                        event=updated_ev,
                        raw_frame=crossing.frame_snapshot,
                        bbox=crossing.snapshot_bbox or crossing.bbox,
                        keypoints=getattr(crossing, "keypoints", None),
                        session=profile.session,
                        run_id=eff_run_id,
                        seg_result=getattr(crossing, "segmentation_result", None),
                    )
                return updated_ev
            if outside is not None:
                existing = [s for s in self.db.get_active_sessions(run_id=eff_run_id)
                            if s.camera_id == crossing.camera_id and s.track_id == crossing.track_id]
                if existing:
                    # Preserve evidence of the crossing without claiming a second
                    # occupant or assigning the unknown event to an existing person.
                    return self.db.update_event(ev.id, validation_notes=(
                        ev.validation_notes + " | OPEN TRACK CONFLICT - REVIEW"))
            session = self.occupancy_engine.register_vault_entry(
                outside_candidate=outside,
                camera_id=crossing.camera_id,
                track_id=crossing.track_id,
                entry_time=ts,
                entry_event_id=ev.id,
                snapshot_path=snapshot_path,
                run_id=eff_run_id,
            )
            session_id = session.id
            if profile:
                profile.session = session
                profile.exited = False
                self.db.bind_person(session.id, crossing.track_id, profile.label)
                self._attach_person_reference(profile, session.id, crossing.camera_id, ts, eff_run_id)
            if self.alert_manager:
                self.alert_manager.emit_alert(
                    category=AlertCategory.VAULT_ENTRY,
                    severity=AlertSeverity.INFO,
                    title="Person Entered Vault",
                    message=f"{camera_name} registered VAULT ENTRY (Session #{session_id}, Track ID {crossing.track_id}).",
                    camera_id=crossing.camera_id,
                    event_id=ev.id,
                    session_id=session_id,
                    track_id=crossing.track_id,
                    timestamp=ts,
                    run_id=eff_run_id,
                )
            self._check_multi_person_entry(crossing.camera_id, crossing.track_id, ev.id, ts, eff_run_id)

        elif crossing.event_type == EventType.VAULT_EXIT:
            disappeared_exit = "disappear_confirmed" in (crossing.validation_reason or "")
            id_sess = profile.session.id if profile else (None if disappeared_exit else (-1 if outside is not None else None))
            session = self.occupancy_engine.register_vault_exit(
                identity_session=id_sess,
                camera_id=crossing.camera_id,
                track_id=crossing.track_id,
                exit_time=ts,
                exit_event_id=ev.id,
                snapshot_path=snapshot_path,
                run_id=eff_run_id,
            )
            if session is not None:
                session_id = session.id
                if profile:
                    profile.session = None
                    profile.exited = True
            if self.alert_manager:
                dur_txt = f" (Stay: {session.duration_seconds:.1f}s)" if session else ""
                self.alert_manager.emit_alert(
                    category=AlertCategory.VAULT_EXIT,
                    severity=AlertSeverity.INFO,
                    title="Person Exited Vault",
                    message=f"{camera_name} registered VAULT EXIT (Track ID {crossing.track_id}){dur_txt}.",
                    camera_id=crossing.camera_id,
                    event_id=ev.id,
                    session_id=session_id,
                    track_id=crossing.track_id,
                    timestamp=ts,
                    run_id=eff_run_id,
                )

        if self.rfid_enabled and self.rfid_manager is not None:
            self.rfid_manager.correlate_camera_event(ev, session_id=session_id)

        final_ev = self.db.get_event(ev.id) or ev
        if self.person_reid is not None:
            matched_sess = None
            if crossing.event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT):
                matched_sess = locals().get("session")
            self.person_reid.process_confirmed_event(
                event=final_ev,
                raw_frame=crossing.frame_snapshot,
                bbox=crossing.snapshot_bbox or crossing.bbox,
                keypoints=getattr(crossing, "keypoints", None),
                session=matched_sess,
                run_id=eff_run_id,
                seg_result=getattr(crossing, "segmentation_result", None),
            )
        return final_ev

    def _check_multi_person_entry(
        self,
        camera_id: int,
        track_id: int,
        event_id: int,
        ts: datetime,
        run_id: int | None = None,
    ) -> None:
        if not self.alert_manager:
            return
        now_m = time.monotonic()
        with self._lock:
            self._recent_vault_entries = [
                (t, tid)
                for (t, tid) in self._recent_vault_entries
                if (now_m - t) <= self.multi_person_window_seconds
            ]
            self._recent_vault_entries.append((now_m, track_id))
            distinct_tracks = {tid for _, tid in self._recent_vault_entries}
        if len(distinct_tracks) >= 2:
            self.alert_manager.emit_alert(
                category=AlertCategory.MULTIPLE_ENTRY,
                severity=AlertSeverity.WARNING,
                title="Multiple People Entering Vault",
                message=(
                    f"Detected {len(distinct_tracks)} distinct people entering within "
                    f"{self.multi_person_window_seconds:.1f}s (tracks: {sorted(distinct_tracks)})."
                ),
                camera_id=camera_id,
                event_id=event_id,
                track_id=track_id,
                dedup_key=f"multi_entry_{int(now_m // 3)}",
                dedup_window_sec=3.0,
                timestamp=ts,
                run_id=run_id,
            )
