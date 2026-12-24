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
    CrossingDirection,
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
        self.rule_engine: Any = None
        self.multi_person_window_seconds = multi_person_window_seconds
        self.rfid_enabled = rfid_enabled
        self._lock = threading.Lock()
        self._recent_vault_entries: list[tuple[float, tuple[int, int]]] = []
        self.encoder = Encoder()
        self.registries = {i: Registry(self.encoder) for i in range(1, 6)}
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
            self.registries = {i: Registry(self.encoder) for i in range(1, 6)}
            self.candidates.clear()
            self._session_ref_paths.clear()

    def _bind_visit(self, session, track, profile):
        gallery = getattr(self.person_reid, "cross_camera", None)
        return self.db.bind_person(
            session.id, track, profile.label,
            permanent_id=profile.number if gallery else None,
            entry_vector=gallery.entry_vector(track, session.camera_id) if gallery else None,
        )

    def _verify_departure(self, event) -> tuple[int | None, int | None]:
        """Return visit and person separately. A run can begin with someone inside."""
        active = [s for s in self.db.get_active_sessions(run_id=event.run_id)
                  if s.entry_time <= event.timestamp]
        identities = self.person_reid.active_identities(active)
        current = self.person_reid.get_person_for_track(event.camera_id, event.track_id)
        pid = current.get("person_id") if current else None
        if not pid:
            return None, None
        refs = self.db.entry_vectors(list(identities))
        sid, score = self.person_reid.cross_camera.match_visit(event.track_id, refs, event.camera_id)
        if score is not None and isinstance(event, CrossingResult):
            event.validation_reason += f" | Entry OSNet cosine {score:.3f}"
        if pid not in identities.values() and sid is None:
            if isinstance(event, CrossingResult):
                event.validation_reason += " | No matching entry in this run"
            return None, pid
        if sid is None or identities[sid] != pid or list(identities.values()).count(pid) != 1:
            if isinstance(event, CrossingResult):
                event.validation_reason += " | Entry identity needs review"
            return None, None
        return sid, pid

    def _finish_pending(self, registry, matches, forced):
        """Only accept a later decision if the actual crossing frame still voted for it."""
        service = self.person_reid
        for tid, event in list(registry.pending_crossings.items()):
            if tid in forced or not service.cross_camera.contains_crossing(tid, event.timestamp, event.camera_id):
                registry.pending_crossings.pop(tid)
                continue
            profile = matches.get(tid)
            if not profile:
                continue
            registry.pending_crossings.pop(tid)
            entering = event.event_type == EventType.VAULT_ENTRY
            sessions = self.db.get_active_sessions(run_id=event.run_id)
            session = None
            dwell = 0.
            if entering:
                session = next((s for s in sessions if s.entry_event_id == event.id), None)
                if not session or session.permanent_person_id or profile.session:
                    continue
            else:
                sid, pid = self._verify_departure(event)
                if pid != profile.number:
                    continue
                session = next((s for s in sessions if s.id == sid), None)
                if session and session.entry_event_id:
                    dwell = (event.timestamp - session.entry_time).total_seconds()
            if not service.person_db.confirm_track_report(event.id, profile.number, profile.score, dwell=dwell):
                continue
            if entering:
                self._bind_visit(session, tid, profile)
                profile.session, profile.exited = session, False
                self._attach_person_reference(profile, session.id, event.camera_id, event.timestamp, event.run_id)
            elif session:
                session = self.occupancy_engine.register_vault_exit(
                    camera_id=event.camera_id, track_id=tid, exit_time=event.timestamp, exit_event_id=event.id,
                    snapshot_path=event.snapshot_path, run_id=event.run_id, identity_session=session.id)
                profile.session, profile.exited = None, True
            service.confirm_crossing_activity(event, profile.number, profile.label, session)
            self.db.identify_crossing(event.id, profile.label, profile.score, session)

    def process_people(self, camera, name, people, frame, now, ts, events, run, configured):
        registry = self.registries.setdefault(camera, Registry(self.encoder))
        forced = {e.track_id for e in events}
        if getattr(self.person_reid, "cross_camera", None) is not None:
            matches = registry.verified(people, self.person_reid.verified_samples.get(camera, {}), now)
        else:
            matches = registry.observe(people, frame, now, forced)
        if registry is not self.registries[camera] or run != self._active_run_id:
            return
        visible = {p.track_id for p in people}
        if camera in getattr(self, "vault_ids", {1}):
            if registry.pending_crossings:
                with self.event_lock:
                    if registry is self.registries[camera]:
                        self._finish_pending(registry, matches, forced)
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
                    self._bind_visit(profile.session, tid, profile)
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
                    if (getattr(self.person_reid, "cross_camera", None) is None and profile is None
                            and event.event_type == EventType.VAULT_EXIT and event.track_id not in visible):
                        profile = next(
                            (p for p in registry.profiles.values()
                             if p.track == event.track_id and p.session is not None and not p.exited),
                            None,
                        )
                    ev = self._associate(name, event, profile)
                    gallery = getattr(self.person_reid, "cross_camera", None)
                    if (gallery and ev and camera in getattr(self, "vault_ids", {1}) and not profile
                            and event.event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT)
                            and gallery.contains_crossing(event.track_id, ev.timestamp, camera)):
                        registry.pending_crossings[event.track_id] = ev
                    if event.event_type == EventType.VAULT_ENTRY and profile is None:
                        pending = registry.pending.get(event.track_id)
                        sessions = [s for s in self.db.get_active_sessions(run_id=run)
                                    if s.camera_id == camera and s.track_id == event.track_id and s.entry_time == ts]
                        if pending and len(sessions) == 1:
                            registry.unresolved[event.track_id] = (sessions[0], pending[1], now)

    def _associate(self, name, event, profile):
        """Pair only completed, same-direction doorway traversals, once per camera."""
        camera = event.camera_id
        if event.event_type == EventType.VAULT_EXIT and profile and not profile.session:
            profile = None
        paired = {}
        verified_visit = None
        doorway = event.event_type in (EventType.OUTSIDE_ENTRY, EventType.OUTSIDE_EXIT,
                                       EventType.VAULT_ENTRY, EventType.VAULT_EXIT)
        if doorway and event.event_status == EventStatus.CONFIRMED:
            # The ROI engine establishes origin and destination. Only the vault
            # camera owns occupancy so two views of a passage count once.
            if not event.full_body_validated or event.direction not in (CrossingDirection.ENTRY, CrossingDirection.EXIT):
                logger.warning("Unvalidated doorway movement on camera %s track %s", camera, event.track_id)
                return
            entering = event.direction == CrossingDirection.ENTRY
            if camera in getattr(self, "vault_ids", {1}):
                event.event_type = EventType.VAULT_ENTRY if entering else EventType.VAULT_EXIT
            else:
                event.event_type = EventType.OUTSIDE_ENTRY if entering else EventType.OUTSIDE_EXIT
            if event.event_type == EventType.VAULT_EXIT and getattr(self.person_reid, "cross_camera", None):
                verified_visit, pid = self._verify_departure(event)
                profile = self.registries[camera].profiles.get(pid)
        if doorway and profile:
            with self._lock:
                scores = sorted(((similarity(profile.sample, item["sample"]), i)
                                 for i,item in enumerate(self.candidates)
                                 if (item["camera"] in getattr(self, "vault_ids", {1})) != (camera in getattr(self, "vault_ids", {1}))
                                 and item["direction"] == event.direction
                                 and (getattr(self.person_reid, "cross_camera", None) is None
                                      or item["person"] == profile.number)
                                 and abs((event.timestamp-item["timestamp"]).total_seconds()) <= 8),
                                reverse=True)
                if scores and scores[0][0] >= .80 and (len(scores)==1 or scores[0][0]-scores[1][0]>.07):
                    index = scores[0][1]
                    paired = self.candidates[index]
                    del self.candidates[index]
        label = (("CAM1 " if camera == 1 else "") + profile.label + f" | score {profile.score:.2f}"
                 if profile else "UNCERTAIN")
        verification = (f"VERIFIED Cam{paired['camera']} event #{paired['id']}"
                        if paired else "UNVERIFIED")
        event.validation_reason += f" | {label} | {verification}"
        ev = self.handle_crossing(name, event, profile, paired, verified_visit=verified_visit)
        if not ev or not doorway or not profile:
            return ev
        if paired:
            self.db.update_event(paired["id"], validation_notes=paired["notes"].removesuffix(
                "UNVERIFIED") + f"VERIFIED Cam{camera} event #{ev.id}")
        else:
            with self._lock:
                if event.run_id == self._active_run_id:
                    self.candidates.append(dict(camera=camera, person=profile.number, timestamp=event.timestamp,
                                                direction=event.direction, id=ev.id,
                                                notes=event.validation_reason,
                                                snapshot_path=ev.snapshot_path, sample=profile.sample))

    def handle_crossing(self, camera_name: str, crossing: CrossingResult, profile=None, outside=None,
                        *, verified_visit: int | None = None) -> EventOut | None:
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
                    run_id=eff_run_id,
                )
            return None

        live_identity = (self.person_reid.get_person_for_track(crossing.camera_id, crossing.track_id)
                         if self.person_reid is not None else None)
        global_pid = (live_identity.get("person_id") if live_identity else None)
        if global_pid is None and profile is not None:
            # Legacy registry fallback is retained for deployments without the
            # OSNet service, but the active service remains the authority.
            global_pid = getattr(profile, "number", None)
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
                global_person_id=global_pid,
                detection_confidence=crossing.confidence,
                session_id=eff_run_id,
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
        exit_checked = False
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
                    self._record_identity(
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
                self._bind_visit(session, crossing.track_id, profile)
                self._attach_person_reference(profile, session.id, crossing.camera_id, ts, eff_run_id)
            if self.alert_manager:
                self.alert_manager.emit_alert(
                    category=AlertCategory.VAULT_ENTRY,
                    severity=AlertSeverity.INFO,
                    title=f"{profile.label if profile else 'Unknown'} entered vault",
                    message=f"{profile.label if profile else 'Unknown'} | {camera_name} registered VAULT ENTRY (Session #{session_id}, Track ID {crossing.track_id}).",
                    camera_id=crossing.camera_id,
                    event_id=ev.id,
                    session_id=session_id,
                    track_id=crossing.track_id,
                    timestamp=ts,
                    run_id=eff_run_id,
                )
            if profile is None and self.rule_engine is not None and self.rule_engine.settings.unknown_person_enabled:
                self.rule_engine.record_policy_event(
                    "Unknown Person",
                    f"{camera_name} recorded vault entry without confirmed Permanent Person ID (Track {crossing.track_id}).",
                    severity=AlertSeverity.WARNING,
                    run_id=eff_run_id,
                    camera_id=crossing.camera_id,
                    camera_name=camera_name,
                    track_id=crossing.track_id,
                    evidence_path=snapshot_path,
                    detection_time=ts,
                    dedup_key=f"unknown_entry_{eff_run_id}_{crossing.track_id}",
                    dedup_window_sec=15.0,
                )
            self._check_multi_person_entry(crossing.camera_id, crossing.track_id, ev.id, ts, eff_run_id)

        elif crossing.event_type == EventType.VAULT_EXIT:
            disappeared_exit = "disappear_confirmed" in (crossing.validation_reason or "")
            strict = getattr(self.person_reid, "cross_camera", None) is not None
            id_sess = None if disappeared_exit or outside is None else -1
            if strict:
                id_sess = verified_visit if verified_visit is not None else -1
            elif profile and profile.session:
                id_sess = profile.session.id
            if not strict and self.person_reid and crossing.frame_snapshot is not None:
                active = self.db.get_active_sessions(run_id=eff_run_id)
                identities = self.person_reid.active_identities(active)
                if identities:
                    exit_checked = True
                    id_sess = -1
                    unique = {pid: sid for sid, pid in identities.items()
                              if list(identities.values()).count(pid) == 1}
                    outcome = self._record_identity(
                        event=ev, raw_frame=crossing.frame_snapshot,
                        bbox=crossing.snapshot_bbox or crossing.bbox,
                        keypoints=crossing.keypoints, run_id=eff_run_id,
                        eligible_exit_ids=set(unique),
                    )
                    if outcome:
                        id_sess = unique.get(outcome.permanent_person_id, -1)
                    profile = next((p for p in self.registries[crossing.camera_id].profiles.values()
                                    if p.session and p.session.id == id_sess), None)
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
                who = profile.label if profile and (strict or session) else "Unknown"
                dur_txt = f" (Dwell {session.duration_seconds:.1f}s)" if session else " (no matched entry)"
                self.alert_manager.emit_alert(
                    category=AlertCategory.VAULT_EXIT,
                    severity=AlertSeverity.INFO,
                    title=f"{who} exited vault",
                    message=f"{who} | {camera_name} registered VAULT EXIT (Track ID {crossing.track_id}){dur_txt}.",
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
        if self.person_reid is not None and not exit_checked:
            matched_sess = None
            if crossing.event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT):
                matched_sess = locals().get("session")
            exit_options = {}
            if crossing.event_type == EventType.VAULT_EXIT and getattr(self.person_reid, "cross_camera", None):
                exit_options = {
                    "eligible_exit_ids": {profile.number} if profile else set(),
                    "paired_entry_time": matched_sess.entry_time if matched_sess and matched_sess.entry_event_id else None,
                }
            self._record_identity(
                event=final_ev,
                raw_frame=crossing.frame_snapshot,
                bbox=crossing.snapshot_bbox or crossing.bbox,
                keypoints=getattr(crossing, "keypoints", None),
                session=matched_sess,
                run_id=eff_run_id,
                # The confirmation mask belongs to the destination frame, not the saved passage.
                seg_result=None,
                **exit_options,
            )
        return final_ev

    def _record_identity(self, **kwargs):
        """A failed identity report must not suppress the next person's crossing."""
        try:
            return self.person_reid.process_confirmed_event(**kwargs)
        except Exception:
            logger.exception("Identity report failed for crossing %s", kwargs["event"].id)
            return None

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
            self._recent_vault_entries.append((now_m, (camera_id, track_id)))
            distinct_tracks = {tid for _, tid in self._recent_vault_entries}
        if len(distinct_tracks) >= 2:
            if self.rule_engine is not None and self.rule_engine.settings.tailgating_enabled:
                self.rule_engine.record_policy_event(
                    "Tailgating",
                    f"Detected {len(distinct_tracks)} distinct people entering within {self.multi_person_window_seconds:.1f}s (tracks: {sorted(distinct_tracks)}).",
                    severity=AlertSeverity.WARNING,
                    run_id=run_id,
                    camera_id=camera_id,
                    track_id=track_id,
                    detection_time=ts,
                    dedup_key=f"tailgating_{run_id}_{int(now_m // 3)}",
                    dedup_window_sec=3.0,
                )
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
