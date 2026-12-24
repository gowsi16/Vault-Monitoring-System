"""Serialized event-driven session and SOP state, independent of capture inference."""
from __future__ import annotations

import copy
import threading
import time
import uuid
from functools import wraps

from .geometry import iou
from .storage import utcnow


def atomic_movement(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self.lock:
            previous = copy.deepcopy(self.current)
            self._batch = True
            try:
                result = method(self, *args, **kwargs)
                self._batch = False
                self._save()
                return result
            except Exception:
                self.current = previous
                raise
            finally:
                self._batch = False
    return wrapped


class SessionManager:
    def __init__(self, store, config, clock=time.monotonic, on_closed=None):
        self.store, self.cfg, self.clock = store, config, clock
        self.lock = threading.RLock()
        self.on_closed = on_closed
        self._batch = False
        self.current = store.active()
        self.last_closed = None
        self.health = {config.entrance_camera: False, config.vault_camera: False}
        self.visible = {config.entrance_camera: 0, config.vault_camera: 0}
        self.last_frames = {}
        self.candidates = {}
        self.associations = {}
        self.last_people = {}
        self.open_visits = {}
        self.empty_since = None
        self.absent_since = None
        self.last_tick = clock()
        self.last_checkpoint = self.last_tick
        self.entry_wait = self.last_tick
        self.capture_wait = self.last_tick
        self.instruction = "SYSTEM READY - WAITING FOR PERSON"
        if self.current:
            self.current["timing_uncertain"] = True
            self.alert("RESTART", "Application restarted; occupancy and individual continuity require review", review=True)
            for visit in self.current["visits"]:
                if visit["exit"] is None:
                    visit["reliable"] = False
            self._save()

    def _save(self):
        if self.current and not self._batch:
            self.store.save(self.current)

    def _event(self, key, activity, status="DONE", person=None, evidence=None, reason="", details=None):
        s = self.current
        if not s or any(e["key"] == key for e in s["events"]):
            return False
        s["events"].append(dict(step=len(s["events"])+1, key=key, activity=activity,
                                timestamp=utcnow(), status=status, person=person, evidence=evidence,
                                reason=reason, details=details or {}))
        return True

    def _start(self, reason="Person detected"):
        if self.current:
            return
        now = utcnow()
        sid = self.store.new_id(self.cfg.branch_id, now)
        self.current = dict(id=sid, branch_id=self.cfg.branch_id, branch_name=self.cfg.branch_name,
                            device_id=self.cfg.device_id, cameras=[self.cfg.entrance_camera, self.cfg.vault_camera],
                            start=now, end=None, state="PERSON_DETECTED", compliance="NOT APPLICABLE",
                            persons=[], events=[], alerts=[], entries=0, exits=0, occupancy=0,
                            elapsed=0.0, occupied_seconds=0.0, visits=[], blocking=[],
                            timing_uncertain=False, report_status="PENDING", door_status="UNKNOWN",
                            configuration=self.cfg.model_dump(), final_exit=None)
        self.associations.clear()
        self.last_people.clear()
        self.open_visits.clear()
        self.last_tick = self.entry_wait = self.capture_wait = self.clock()
        self.empty_since = self.absent_since = None
        self._event("created", "Session created", reason=reason)
        self._save()

    def alert(self, code, message, review=False):
        s = self.current
        if not s:
            return
        if any(a["code"] == code for a in s["alerts"]) and (not review or code in s["blocking"]):
            return
        if not any(a["code"] == code for a in s["alerts"]):
            s["alerts"].append(dict(code=code, message=message, timestamp=utcnow(), review=review))
            self._event("alert:" + code, message, "REVIEW REQUIRED" if review else "ALERT", reason=code)
        if review and code not in s["blocking"]:
            s["blocking"].append(code)
        s["compliance"] = "REVIEW REQUIRED" if s["blocking"] else "NON-COMPLIANT"
        self._save()

    def health_changed(self, camera, healthy):
        with self.lock:
            previous = self.health.get(camera, False)
            self.health[camera] = healthy
            if not healthy:
                self.empty_since = None
                if camera == self.cfg.vault_camera:
                    for visit, _ in self.open_visits.values():
                        visit["reliable"] = False
            if self.current and previous != healthy:
                self._event(f"health:{camera}:{uuid.uuid4().hex}", f"Camera {camera} {'reconnected' if healthy else 'unavailable'}",
                            "DONE" if healthy else "ALERT")
                self._save()
            if self.current and not healthy:
                self.alert(f"CAMERA_{camera}", "Camera interruption; movement may have been missed", review=True)

    def entrance(self, people, frame=None):
        """people: filtered normalized boxes with camera-local track_id and confidence."""
        with self.lock:
            now = self.clock()
            self.visible[self.cfg.entrance_camera] = len(people)
            self.last_frames[self.cfg.entrance_camera] = now
            tracks = {p["track_id"] for p in people}
            # Confirmation is consecutive; dropped detections cannot accumulate indefinitely.
            self.candidates = {k: v for k, v in self.candidates.items() if k in tracks and now-v[1] <= self.cfg.stale_seconds}
            for p in people:
                tid = p["track_id"]
                first, _, observations = self.candidates.get(tid, (now, now, 0))
                observations += 1
                self.candidates[tid] = (first, now, observations)
                if now-first < self.cfg.confirm_seconds or observations < self.cfg.entrance_frames:
                    continue
                if self.current is None:
                    self._start()
                pid = self.associations.get(tid)
                if pid and now-self.last_people[pid][1] > self.cfg.continuity_seconds:
                    self.alert(f"RETURN:{pid}", "Entrance track returned after continuity gap; association uncertain", review=True)
                if pid is None:
                    # Reuse a recent unique spatial match only when its old track is absent.
                    matches = [q for q, (box, seen, old) in self.last_people.items()
                               if old not in tracks and now-seen <= self.cfg.continuity_seconds
                               and iou(p["bbox"], box) >= self.cfg.association_iou]
                    if len(matches) > 1:
                        self.alert("AMBIGUOUS_ENTRANCE", "Uncertain entrance association; present one person at a time", review=True)
                        continue
                    if matches:
                        pid = matches[0]
                        self.associations = {k: v for k, v in self.associations.items() if v != pid}
                        self.alert(f"TRACK_CHANGE:{pid}", "Entrance tracking ID changed; spatial association requires review", review=True)
                    else:
                        pid = f"P{len(self.current['persons'])+1}"
                        self.current["persons"].append(dict(id=pid, id_card=None, face=None, person_image=None,
                                                           created=utcnow(), quality="PENDING"))
                        if frame is not None:
                            try:
                                self.current["persons"][-1]["person_image"] = self.store.image(self.current, f"persons/{pid}/person", frame)
                            except OSError:
                                self.alert("EVIDENCE_WRITE", "Person evidence could not be saved", review=True)
                        self._event(f"person:{pid}", f"Person {pid[1:]} detected", person=pid)
                        absent = [q for q, (_, _, old) in self.last_people.items() if old not in tracks]
                        if absent:
                            self.alert(f"NOVELTY:{pid}", "New entrance track may be a returning person; count requires review", review=True)
                        if self.cfg.max_persons and len(self.current["persons"]) > self.cfg.max_persons:
                            self.alert("MAX_PERSONS", "Configured maximum person count exceeded")
                    self.associations[tid] = pid
                    self._save()
                self.last_people[pid] = (p["bbox"], now, tid)
            self._instruction()
            return {p["track_id"]: self.associations.get(p["track_id"]) for p in people}

    def capture(self, pid, kind, crop, full_frame, confidence, quality):
        with self.lock:
            if kind not in ("id_card", "face") or not self.current:
                return False
            person = next((p for p in self.current["persons"] if p["id"] == pid), None)
            if person is None or person[kind]:
                return False
            version = uuid.uuid4().hex[:8]
            try:
                path = self.store.image(self.current, f"persons/{pid}/{kind}_{version}", crop)
                full = person["person_image"] or self.store.image(self.current, f"persons/{pid}/person_{version}", full_frame)
                if not path or not full:
                    raise OSError("Missing evidence")
            except OSError:
                self.alert("EVIDENCE_WRITE", "Evidence could not be saved", review=True)
                return False
            person[kind] = dict(evidence=path, timestamp=utcnow(), confidence=confidence, quality=quality)
            person["person_image"] = full
            person["quality"] = "Capture Completed" if person["id_card"] and person["face"] else "IN PROGRESS"
            self._event(f"capture:{pid}:{kind}:{version}", f"{pid} {kind.replace('_', ' ')} captured", person=pid, evidence=path)
            if person["quality"] == "Capture Completed":
                self._event(f"completed:{pid}:{version}", f"{pid} Capture Completed", person=pid)
            if all(p["id_card"] and p["face"] for p in self.current["persons"]):
                self._event(f"captures_completed:{version}", "All required captures completed")
            self._instruction()
            self._save()
            return True

    def retake(self, pid, kind, actor):
        with self.lock:
            if kind not in ("id_card", "face") or not self.current:
                raise ValueError("No active capture")
            person = next((p for p in self.current["persons"] if p["id"] == pid), None)
            if person is None:
                raise ValueError("Unknown person")
            person[kind] = None
            person["quality"] = "PENDING"
            self._event("retake:" + uuid.uuid4().hex, f"{pid} {kind} retake requested", person=pid, reason=actor)
            self.store.audit(actor, "RETAKE", f"{self.current['id']}/{pid}/{kind}")
            self._save()

    @atomic_movement
    def movement(self, kind, track, event_key, frame=None):
        with self.lock:
            if kind not in ("ENTRY", "EXIT"):
                raise ValueError("Unknown movement type")
            if self.store.movement_seen(event_key):
                return
            self._start("Vault movement without entrance session")
            s = self.current
            if any(e["key"] == event_key for e in s["events"]):
                return
            self._tick_time()
            evidence = None
            try:
                evidence = self.store.image(s, f"{kind.lower()}/{uuid.uuid4().hex}", frame)
            except OSError:
                pass
            if not evidence:
                self.alert("MOVEMENT_EVIDENCE", "Movement evidence unavailable", review=True)
            self._event(event_key, f"Vault {kind.lower()} confirmed", evidence=evidence,
                        details={"camera_track": track, "camera": self.cfg.vault_camera})
            if kind == "ENTRY":
                s["entries"] += 1
                s["occupancy"] += 1
                self.empty_since = None
                n = s["entries"]
                if n > len(s["persons"]):
                    self.alert("ADDITIONAL_PERSON", "ADDITIONAL PERSON DETECTED")
                for field, label in (("id_card", "ID CARD"), ("face", "FACE")):
                    if sum(bool(p[field]) for p in s["persons"]) < n:
                        self.alert(f"MISSED:{field}:{n}", f"{label} CAPTURE MISSED (count-based SOP check; identity unknown)")
                if track in self.open_visits:
                    self.open_visits[track][0]["reliable"] = False
                    self.alert("DUPLICATE_ENTRY_TRACK", "Entry repeated without corresponding exit", review=True)
                visit = dict(event=event_key, track=track, entry=utcnow(), exit=None, duration=None, reliable=True,
                             evidence=evidence, last_seen_mono=self.clock())
                s["visits"].append(visit)
                self.open_visits[track] = (visit, self.clock())
                if n == len(s["persons"]):
                    self._event(f"matched:{n}", "Person count matched (not identity verification)")
                if self.cfg.min_persons and s["occupancy"] < self.cfg.min_persons:
                    self._event("minimum_pending", "Waiting for configured minimum person count", "PENDING")
            else:
                s["exits"] += 1
                s["occupancy"] = s["entries"] - s["exits"]
                if s["occupancy"] < 0:
                    self.alert("UNMATCHED_EXIT", "Exit without recorded entry; occupancy is uncertain", review=True)
                visit_info = self.open_visits.pop(track, None)
                if visit_info:
                    visit, entered = visit_info
                    if visit["reliable"]:
                        visit.update(exit=utcnow(), duration=max(0, self.clock()-entered), exit_evidence=evidence)
                    else:
                        self._event("duration:" + event_key, "Individual stay duration uncertain", "REVIEW REQUIRED",
                                    reason="Camera-local continuity was lost")
                else:
                    self._event("duration:" + event_key, "Individual stay duration uncertain", "REVIEW REQUIRED",
                                reason="No continuous camera-local entry track")
                if s["occupancy"] == 0:
                    s["final_exit"] = utcnow()
            self.entry_wait = self.clock() if s["entries"] == 1 else self.entry_wait
            self._instruction()
            self._save()

    def vault_frame(self, visible_inside, visible_tracks, confirmed_inside=None):
        with self.lock:
            now = self.clock()
            confirmed_inside = visible_inside if confirmed_inside is None else confirmed_inside
            self.last_frames[self.cfg.vault_camera] = now
            self.visible[self.cfg.vault_camera] = visible_inside
            if confirmed_inside and self.current is None:
                self._start("Person already inside or missed entry")
                self.alert("UNKNOWN_INITIAL_OCCUPANCY", "Person visible inside without a confirmed entry", review=True)
            if self.current and confirmed_inside > max(0, self.current["occupancy"]):
                self.alert("VISIBLE_COUNT_MISMATCH", "Visible inside count exceeds confirmed occupancy", review=True)
            for track, (visit, _) in self.open_visits.items():
                if track in visible_tracks:
                    if now-visit.get("last_seen_mono", now) > self.cfg.continuity_seconds:
                        visit["reliable"] = False
                    visit["last_seen_mono"] = now
                elif now-visit.get("last_seen_mono", now) > self.cfg.continuity_seconds:
                    visit["reliable"] = False
            if visible_inside:
                self.empty_since = None

    def _tick_time(self):
        now = self.clock()
        dt = max(0, now-self.last_tick)
        self.last_tick = now
        if self.current:
            self.current["elapsed"] += dt
            if self.current["occupancy"] > 0:
                self.current["occupied_seconds"] += dt

    def tick(self):
        with self.lock:
            self._tick_time()
            now = self.clock()
            for camera in self.health:
                if now-self.last_frames.get(camera, -1e9) > self.cfg.stale_seconds:
                    self.health_changed(camera, False)
            s = self.current
            if not s:
                return
            if s["occupied_seconds"] >= self.cfg.max_vault_seconds:
                self.alert("EXTENDED_STAY", "Maximum vault occupancy duration exceeded")
            if now-self.capture_wait >= self.cfg.capture_timeout and any(not p["id_card"] or not p["face"] for p in s["persons"]):
                self.alert("CAPTURE_TIMEOUT", "Capture timeout; mandatory captures remain pending")
            if s["entries"] < len(s["persons"]) and now-self.entry_wait >= self.cfg.entry_timeout:
                self.alert("COUNT_DISCREPANCY", "Entrance and vault entry counts do not match")
            healthy = all(self.health.values()) and not self.cfg.readiness()
            empty = self.visible[self.cfg.vault_camera] == 0
            awaiting_person = s["entries"] < len(s["persons"]) and now-self.entry_wait < self.cfg.entry_timeout
            if s["entries"] > 0 and s["entries"] == s["exits"] and empty and healthy and not s["blocking"] and not awaiting_person:
                if self.empty_since is None:
                    self.empty_since = now
                if now-self.empty_since >= self.cfg.empty_seconds:
                    if s["entries"] < len(s["persons"]):
                        self.alert("COUNT_DISCREPANCY", "Session ended before all observed people entered")
                    self._close("SESSION_COMPLETED")
                    return
            else:
                self.empty_since = None
            if s["entries"] == 0 and empty and self.visible[self.cfg.entrance_camera] == 0 and healthy and not s["blocking"]:
                self.absent_since = now if self.absent_since is None else self.absent_since
                if now-self.absent_since >= self.cfg.cancel_seconds:
                    self._close("SESSION_CANCELLED")
                    return
            else:
                self.absent_since = None
            self._instruction()
            if now-self.last_checkpoint >= 1:
                self._save()
                self.last_checkpoint = now

    def _close(self, state):
        s = self.current
        s["state"], s["end"] = state, utcnow()
        if state == "SESSION_CANCELLED":
            s["compliance"] = "NOT APPLICABLE"
        else:
            for field, label in (("id_card", "ID card"), ("face", "Face")):
                if any(not p[field] for p in s["persons"]):
                    self.alert(f"FINAL_CAPTURE:{field}", f"{label} capture incomplete at session closure")
            if self.cfg.min_persons and s["entries"] < self.cfg.min_persons:
                self.alert("MIN_PERSONS", "Configured minimum person count not met")
            s["compliance"] = "REVIEW REQUIRED" if s["blocking"] else ("NON-COMPLIANT" if s["alerts"] else "COMPLIANT")
        self._event("closed", "Session completed" if state == "SESSION_COMPLETED" else "Session cancelled - NO ENTRY",
                    "DONE" if state == "SESSION_COMPLETED" else "CANCELLED")
        s["checklist"] = {
            "ID card capture": "DONE" if all(p["id_card"] for p in s["persons"]) and s["persons"] else "FAILED",
            "Face capture": "DONE" if all(p["face"] for p in s["persons"]) and s["persons"] else "FAILED",
            "Count validation": "DONE" if len(s["persons"]) == s["entries"] else "FAILED",
            "Exit confirmation": "DONE" if s["entries"] == s["exits"] and s["entries"] else "SKIPPED",
            "Session closure": "DONE" if state == "SESSION_COMPLETED" else "CANCELLED"}
        if state == "SESSION_CANCELLED":
            for step in ("ID card capture", "Face capture", "Count validation", "Exit confirmation"):
                s["checklist"][step] = "SKIPPED"
        self._save()
        self.last_closed = copy.deepcopy(s)
        self.current = None
        self.candidates.clear()
        self.associations.clear()
        self.last_people.clear()
        self.open_visits.clear()
        self.instruction = "SYSTEM READY - WAITING FOR PERSON"
        if self.on_closed:
            self.on_closed(copy.deepcopy(s))

    def resolve_review(self, actor, reason):
        """Admin closes an interrupted run for review; never invent entries/exits."""
        with self.lock:
            if not self.current or not self.current["blocking"]:
                raise ValueError("No interrupted session to finalize")
            self._event("manual_review", "Administrator finalized interrupted session", "REVIEW REQUIRED", reason=reason)
            self.store.audit(actor, "FINALIZE_REVIEW", self.current["id"] + ": " + reason)
            self._close("REVIEW_REQUIRED")

    def _instruction(self):
        s = self.current
        if not s:
            return
        previous_state = s["state"]
        if s["blocking"]:
            s["state"] = "REVIEW_REQUIRED"
        elif self.empty_since is not None:
            s["state"] = "VERIFYING_EMPTY"
        elif s["occupancy"] > 0:
            s["state"] = "EXIT_IN_PROGRESS" if s["exits"] else "VAULT_OCCUPIED"
        elif s["persons"] and all(p["id_card"] and p["face"] for p in s["persons"]):
            s["state"] = "WAITING_FOR_ENTRY"
        else:
            s["state"] = "CAPTURE_IN_PROGRESS"
        if s["state"] != previous_state:
            names = {"REVIEW_REQUIRED":"Session requires review", "VERIFYING_EMPTY":"Verifying empty vault",
                     "EXIT_IN_PROGRESS":"Exit monitoring", "VAULT_OCCUPIED":"Vault occupancy monitoring",
                     "WAITING_FOR_ENTRY":"Waiting for vault entry", "CAPTURE_IN_PROGRESS":"Person capture in progress"}
            self._event("state:"+uuid.uuid4().hex, names[s["state"]],
                        "REVIEW REQUIRED" if s["state"] == "REVIEW_REQUIRED" else "IN PROGRESS")
        if self.empty_since is not None:
            self.instruction = "All persons exited. Confirming empty vault."
        elif s["occupancy"] > 0:
            self.instruction = f"{s['occupancy']} person(s) remaining inside."
        else:
            pending = next((p for p in s["persons"] if not p["id_card"] or not p["face"]), None)
            if pending:
                if pending["id_card"]:
                    message = "ID card captured successfully. Please face the camera."
                elif pending["face"]:
                    message = "Face captured successfully. Please show your ID card."
                else:
                    message = "Please show your ID card and face."
                self.instruction = f"{pending['id']} - {message}"
            else:
                self.instruction = "All required captures completed. Waiting for vault entry."

    def snapshot(self):
        with self.lock:
            return dict(session=copy.deepcopy(self.current), last_closed=copy.deepcopy(self.last_closed),
                        instruction=self.instruction, cameras=dict(self.health), visible=dict(self.visible))
