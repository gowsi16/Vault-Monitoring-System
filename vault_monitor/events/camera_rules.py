"""Per-camera rules. Each worker owns its timers, shared definitions are immutable."""
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..models.schemas import AlertCategory, AlertSeverity, CameraRole


class CameraRule(BaseModel, frozen=True, allow_inf_nan=False):
    id: str = Field(default_factory=lambda: uuid4().hex)
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    camera: int = Field(ge=1)
    role: Literal["VAULT_ROOM", "OUTSIDE_ROOM"]
    condition: Literal["Darkness", "Overexposure", "Blur", "Crowding", "Restricted presence"]
    roi: Literal["Frame", "Doorway", "Inside", "Outside"] = "Frame"
    confidence: float = Field(default=.6, ge=0, le=1)
    threshold: float = Field(default=1, gt=0)
    seconds: float = Field(default=3, ge=0)
    repetitions: int = Field(default=3, ge=1)
    cooldown: float = Field(default=30, ge=0)
    severity: AlertSeverity = AlertSeverity.WARNING
    enabled: bool = True
    snapshot: bool = True

    @property
    def tamper(self):
        return self.condition in ("Darkness", "Overexposure", "Blur")

    def matches(self, frame, people, roi):
        h, w = frame.shape[:2]
        polygon = None
        if self.roi != "Frame":
            points = getattr(roi, {"Doorway": "polygon_points", "Inside": "inside_region",
                                   "Outside": "outside_region"}[self.roi])
            if len(points) < 3:
                return False
            polygon = np.array([(p.x*w, p.y*h) for p in points], np.int32)
        if not self.tamper:
            count = sum(p.confidence >= self.confidence and
                        (polygon is None or cv2.pointPolygonTest(
                            polygon, (float((p.bbox[0]+p.bbox[2])/2), float(p.bbox[3])), False) >= 0)
                        for p in people)
            return count >= self.threshold

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.condition == "Blur":
            gray = cv2.Laplacian(gray, cv2.CV_32F)
        if polygon is not None:
            mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [polygon], 1)
            gray = gray[mask > 0]
        if not gray.size:
            return False
        if self.condition == "Blur":
            return gray.var() <= self.threshold * (1-self.confidence)
        affected = gray <= self.threshold if self.condition == "Darkness" else gray >= self.threshold
        return affected.mean() >= self.confidence


class CameraPolicies:
    def __init__(self, db):
        self.db = db
        self.rules = tuple(CameraRule(**r) for r in db.get_setting("camera_rules", []))

    def save(self, rules):
        self.db.set_setting("camera_rules", [r.model_dump(mode="json") for r in rules])
        self.rules = tuple(rules)

    def mode(self, camera_id: int) -> str:
        return str(self.db.get_setting(f"camera_rule_mode_{int(camera_id)}", "Default") or "Default")

    def set_mode(self, camera_id: int, mode: str) -> None:
        value = "Custom" if str(mode).lower() == "custom" else "Default"
        self.db.set_setting(f"camera_rule_mode_{int(camera_id)}", value)

    def assigned(self, worker):
        if self.mode(worker.camera_id) != "Custom":
            return []
        return [r for r in self.rules if r.enabled and r.camera == worker.camera_id
                and r.role == worker.camera_role.value]

    def evaluate(self, worker, frame, people, roi, name, timestamp, now):
        if worker.camera_role not in (CameraRole.VAULT_ROOM, CameraRole.OUTSIDE_ROOM):
            return
        assigned = self.assigned(worker)
        if worker.policy_version != assigned:
            unchanged = {rule.id for rule in assigned if rule in (worker.policy_version or [])}
            worker.policy_state = {k: v for k, v in worker.policy_state.items() if k in unchanged}
            worker.policy_version = assigned
        for rule in assigned:
            start, hits, ready = worker.policy_state.get(rule.id, (now, 0, 0))
            if (rule.tamper and not worker._stage_enabled("camera_tampering")) or not rule.matches(frame, people, roi):
                worker.policy_state[rule.id] = (None, 0, ready)
                continue
            start = now if start is None else start
            hits += 1
            worker.policy_state[rule.id] = (start, hits, ready)
            if now < ready or hits < rule.repetitions or now-start < rule.seconds:
                continue
            path = None
            if rule.snapshot and worker._stage_enabled("snapshot_capture"):
                path = worker._save_tamper_evidence(frame, timestamp, rule.id)
            category = AlertCategory.CAMERA_TAMPERING if rule.tamper else AlertCategory.UNAUTHORIZED_ACCESS
            message = f"{rule.role} | {rule.condition} | {rule.roi} | {rule.description}"
            self.db.create_security_event(
                camera_role=rule.role, alert_category=category,
                alerts_enabled=worker.alert_manager.thresholds.alerts_enabled,
                on_alert=worker.alert_manager.notify,
                rule_id=rule.id, rule_name=rule.name, activity_type=rule.condition,
                description=message, severity=rule.severity.value, camera_id=rule.camera,
                camera_name=name, run_id=worker._run_id, detection_time=timestamp,
                evidence_path=path, event_status="New")
            worker.policy_state[rule.id] = (None, 0, now+rule.cooldown)
            if rule.tamper:
                worker.tamper_until = now + max(1., rule.cooldown)
