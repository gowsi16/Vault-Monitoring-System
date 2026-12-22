"""Persistent configurable Rule Engine evaluating security policies & recording Suspicious Activity events."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from vault_monitor.models.schemas import AlertCategory, AlertSeverity


@dataclass
class RuleSettings:
    crowd_threshold: int = 5
    crowd_duration_seconds: float = 10.0
    maximum_occupancy: int = 0
    unknown_exit_enabled: bool = True
    camera_offline_enabled: bool = True
    excessive_dwell_seconds: float = 300.0
    unknown_person_enabled: bool = True
    low_reid_confidence_enabled: bool = True
    low_reid_threshold: float = 0.60
    identity_mismatch_enabled: bool = True
    unauthorized_entry_enabled: bool = True
    tailgating_enabled: bool = True
    tailgating_window_seconds: float = 3.0
    excessive_waiting_seconds: float = 60.0
    unusual_movement_enabled: bool = True


RULE_CATALOG: tuple[tuple[str, str, str, AlertCategory], ...] = (
    ("R-01", "Unknown Person Detection", "Unknown Person", AlertCategory.UNKNOWN_PERSON),
    ("R-02", "Low Re-ID Confidence Guard", "Low Re-ID Confidence", AlertCategory.LOW_REID_CONFIDENCE),
    ("R-03", "Identity Mismatch Check", "Identity Mismatch", AlertCategory.IDENTITY_MISMATCH),
    ("R-04", "Unauthorized Entry Check", "Unauthorized Entry", AlertCategory.UNAUTHORIZED_ACCESS),
    ("R-05", "Tailgating Window Policy", "Tailgating", AlertCategory.TAILGATING),
    ("R-06", "Excessive Outside Waiting", "Excessive Waiting", AlertCategory.EXCESSIVE_WAITING),
    ("R-07", "Excessive Vault Dwell Time", "Excessive Dwell Time", AlertCategory.EXTENDED_STAY),
    ("R-08", "Maximum occupancy limit", "Occupancy Limit Violation", AlertCategory.OCCUPANCY_MISMATCH),
    ("R-09", "Unusual Entry / Exit Pattern", "Unusual Entry / Exit", AlertCategory.UNUSUAL_MOVEMENT),
    ("R-10", "Camera Offline Watchdog", "Camera Offline", AlertCategory.CAMERA_DISCONNECTED),
    ("R-11", "Crowd Density Threshold", "Crowd Threshold", AlertCategory.CROWD_DETECTED),
)

_RULE_BY_ACTIVITY = {act: (rid, rname, cat) for rid, rname, act, cat in RULE_CATALOG}


class RuleEngine:
    """Evaluates security rules cleanly from actual live/DB observations without inventing events."""

    def __init__(self, db, alerts) -> None:
        self.db = db
        self.alerts = alerts
        saved = db.get_setting("rule_settings", {})
        self.settings = RuleSettings(
            **{k: v for k, v in (saved or {}).items() if k in RuleSettings.__dataclass_fields__}
        )
        self._lock = threading.Lock()
        self._recent_policy_keys: dict[str, float] = {}
        self._crowd_since: float | None = None
        self._outside_track_first_seen: dict[tuple[int, int, int], float] = {}

    def save(self, values: dict[str, Any]) -> RuleSettings:
        with self._lock:
            for key, value in values.items():
                if key in RuleSettings.__dataclass_fields__:
                    setattr(self.settings, key, value)
            self.db.set_setting("rule_settings", asdict(self.settings))
            return self.settings

    def record_policy_event(
        self,
        activity_type: str,
        description: str,
        *,
        severity: AlertSeverity = AlertSeverity.WARNING,
        run_id: int | None = None,
        person_id: int | None = None,
        person_label: str = "Unknown",
        camera_id: int | None = None,
        camera_name: str = "",
        track_id: int | None = None,
        evidence_path: str | None = None,
        detection_time: datetime | None = None,
        dedup_key: str | None = None,
        dedup_window_sec: float = 15.0,
    ):
        rule_id, rule_name, alert_cat = _RULE_BY_ACTIVITY.get(
            activity_type,
            ("R-99", activity_type, AlertCategory.UNAUTHORIZED_ACCESS),
        )
        now_m = time.monotonic()
        if dedup_key:
            with self._lock:
                prev = self._recent_policy_keys.get(dedup_key)
                if prev is not None and (now_m - prev) < dedup_window_sec:
                    return None
                self._recent_policy_keys[dedup_key] = now_m
                if len(self._recent_policy_keys) > 500:
                    cutoff = now_m - 600.0
                    self._recent_policy_keys = {k: v for k, v in self._recent_policy_keys.items() if v >= cutoff}

        ts = detection_time or datetime.utcnow()
        sec_ev = None
        if hasattr(self.db, "create_security_event"):
            sec_ev = self.db.create_security_event(
                rule_id=rule_id,
                rule_name=rule_name,
                activity_type=activity_type,
                description=description,
                severity=severity.value,
                run_id=run_id,
                person_id=person_id,
                person_label=person_label or "Unknown",
                camera_id=camera_id,
                camera_name=camera_name,
                track_id=track_id,
                detection_time=ts,
                evidence_path=evidence_path,
            )
        self.alerts.emit_alert(
            category=alert_cat,
            severity=severity,
            title=f"{rule_name}: {activity_type}",
            message=description,
            camera_id=camera_id,
            track_id=track_id,
            run_id=run_id,
            dedup_key=dedup_key,
            dedup_window_sec=dedup_window_sec,
            timestamp=ts,
        )
        return sec_ev

    def evaluate(
        self,
        occupancy: dict[str, Any],
        run_id: int | None = None,
        camera_id: int | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        now_dt = timestamp or datetime.utcnow()
        now_m = time.monotonic()
        eff_run = run_id if run_id is not None else occupancy.get("active_run_id")

        # R-08: Maximum Occupancy Violation
        count = int(occupancy.get("people_currently_inside", 0) or 0)
        if self.settings.maximum_occupancy > 0 and count > self.settings.maximum_occupancy:
            self.record_policy_event(
                "Occupancy Limit Violation",
                f"Vault occupancy reached {count}, exceeding limit {self.settings.maximum_occupancy}.",
                severity=AlertSeverity.CRITICAL,
                run_id=eff_run,
                camera_id=camera_id or 2,
                detection_time=now_dt,
                dedup_key=f"occupancy_limit_{eff_run}",
                dedup_window_sec=30.0,
            )

        # R-11: Crowd Threshold on outside/inside combined tracks
        outside_cnt = int(occupancy.get("outside_room_occupancy", 0) or 0)
        total_live = outside_cnt + int(occupancy.get("vault_visual_count", 0) or 0)
        if self.settings.crowd_threshold > 0 and total_live >= self.settings.crowd_threshold:
            if self._crowd_since is None:
                self._crowd_since = now_m
            elif (now_m - self._crowd_since) >= max(1.0, float(self.settings.crowd_duration_seconds)):
                self.record_policy_event(
                    "Crowd Threshold",
                    f"Detected {total_live} people continuously for >= {self.settings.crowd_duration_seconds:.0f}s (limit {self.settings.crowd_threshold}).",
                    severity=AlertSeverity.WARNING,
                    run_id=eff_run,
                    camera_id=camera_id or 1,
                    detection_time=now_dt,
                    dedup_key=f"crowd_{eff_run}",
                    dedup_window_sec=30.0,
                )
        else:
            self._crowd_since = None

        # R-07: Excessive Dwell Time (from active sessions inside vault)
        dwell_limit = float(self.settings.excessive_dwell_seconds or 0.0)
        if dwell_limit > 0:
            for sess in occupancy.get("active_sessions", []) or []:
                stay = (now_dt - sess.entry_time).total_seconds()
                if stay >= dwell_limit:
                    self.record_policy_event(
                        "Excessive Dwell Time",
                        f"{sess.person_label or f'Track {sess.track_id}'} stayed {int(stay)}s inside vault (limit {int(dwell_limit)}s).",
                        severity=AlertSeverity.WARNING,
                        run_id=eff_run,
                        person_id=sess.permanent_person_id,
                        person_label=sess.person_label or "Unknown",
                        camera_id=sess.camera_id,
                        track_id=sess.track_id,
                        evidence_path=sess.entry_snapshot_path,
                        detection_time=now_dt,
                        dedup_key=f"dwell_{sess.id}",
                        dedup_window_sec=120.0,
                    )

        # R-06: Excessive Outside Waiting
        wait_limit = float(self.settings.excessive_waiting_seconds or 0.0)
        seen_out: set[tuple[int, int, int]] = set()
        if wait_limit > 0:
            for t in occupancy.get("live_tracks_details", []) or []:
                cid = int(t.get("camera_id", 0))
                tid = int(t.get("track_id", 0))
                st = str(t.get("state", ""))
                if cid in getattr(self, "outside_ids", {1}) and st in ("OUTSIDE", "APPROACHING", "APPROACHING_ENTRY", "ENTERING_DOORWAY", "INSIDE_ZONE"):
                    key = (eff_run or 0, cid, tid)
                    seen_out.add(key)
                    first_m = self._outside_track_first_seen.setdefault(key, now_m)
                    if (now_m - first_m) >= wait_limit:
                        self.record_policy_event(
                            "Excessive Waiting",
                            f"Track {tid} waited near outside vault entrance for {int(now_m - first_m)}s.",
                            severity=AlertSeverity.WARNING,
                            run_id=eff_run,
                            camera_id=cid,
                            track_id=tid,
                            detection_time=now_dt,
                            dedup_key=f"wait_{eff_run}_{cid}_{tid}",
                            dedup_window_sec=60.0,
                        )
        for stale in [k for k in self._outside_track_first_seen if k not in seen_out]:
            self._outside_track_first_seen.pop(stale, None)
