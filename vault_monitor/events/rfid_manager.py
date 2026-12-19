"""Module 9: RFID Integration Manager — modular reader adapters, correlation, and verification."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from vault_monitor.database.manager import DatabaseManager
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.models.schemas import (
    AlertCategory,
    AlertSeverity,
    EventOut,
    EventType,
    RFIDCardIn,
    RFIDScanIn,
    RFIDVerificationStatus,
)

logger = logging.getLogger(__name__)


class RFIDReaderAdapter(Protocol):
    """Pluggable interface for hardware/software RFID event sources."""

    def poll_scans(self) -> list[RFIDScanIn]: ...


class FileDropRFIDAdapter:
    """Reads JSON-line RFID scan records appended by an external reader daemon or script."""

    def __init__(self, drop_file: Path) -> None:
        self.drop_file = drop_file
        self._offset = 0

    def poll_scans(self) -> list[RFIDScanIn]:
        if not self.drop_file.is_file():
            return []
        scans: list[RFIDScanIn] = []
        with self.drop_file.open("r", encoding="utf-8") as fh:
            fh.seek(self._offset)
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    scans.append(RFIDScanIn(**payload))
                except Exception:
                    logger.warning("Ignoring malformed RFID drop line: %s", line)
            self._offset = fh.tell()
        return scans


@dataclass
class _PendingCameraCheck:
    event_id: int
    camera_id: int
    event_type: EventType
    timestamp: datetime
    track_id: int
    session_id: int | None
    created_mono: float


@dataclass
class _BufferedRFIDScan:
    rfid_event_id: int
    tag_id: str
    direction: str
    timestamp: datetime
    employee_name: str | None
    authorized: bool
    known_card: bool
    matched: bool = False


class RFIDIntegrationManager:
    """Correlates hardware/demo RFID scans with camera crossing events without assuming visual identity."""

    def __init__(
        self,
        db: DatabaseManager,
        alert_manager: AlertManager,
        mode: str = "demo",
        match_window_seconds: int = 20,
    ) -> None:
        self.db = db
        self.alert_manager = alert_manager
        self.mode = mode
        self.match_window_seconds = max(2, int(match_window_seconds))
        self._lock = threading.Lock()
        self._recent_scans: list[_BufferedRFIDScan] = []
        self._pending_camera_events: dict[int, _PendingCameraCheck] = {}
        self._adapter: RFIDReaderAdapter | None = None
        if mode == "demo":
            self.db.seed_demo_rfid_cards()

    def set_mode(self, mode: str, adapter: RFIDReaderAdapter | None = None) -> None:
        with self._lock:
            self.mode = mode
            self._adapter = adapter
            if mode == "demo":
                self.db.seed_demo_rfid_cards()

    def set_match_window(self, seconds: int) -> None:
        with self._lock:
            self.match_window_seconds = max(2, int(seconds))

    def upsert_card(self, card: RFIDCardIn) -> dict[str, Any]:
        return self.db.upsert_rfid_card(card)

    def list_cards(self) -> list[dict[str, Any]]:
        return self.db.list_rfid_cards()

    def list_rfid_events(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.db.list_rfid_events(limit=limit)

    def poll_adapter(self) -> list[dict[str, Any]]:
        adapter = self._adapter
        if adapter is None:
            return []
        results = []
        for scan in adapter.poll_scans():
            results.append(self.register_rfid_scan(scan))
        return results

    def register_rfid_scan(self, scan: RFIDScanIn) -> dict[str, Any]:
        """Process an incoming RFID reader scan (from demo button, webhook API, or hardware adapter)."""
        ts = scan.timestamp or datetime.utcnow()
        direction = scan.direction.strip().upper()
        if direction not in ("ENTRY", "EXIT"):
            direction = "ENTRY"

        card = self.db.get_rfid_card(scan.tag_id)
        known_card = card is not None
        authorized = bool(card["authorized"]) if card else False
        employee_name = str(card["employee_name"]) if card else None

        initial_status = (
            RFIDVerificationStatus.PENDING
            if (known_card and authorized)
            else RFIDVerificationStatus.UNAUTHORIZED
        )
        rfid_row = self.db.create_rfid_event(
            tag_id=scan.tag_id,
            reader_id=scan.reader_id,
            direction=direction,
            timestamp=ts,
            verification_status=initial_status,
            raw_payload=scan.raw_payload,
        )

        if not known_card or not authorized:
            reason = "Unknown/unregistered RFID card" if not known_card else f"Revoked/unauthorized card ({employee_name})"
            self.alert_manager.emit_alert(
                category=AlertCategory.UNAUTHORIZED_ACCESS,
                severity=AlertSeverity.CRITICAL,
                title="Unauthorized RFID Access Attempt",
                message=f"Tag {scan.tag_id} scanned at {scan.reader_id} ({direction}): {reason}.",
                rfid_tag_id=scan.tag_id,
                timestamp=ts,
            )

        with self._lock:
            # First try matching any pending camera crossing event waiting for RFID
            best_event_id = self._find_best_pending_event_locked(ts, direction)
            if best_event_id is not None:
                pending = self._pending_camera_events.pop(best_event_id)
                final_status = self._evaluate_pair(
                    event_type=pending.event_type,
                    rfid_direction=direction,
                    authorized=(known_card and authorized),
                )
                self.db.update_event(
                    pending.event_id,
                    rfid_tag_id=scan.tag_id,
                    rfid_verification_status=final_status,
                )
                if pending.session_id is not None:
                    self.db.update_session_rfid(
                        pending.session_id,
                        rfid_tag_id=scan.tag_id,
                        employee_name=employee_name,
                        status=final_status,
                    )
                self.db.update_rfid_event_match(rfid_row["id"], pending.event_id, final_status)
                rfid_row["matched_event_id"] = pending.event_id
                rfid_row["verification_status"] = final_status.value
                self._emit_mismatch_if_needed(final_status, pending, scan.tag_id, direction, ts)
                return rfid_row

            # Otherwise buffer for upcoming camera crossing
            self._recent_scans.append(
                _BufferedRFIDScan(
                    rfid_event_id=rfid_row["id"],
                    tag_id=scan.tag_id,
                    direction=direction,
                    timestamp=ts,
                    employee_name=employee_name,
                    authorized=authorized,
                    known_card=known_card,
                )
            )
            self._prune_scans_locked(ts)
            return rfid_row

    def correlate_camera_event(self, event: EventOut, session_id: int | None = None) -> RFIDVerificationStatus:
        """Correlate a confirmed camera crossing event with buffered or incoming RFID scans."""
        if event.event_type not in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT, EventType.ENTRY_ATTEMPT):
            return RFIDVerificationStatus.NOT_APPLICABLE

        with self._lock:
            self._prune_scans_locked(event.timestamp)
            matched_scan = self._find_best_buffered_scan_locked(event.timestamp, event.event_type)
            if matched_scan is not None:
                matched_scan.matched = True
                status = self._evaluate_pair(
                    event_type=event.event_type,
                    rfid_direction=matched_scan.direction,
                    authorized=(matched_scan.known_card and matched_scan.authorized),
                )
                self.db.update_event(
                    event.id,
                    rfid_tag_id=matched_scan.tag_id,
                    rfid_verification_status=status,
                )
                if session_id is not None:
                    self.db.update_session_rfid(
                        session_id,
                        rfid_tag_id=matched_scan.tag_id,
                        employee_name=matched_scan.employee_name,
                        status=status,
                    )
                self.db.update_rfid_event_match(matched_scan.rfid_event_id, event.id, status)
                if status == RFIDVerificationStatus.MISMATCH:
                    self.alert_manager.emit_alert(
                        category=AlertCategory.RFID_MISMATCH,
                        severity=AlertSeverity.CRITICAL,
                        title="RFID Direction/Event Mismatch",
                        message=(
                            f"Camera detected {event.event_type.value} (track {event.track_id}), "
                            f"but RFID tag {matched_scan.tag_id} reported {matched_scan.direction}."
                        ),
                        camera_id=event.camera_id,
                        event_id=event.id,
                        track_id=event.track_id,
                        rfid_tag_id=matched_scan.tag_id,
                        timestamp=event.timestamp,
                    )
                elif status == RFIDVerificationStatus.UNAUTHORIZED:
                    self.alert_manager.emit_alert(
                        category=AlertCategory.UNAUTHORIZED_ACCESS,
                        severity=AlertSeverity.CRITICAL,
                        title="Unauthorized Entry With Invalid RFID",
                        message=f"Camera detected {event.event_type.value} matched to unauthorized tag {matched_scan.tag_id}.",
                        camera_id=event.camera_id,
                        event_id=event.id,
                        track_id=event.track_id,
                        rfid_tag_id=matched_scan.tag_id,
                        timestamp=event.timestamp,
                    )
                return status

            # No RFID yet — enqueue for time-window wait (only Camera 2 vault entry/exit requires strict RFID alert)
            if event.event_type in (EventType.VAULT_ENTRY, EventType.VAULT_EXIT):
                self._pending_camera_events[event.id] = _PendingCameraCheck(
                    event_id=event.id,
                    camera_id=event.camera_id,
                    event_type=event.event_type,
                    timestamp=event.timestamp,
                    track_id=event.track_id,
                    session_id=session_id,
                    created_mono=time.monotonic(),
                )
            return RFIDVerificationStatus.PENDING

    def check_pending_timeouts(self, now_mono: float | None = None) -> list[int]:
        """Flag confirmed vault crossings whose RFID verification window elapsed without a scan."""
        now_m = now_mono if now_mono is not None else time.monotonic()
        expired: list[_PendingCameraCheck] = []
        with self._lock:
            for eid, item in list(self._pending_camera_events.items()):
                if (now_m - item.created_mono) >= self.match_window_seconds:
                    expired.append(self._pending_camera_events.pop(eid))

        flagged_ids: list[int] = []
        for item in expired:
            self.db.update_event(
                item.event_id,
                rfid_verification_status=RFIDVerificationStatus.MISSING_RFID,
            )
            if item.session_id is not None:
                self.db.update_session_rfid(
                    item.session_id,
                    rfid_tag_id=None,
                    employee_name=None,
                    status=RFIDVerificationStatus.MISSING_RFID,
                )
            self.alert_manager.emit_alert(
                category=AlertCategory.MISSING_RFID,
                severity=AlertSeverity.CRITICAL,
                title="Missing RFID Verification",
                message=(
                    f"Confirmed {item.event_type.value} on Camera {item.camera_id} (track {item.track_id}) "
                    f"had no matching RFID scan within {self.match_window_seconds}s."
                ),
                camera_id=item.camera_id,
                event_id=item.event_id,
                track_id=item.track_id,
                timestamp=item.timestamp,
            )
            flagged_ids.append(item.event_id)
        return flagged_ids

    def _find_best_pending_event_locked(self, scan_ts: datetime, scan_direction: str) -> int | None:
        candidates: list[tuple[float, int]] = []
        for eid, item in self._pending_camera_events.items():
            dt = abs((scan_ts - item.timestamp).total_seconds())
            if dt <= self.match_window_seconds:
                # Prefer direction-aligned match first
                expected_dir = "ENTRY" if item.event_type in (EventType.VAULT_ENTRY, EventType.ENTRY_ATTEMPT) else "EXIT"
                penalty = 0.0 if expected_dir == scan_direction else 100.0
                candidates.append((dt + penalty, eid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    def _find_best_buffered_scan_locked(self, event_ts: datetime, event_type: EventType) -> _BufferedRFIDScan | None:
        expected_dir = "ENTRY" if event_type in (EventType.VAULT_ENTRY, EventType.ENTRY_ATTEMPT) else "EXIT"
        candidates: list[tuple[float, _BufferedRFIDScan]] = []
        for scan in self._recent_scans:
            if scan.matched:
                continue
            dt = abs((event_ts - scan.timestamp).total_seconds())
            if dt <= self.match_window_seconds:
                penalty = 0.0 if scan.direction == expected_dir else 100.0
                candidates.append((dt + penalty, scan))
        if not candidates:
            return None
        candidates.sort(key=lambda pair: pair[0])
        return candidates[0][1]

    def _prune_scans_locked(self, ref_ts: datetime) -> None:
        keep_window = max(60, self.match_window_seconds * 3)
        self._recent_scans = [
            s for s in self._recent_scans if not s.matched and abs((ref_ts - s.timestamp).total_seconds()) <= keep_window
        ]

    @staticmethod
    def _evaluate_pair(
        event_type: EventType,
        rfid_direction: str,
        authorized: bool,
    ) -> RFIDVerificationStatus:
        if not authorized:
            return RFIDVerificationStatus.UNAUTHORIZED
        expected_dir = "ENTRY" if event_type in (EventType.VAULT_ENTRY, EventType.ENTRY_ATTEMPT) else "EXIT"
        if rfid_direction != expected_dir:
            return RFIDVerificationStatus.MISMATCH
        return RFIDVerificationStatus.VERIFIED

    def _emit_mismatch_if_needed(
        self,
        status: RFIDVerificationStatus,
        pending: _PendingCameraCheck,
        tag_id: str,
        direction: str,
        ts: datetime,
    ) -> None:
        if status == RFIDVerificationStatus.MISMATCH:
            self.alert_manager.emit_alert(
                category=AlertCategory.RFID_MISMATCH,
                severity=AlertSeverity.CRITICAL,
                title="RFID Direction/Event Mismatch",
                message=(
                    f"Camera event {pending.event_type.value} (track {pending.track_id}) "
                    f"mismatched RFID tag {tag_id} ({direction})."
                ),
                camera_id=pending.camera_id,
                event_id=pending.event_id,
                track_id=pending.track_id,
                rfid_tag_id=tag_id,
                timestamp=ts,
            )
