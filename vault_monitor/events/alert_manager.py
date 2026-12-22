"""Module 11: Alert Manager — security alert creation, deduplication, persistence, and thresholds."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Callable

from vault_monitor.config import AlertThresholds
from vault_monitor.database.manager import DatabaseManager
from vault_monitor.models.schemas import AlertCategory, AlertOut, AlertSeverity

logger = logging.getLogger(__name__)


class AlertManager:
    """Manages generation, deduplication, acknowledgement, and live dispatch of security alerts."""

    def __init__(
        self,
        db: DatabaseManager,
        thresholds: AlertThresholds | None = None,
        on_alert: Callable[[AlertOut], None] | None = None,
    ) -> None:
        self.db = db
        self.thresholds = thresholds or AlertThresholds()
        self._on_alert = on_alert
        self._lock = threading.Lock()
        self._recent_keys: dict[str, float] = {}
        self._active_run_id: int | None = None

    def set_active_run(self, run_id: int | None) -> None:
        with self._lock:
            self._active_run_id = run_id
            if run_id is not None:
                self._recent_keys.clear()

    def update_thresholds(self, thresholds: AlertThresholds) -> None:
        with self._lock:
            self.thresholds = thresholds

    def set_callback(self, callback: Callable[[AlertOut], None] | None) -> None:
        self._on_alert = callback

    def emit_alert(
        self,
        category: AlertCategory,
        severity: AlertSeverity,
        title: str,
        message: str,
        camera_id: int | None = None,
        event_id: int | None = None,
        session_id: int | None = None,
        track_id: int | None = None,
        rfid_tag_id: str | None = None,
        dedup_key: str | None = None,
        dedup_window_sec: float = 10.0,
        timestamp: datetime | None = None,
        run_id: int | None = None,
    ) -> AlertOut | None:
        if not self.thresholds.alerts_enabled:
            return None
        if category in (AlertCategory.OUTSIDE_ARRIVAL, AlertCategory.OUTSIDE_ENTRY, AlertCategory.OUTSIDE_EXIT) and not self.thresholds.alert_on_outside_arrival:
            return None
        if category == AlertCategory.VAULT_ENTRY and not self.thresholds.alert_on_vault_entry:
            return None
        if category == AlertCategory.VAULT_EXIT and not self.thresholds.alert_on_vault_exit:
            return None
        if category in (AlertCategory.CAMERA_DISCONNECTED, AlertCategory.CAMERA_RECONNECTED) and not self.thresholds.alert_on_camera_events:
            return None
        if category in (AlertCategory.INCOMPLETE_SESSION, AlertCategory.TRACKING_INTERRUPTION) and not self.thresholds.alert_on_incomplete_session:
            return None

        now_m = time.monotonic()
        if dedup_key:
            with self._lock:
                last_ts = self._recent_keys.get(dedup_key)
                if last_ts is not None and (now_m - last_ts) < dedup_window_sec:
                    return None
                self._recent_keys[dedup_key] = now_m
                # Periodically prune old keys
                if len(self._recent_keys) > 500:
                    cutoff = now_m - 300.0
                    self._recent_keys = {k: v for k, v in self._recent_keys.items() if v >= cutoff}

        eff_run_id = run_id if run_id is not None else self._active_run_id
        alert = self.db.create_alert(
            category=category,
            severity=severity,
            title=title,
            message=message,
            camera_id=camera_id,
            event_id=event_id,
            session_id=session_id,
            track_id=track_id,
            rfid_tag_id=rfid_tag_id,
            timestamp=timestamp,
            run_id=eff_run_id,
        )
        logger.warning("[%s/%s] %s - %s", severity.value, category.value, title, message)
        self.notify(alert)
        return alert

    def notify(self, alert):
        if self._on_alert:
            try:
                self._on_alert(alert)
            except Exception:
                logger.exception("Alert callback failed")
        return alert

    def list_alerts(
        self,
        acknowledged: bool | None = None,
        run_id: int | None = None,
        limit: int = 200,
    ) -> list[AlertOut]:
        return self.db.list_alerts(acknowledged=acknowledged, run_id=run_id, limit=limit)

    def acknowledge(self, alert_id: int) -> bool:
        return self.db.acknowledge_alert(alert_id)
