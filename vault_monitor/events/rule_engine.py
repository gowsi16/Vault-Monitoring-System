"""Persistent configurable security rules independent from crossing decisions."""
from dataclasses import dataclass, asdict
from datetime import datetime
from vault_monitor.models.schemas import AlertCategory, AlertSeverity

@dataclass
class RuleSettings:
    crowd_threshold: int = 5
    crowd_duration_seconds: float = 10.0
    maximum_occupancy: int = 0
    unknown_exit_enabled: bool = True
    camera_offline_enabled: bool = True
    excessive_dwell_seconds: float = 300.0

class RuleEngine:
    def __init__(self, db, alerts):
        self.db, self.alerts = db, alerts
        saved = db.get_setting("rule_settings", {})
        self.settings = RuleSettings(**{k:v for k,v in saved.items() if k in RuleSettings.__dataclass_fields__})
    def save(self, values):
        for key,value in values.items():
            if key in RuleSettings.__dataclass_fields__:
                setattr(self.settings,key,value)
        self.db.set_setting("rule_settings", asdict(self.settings))
        return self.settings
    def evaluate(self, occupancy, run_id=None, camera_id=None, timestamp=None):
        count = int(occupancy.get("people_currently_inside", 0))
        if self.settings.maximum_occupancy and count > self.settings.maximum_occupancy:
            self.alerts.emit_alert(AlertCategory.OCCUPANCY_MISMATCH, AlertSeverity.WARNING,
                "Maximum occupancy exceeded", f"Vault occupancy is {count}, limit is {self.settings.maximum_occupancy}.",
                camera_id=camera_id, run_id=run_id, timestamp=timestamp,
                dedup_key=f"occupancy_limit_{run_id}", dedup_window_sec=30)
