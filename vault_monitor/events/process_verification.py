"""Persistent, non-blocking audit trail for the entrance/vault workflow."""
from datetime import datetime
from typing import Any

from vault_monitor.database.db import ProcessVerificationModel

STEPS = (
    "approaching_detected", "entrance_count_updated", "before_id_snapshot",
    "id_presentation_detected", "id_card_snapshot", "id_ocr_completed",
    "entry_movement_detected", "entry_confirmed", "inside_vault_detected",
    "dwell_monitoring_started", "exit_movement_detected", "exit_confirmed",
    "exit_snapshot", "exit_timestamp", "dwell_calculated",
)
STATUSES = {"DONE", "PENDING", "IN_PROGRESS", "FAILED", "SKIPPED"}


class ProcessVerificationService:
    def __init__(self, db):
        self.db = db

    def record(self, *, run_id=None, person_id=None, track_id=None, step: str,
               status: str, camera_id=None, timestamp: datetime | None = None,
               failure_reason: str = "") -> dict[str, Any]:
        if step not in STEPS:
            raise ValueError(f"Unknown process step: {step}")
        status = status.upper()
        if status not in STATUSES:
            raise ValueError(f"Unsupported process status: {status}")
        with self.db._lock, self.db._session() as session:
            row = ProcessVerificationModel(
                run_id=run_id, person_id=person_id, track_id=track_id,
                step=step, status=status, timestamp=timestamp or datetime.utcnow(),
                camera_id=camera_id, failure_reason=failure_reason or "",
            )
            session.add(row)
            session.commit()
            return {"id": row.id, "run_id": run_id, "person_id": person_id,
                    "track_id": track_id, "step": step, "status": status,
                    "timestamp": row.timestamp, "camera_id": camera_id,
                    "failure_reason": failure_reason or ""}

    def list_for_person(self, person_id: int, run_id: int | None = None) -> list[dict[str, Any]]:
        with self.db._lock, self.db._session() as session:
            q = session.query(ProcessVerificationModel).filter_by(person_id=int(person_id))
            if run_id is not None:
                q = q.filter_by(run_id=int(run_id))
            return [self._row(r) for r in q.order_by(ProcessVerificationModel.timestamp).all()]

    def list_for_run(self, run_id: int | None = None) -> list[dict[str, Any]]:
        with self.db._lock, self.db._session() as session:
            q = session.query(ProcessVerificationModel)
            if run_id is not None:
                q = q.filter_by(run_id=int(run_id))
            return [self._row(r) for r in q.order_by(ProcessVerificationModel.timestamp).all()]

    @staticmethod
    def _row(row):
        return {"id": row.id, "run_id": row.run_id, "person_id": row.person_id,
                "track_id": row.track_id, "step": row.step, "status": row.status,
                "timestamp": row.timestamp, "camera_id": row.camera_id,
                "failure_reason": row.failure_reason}
