"""Database Manager — persistence, encrypted credentials, transactions, and startup recovery."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import desc, text
from sqlalchemy.orm import Session

from vault_monitor.models.schemas import (
    AlertCategory,
    AlertOut,
    AlertSeverity,
    Camera2LinesSchema,
    CameraConfigIn,
    CameraConfigOut,
    CameraRole,
    EventOut,
    EventStatus,
    EventType,
    MonitoringRunOut,
    PolygonPoint,
    PolygonROISchema,
    RFIDCardIn,
    RFIDVerificationStatus,
    ROIConfigSchema,
    SessionOut,
    SessionStatus,
    SnapshotOut,
    VirtualLineSchema,
)
from vault_monitor.security import (
    CredentialCipher,
    build_rtsp_url,
    mask_rtsp_url,
    strip_rtsp_credentials,
)
from .db import (
    AlertModel,
    ApplicationSettingModel,
    CameraModel,
    MonitoringRunModel,
    MonitoringSessionModel,
    PersonEventModel,
    RFIDCardModel,
    RFIDEventModel,
    ROIConfigurationModel,
    SnapshotModel,
    create_db_session_factory,
)

_EVENT_TYPE_ALIASES = {
    "ENTRY_ATTEMPT": EventType.OUTSIDE_ARRIVAL,
    "OUTSIDE ARRIVAL": EventType.OUTSIDE_ARRIVAL,
    "OUTSIDE ENTRY": EventType.OUTSIDE_ENTRY,
    "OUTSIDE_ENTRY": EventType.OUTSIDE_ENTRY,
    "OUTSIDE EXIT": EventType.OUTSIDE_EXIT,
    "OUTSIDE_EXIT": EventType.OUTSIDE_EXIT,
    "VAULT_ENTRY": EventType.VAULT_ENTRY,
    "VAULT ENTRY": EventType.VAULT_ENTRY,
    "VAULT_EXIT": EventType.VAULT_EXIT,
    "VAULT EXIT": EventType.VAULT_EXIT,
}

_SESSION_STATUS_ALIASES = {
    "ACTIVE": SessionStatus.INSIDE.value,
    "COMPLETED": SessionStatus.EXITED.value,
    "NEEDS_RECONCILIATION": SessionStatus.INCOMPLETE.value,
}


def _normalize_event_type(raw: str) -> EventType:
    if raw in _EVENT_TYPE_ALIASES:
        return _EVENT_TYPE_ALIASES[raw]
    return EventType(raw)


def _normalize_session_status(raw: str) -> str:
    return _SESSION_STATUS_ALIASES.get(raw, raw)


class DatabaseManager:
    """Thread-safe SQLite database manager for cameras, ROIs, events, sessions, snapshots, alerts, and settings."""

    def __init__(self, db_path: Path, cipher: CredentialCipher) -> None:
        self.db_path = db_path
        self.cipher = cipher
        self._session_factory = create_db_session_factory(db_path)
        self._lock = threading.RLock()
        self._seed_defaults()

    def _session(self) -> Session:
        return self._session_factory()

    def _seed_defaults(self) -> None:
        with self._lock, self._session() as db:
            defaults = [
                (1, "Camera 1 - Outside Room", CameraRole.OUTSIDE_ROOM.value, "POLYGON"),
                (2, "Camera 2 - Inside Vault Room", CameraRole.VAULT_ROOM.value, "DUAL_LINES"),
            ]
            for cam_id, name, role, roi_type in defaults:
                if db.get(CameraModel, cam_id) is None:
                    db.add(
                        CameraModel(
                            id=cam_id,
                            name=name,
                            role=role,
                            ip_address="",
                            rtsp_url="",
                            username_enc="",
                            password_enc="",
                            resolution_width=1280,
                            resolution_height=720,
                            fps=15,
                            connection_timeout_sec=5.0,
                            enabled=True,
                        )
                    )
                if db.get(ROIConfigurationModel, cam_id) is None:
                    db.add(
                        ROIConfigurationModel(
                            camera_id=cam_id,
                            roi_type=roi_type,
                            polygon_points_json="[]",
                            entry_line_json="",
                            exit_line_json="",
                            entry_direction_dx=0.0,
                            entry_direction_dy=1.0,
                            locked=False,
                            reference_width=1280,
                            reference_height=720,
                        )
                    )
            db.commit()

    # ---------- Cameras ----------

    def get_cameras(self) -> list[CameraConfigOut]:
        with self._lock, self._session() as db:
            rows = db.query(CameraModel).order_by(CameraModel.id).all()
            return [self._camera_to_out(row) for row in rows]

    def get_camera(self, camera_id: int) -> CameraConfigOut | None:
        with self._lock, self._session() as db:
            row = db.get(CameraModel, camera_id)
            return self._camera_to_out(row) if row else None

    def get_camera_resolved_rtsp(self, camera_id: int) -> dict[str, Any] | None:
        with self._lock, self._session() as db:
            row = db.get(CameraModel, camera_id)
            if not row:
                return None
            username = self.cipher.decrypt(row.username_enc)
            password = self.cipher.decrypt(row.password_enc)
            full_url = build_rtsp_url(
                rtsp_url=row.rtsp_url,
                ip_address=row.ip_address,
                username=username,
                password=password,
            )
            return {
                "id": row.id,
                "name": row.name,
                "role": CameraRole(row.role),
                "ip_address": row.ip_address,
                "rtsp_url": full_url,
                "rtsp_url_masked": mask_rtsp_url(full_url),
                "resolution_width": row.resolution_width,
                "resolution_height": row.resolution_height,
                "fps": row.fps,
                "connection_timeout_sec": row.connection_timeout_sec,
                "enabled": row.enabled,
            }

    def save_camera(self, cfg: CameraConfigIn) -> CameraConfigOut:
        with self._lock, self._session() as db:
            row = db.get(CameraModel, cfg.id)
            clean_url, url_user, url_pass = strip_rtsp_credentials(cfg.rtsp_url)
            eff_user = cfg.username.strip() or url_user
            eff_pass = cfg.password if cfg.password else url_pass

            if row is None:
                row = CameraModel(id=cfg.id, name=cfg.name, role=cfg.role.value)
                db.add(row)

            row.name = cfg.name.strip()
            row.role = cfg.role.value
            row.ip_address = cfg.ip_address.strip()
            row.rtsp_url = clean_url
            row.username_enc = self.cipher.encrypt(eff_user)
            if eff_pass:
                row.password_enc = self.cipher.encrypt(eff_pass)
            elif not cfg.keep_existing_password:
                row.password_enc = ""
            row.resolution_width = cfg.resolution_width
            row.resolution_height = cfg.resolution_height
            row.fps = cfg.fps
            row.connection_timeout_sec = cfg.connection_timeout_sec
            row.enabled = cfg.enabled
            row.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(row)
            return self._camera_to_out(row)

    def _camera_to_out(self, row: CameraModel) -> CameraConfigOut:
        username = self.cipher.decrypt(row.username_enc)
        password = self.cipher.decrypt(row.password_enc)
        full_url = build_rtsp_url(row.rtsp_url, row.ip_address, username, password)
        return CameraConfigOut(
            id=row.id,
            name=row.name,
            role=CameraRole(row.role),
            ip_address=row.ip_address,
            rtsp_url_masked=mask_rtsp_url(full_url),
            username=username,
            has_password=bool(password),
            resolution_width=row.resolution_width,
            resolution_height=row.resolution_height,
            fps=row.fps,
            connection_timeout_sec=row.connection_timeout_sec,
            enabled=row.enabled,
        )

    # ---------- ROI Configurations (Camera 1 Polygon + Camera 2 Dual Lines) ----------

    def get_roi_config(self, camera_id: int) -> ROIConfigSchema:
        with self._lock, self._session() as db:
            row = db.get(ROIConfigurationModel, camera_id)
            if row is None:
                return ROIConfigSchema(
                    camera_id=camera_id,
                    roi_type="COMBINED",
                )
            raw_pts = json.loads(row.polygon_points_json or "[]")
            pts = [PolygonPoint(x=float(p["x"]), y=float(p["y"])) for p in raw_pts]
            inside_pts = [PolygonPoint(x=float(p["x"]), y=float(p["y"])) for p in json.loads(getattr(row, "inside_region_json", "[]") or "[]")]
            outside_pts = [PolygonPoint(x=float(p["x"]), y=float(p["y"])) for p in json.loads(getattr(row, "outside_region_json", "[]") or "[]")]
            entry_line = VirtualLineSchema(**json.loads(row.entry_line_json)) if row.entry_line_json else None
            exit_line = VirtualLineSchema(**json.loads(row.exit_line_json)) if row.exit_line_json else None
            outer_line = VirtualLineSchema(**json.loads(row.outer_line_json)) if getattr(row, "outer_line_json", "") else None
            inner_line = VirtualLineSchema(**json.loads(row.inner_line_json)) if getattr(row, "inner_line_json", "") else None
            return ROIConfigSchema(
                camera_id=row.camera_id,
                roi_type=row.roi_type,
                polygon_points=pts,
                inside_region=inside_pts,
                outside_region=outside_pts,
                entry_line=entry_line,
                exit_line=exit_line,
                outer_line=outer_line,
                inner_line=inner_line,
                entry_direction_dx=row.entry_direction_dx,
                entry_direction_dy=row.entry_direction_dy,
                locked=row.locked,
                reference_width=row.reference_width,
                reference_height=row.reference_height,
                updated_at=row.updated_at,
            )

    def save_roi_config(self, cfg: ROIConfigSchema) -> ROIConfigSchema:
        with self._lock, self._session() as db:
            row = db.get(ROIConfigurationModel, cfg.camera_id)
            if row is None:
                row = ROIConfigurationModel(camera_id=cfg.camera_id)
                db.add(row)
            row.roi_type = cfg.roi_type
            row.polygon_points_json = json.dumps(
                [{"x": round(p.x, 6), "y": round(p.y, 6)} for p in cfg.polygon_points]
            )
            row.inside_region_json = json.dumps(
                [{"x": round(p.x, 6), "y": round(p.y, 6)} for p in cfg.inside_region]
            )
            row.outside_region_json = json.dumps(
                [{"x": round(p.x, 6), "y": round(p.y, 6)} for p in cfg.outside_region]
            )
            row.entry_line_json = json.dumps(cfg.entry_line.model_dump()) if cfg.entry_line else ""
            row.exit_line_json = json.dumps(cfg.exit_line.model_dump()) if cfg.exit_line else ""
            row.outer_line_json = json.dumps(cfg.outer_line.model_dump()) if cfg.outer_line else ""
            row.inner_line_json = json.dumps(cfg.inner_line.model_dump()) if cfg.inner_line else ""
            row.entry_direction_dx = float(cfg.entry_direction_dx)
            row.entry_direction_dy = float(cfg.entry_direction_dy)
            row.locked = bool(cfg.locked)
            row.reference_width = int(cfg.reference_width)
            row.reference_height = int(cfg.reference_height)
            row.updated_at = datetime.utcnow()
            db.commit()
            return self.get_roi_config(cfg.camera_id)

    def get_polygon(self, camera_id: int) -> PolygonROISchema:
        cfg = self.get_roi_config(camera_id)
        return PolygonROISchema(
            camera_id=cfg.camera_id,
            points=cfg.polygon_points,
            entry_direction_dx=cfg.entry_direction_dx,
            entry_direction_dy=cfg.entry_direction_dy,
            locked=cfg.locked,
            reference_width=cfg.reference_width,
            reference_height=cfg.reference_height,
            updated_at=cfg.updated_at,
        )

    def save_polygon(self, roi: PolygonROISchema) -> PolygonROISchema:
        existing = self.get_roi_config(roi.camera_id)
        existing.polygon_points = list(roi.points)
        has_lines = bool(existing.outer_line or existing.inner_line or existing.entry_line or existing.exit_line)
        existing.roi_type = "COMBINED" if (len(roi.points) >= 3 and has_lines) else ("POLYGON" if len(roi.points) >= 3 else ("DUAL_LINES" if has_lines else existing.roi_type))
        existing.entry_direction_dx = float(roi.entry_direction_dx)
        existing.entry_direction_dy = float(roi.entry_direction_dy)
        existing.locked = bool(roi.locked)
        existing.reference_width = int(roi.reference_width)
        existing.reference_height = int(roi.reference_height)
        saved = self.save_roi_config(existing)
        return PolygonROISchema(
            camera_id=saved.camera_id,
            points=saved.polygon_points,
            entry_direction_dx=saved.entry_direction_dx,
            entry_direction_dy=saved.entry_direction_dy,
            locked=saved.locked,
            reference_width=saved.reference_width,
            reference_height=saved.reference_height,
            updated_at=saved.updated_at,
        )

    def get_camera_lines(self, camera_id: int = 2) -> Camera2LinesSchema:
        cfg = self.get_roi_config(camera_id)
        return Camera2LinesSchema(
            camera_id=cfg.camera_id,
            entry_line=cfg.entry_line,
            exit_line=cfg.exit_line,
            outer_line=cfg.outer_line,
            inner_line=cfg.inner_line,
            locked=cfg.locked,
            reference_width=cfg.reference_width,
            reference_height=cfg.reference_height,
            updated_at=cfg.updated_at,
        )

    def save_camera_lines(self, lines: Camera2LinesSchema) -> Camera2LinesSchema:
        existing = self.get_roi_config(lines.camera_id)
        has_poly = len(existing.polygon_points) >= 3
        has_lines = bool(lines.outer_line or lines.inner_line or lines.entry_line or lines.exit_line)
        existing.roi_type = "COMBINED" if (has_poly and has_lines) else ("DUAL_LINES" if has_lines else ("POLYGON" if has_poly else existing.roi_type))
        existing.entry_line = lines.entry_line
        existing.exit_line = lines.exit_line
        existing.outer_line = lines.outer_line
        existing.inner_line = lines.inner_line
        existing.locked = lines.locked
        existing.reference_width = lines.reference_width
        existing.reference_height = lines.reference_height
        saved = self.save_roi_config(existing)
        return Camera2LinesSchema(
            camera_id=saved.camera_id,
            entry_line=saved.entry_line,
            exit_line=saved.exit_line,
            outer_line=saved.outer_line,
            inner_line=saved.inner_line,
            locked=saved.locked,
            reference_width=saved.reference_width,
            reference_height=saved.reference_height,
            updated_at=saved.updated_at,
        )

    # ---------- Person Events & Snapshots (Transactional) ----------

    def create_event(
        self,
        camera_id: int,
        camera_name: str,
        track_id: int,
        event_type: EventType,
        event_status: EventStatus,
        timestamp: datetime,
        detection_confidence: float,
        full_body_validated: bool = True,
        validation_notes: str = "",
        snapshot_path: str | None = None,
        rfid_tag_id: str | None = None,
        rfid_verification_status: RFIDVerificationStatus = RFIDVerificationStatus.NOT_APPLICABLE,
        session_id: int | None = None,
        dedup_key: str | None = None,
        run_id: int | None = None,
    ) -> EventOut | None:
        with self._lock, self._session() as db:
            if dedup_key:
                existing = db.query(PersonEventModel).filter(PersonEventModel.dedup_key == dedup_key).first()
                if existing:
                    return None
            ev_date = timestamp.strftime("%Y-%m-%d")
            row = PersonEventModel(
                camera_id=camera_id,
                camera_name=camera_name,
                track_id=track_id,
                event_type=event_type.value,
                event_status=event_status.value,
                event_date=ev_date,
                timestamp=timestamp,
                detection_confidence=float(detection_confidence),
                full_body_validated=bool(full_body_validated),
                validation_notes=validation_notes,
                snapshot_path=snapshot_path,
                session_id=session_id,
                run_id=run_id,
                rfid_tag_id=rfid_tag_id,
                rfid_verification_status=rfid_verification_status.value,
                dedup_key=dedup_key,
            )
            db.add(row)
            db.flush()

            if snapshot_path:
                snap = SnapshotModel(
                    event_id=row.id,
                    session_id=session_id,
                    run_id=run_id,
                    camera_id=camera_id,
                    camera_name=camera_name,
                    track_id=track_id,
                    event_type=event_type.value,
                    event_date=ev_date,
                    timestamp=timestamp,
                    file_path=snapshot_path,
                    confidence=float(detection_confidence),
                )
                db.add(snap)
                db.flush()
                row.snapshot_id = snap.id

            db.commit()
            db.refresh(row)
            return self._event_to_out(row)

    def update_event(
        self,
        event_id: int,
        *,
        snapshot_path: str | None = None,
        rfid_tag_id: str | None = None,
        rfid_verification_status: RFIDVerificationStatus | None = None,
        session_id: int | None = None,
        event_status: EventStatus | None = None,
        validation_notes: str | None = None,
    ) -> EventOut | None:
        with self._lock, self._session() as db:
            row = db.get(PersonEventModel, event_id)
            if not row:
                return None
            if snapshot_path is not None:
                row.snapshot_path = snapshot_path
            if rfid_tag_id is not None:
                row.rfid_tag_id = rfid_tag_id
            if rfid_verification_status is not None:
                row.rfid_verification_status = rfid_verification_status.value
            if session_id is not None:
                row.session_id = session_id
                if row.snapshot_id:
                    snap = db.get(SnapshotModel, row.snapshot_id)
                    if snap:
                        snap.session_id = session_id
            if event_status is not None:
                row.event_status = event_status.value
            if validation_notes is not None:
                row.validation_notes = validation_notes
            db.commit()
            db.refresh(row)
            return self._event_to_out(row)

    def get_event(self, event_id: int) -> EventOut | None:
        with self._lock, self._session() as db:
            row = db.get(PersonEventModel, event_id)
            return self._event_to_out(row) if row else None

    def identify_crossing(self, event_id: int, label: str, similarity: float, session: SessionOut | None) -> None:
        """Refresh the existing crossing and its alerts after a short identity delay."""
        with self._lock, self._session() as db:
            event = db.get(PersonEventModel, event_id)
            if not event:
                return
            event.validation_notes = (event.validation_notes or "").replace(
                " | UNCERTAIN |", f" | {label} | score {similarity:.2f} |")
            for alert in db.query(AlertModel).filter_by(event_id=event_id):
                if alert.category in (AlertCategory.VAULT_ENTRY.value, AlertCategory.VAULT_EXIT.value):
                    alert.title = alert.title.replace("Unknown", label, 1)
                    alert.message = alert.message.replace("Unknown", label, 1)
                    if session and session.exit_event_id == event_id:
                        alert.session_id = session.id
                        alert.message = alert.message.replace(
                            "(no matched entry)", f"(Dwell {session.duration_seconds:.1f}s)")
                elif (alert.category == AlertCategory.INCOMPLETE_SESSION.value
                      and session and session.exit_event_id == event_id):
                    alert.session_id = session.id
                    alert.title = "Exit matched to entry"
                    alert.message = f"{label} matched to session #{session.id} after verification."
                    alert.severity = AlertSeverity.INFO.value
            db.commit()

    def list_events(
        self,
        camera_id: int | None = None,
        event_type: str | None = None,
        event_status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        track_id: int | None = None,
        run_id: int | None = None,
        limit: int = 200,
    ) -> list[EventOut]:
        with self._lock, self._session() as db:
            q = db.query(PersonEventModel)
            if camera_id is not None:
                q = q.filter(PersonEventModel.camera_id == camera_id)
            if event_type:
                q = q.filter(PersonEventModel.event_type == event_type)
            if event_status:
                q = q.filter(PersonEventModel.event_status == event_status)
            if date_from:
                q = q.filter(PersonEventModel.event_date >= date_from)
            if date_to:
                q = q.filter(PersonEventModel.event_date <= date_to)
            if track_id is not None:
                q = q.filter(PersonEventModel.track_id == track_id)
            if run_id is not None:
                q = q.filter(PersonEventModel.run_id == run_id)
            rows = q.order_by(desc(PersonEventModel.timestamp), desc(PersonEventModel.id)).limit(limit).all()
            return [self._event_to_out(r) for r in rows]

    def get_today_event_counts(self, day_str: str | None = None, run_id: int | None = None) -> dict[str, int]:
        today = day_str or datetime.utcnow().strftime("%Y-%m-%d")
        with self._lock, self._session() as db:
            q = db.query(PersonEventModel.event_type).filter(
                PersonEventModel.event_status == EventStatus.CONFIRMED.value
            )
            if run_id is not None:
                q = q.filter(PersonEventModel.run_id == run_id)
            else:
                q = q.filter(PersonEventModel.event_date == today)
            rows = q.all()
            arrivals = 0
            outside_entries = 0
            outside_exits = 0
            entries = 0
            exits = 0
            for (etype,) in rows:
                norm = _normalize_event_type(etype)
                if norm == EventType.OUTSIDE_ARRIVAL:
                    arrivals += 1
                elif norm == EventType.OUTSIDE_ENTRY:
                    outside_entries += 1
                elif norm == EventType.OUTSIDE_EXIT:
                    outside_exits += 1
                elif norm == EventType.VAULT_ENTRY:
                    entries += 1
                elif norm == EventType.VAULT_EXIT:
                    exits += 1
            return {
                "outside_arrivals_today": arrivals,
                "outside_entries_today": outside_entries,
                "outside_exits_today": outside_exits,
                "vault_entries_today": entries,
                "vault_exits_today": exits,
            }

    def list_snapshots(
        self,
        date_from: str | None = None,
        date_to: str | None = None,
        camera_id: int | None = None,
        event_type: str | None = None,
        track_id: int | None = None,
        run_id: int | None = None,
        limit: int = 300,
    ) -> list[SnapshotOut]:
        with self._lock, self._session() as db:
            q = db.query(SnapshotModel)
            if date_from:
                q = q.filter(SnapshotModel.event_date >= date_from)
            if date_to:
                q = q.filter(SnapshotModel.event_date <= date_to)
            if camera_id is not None:
                q = q.filter(SnapshotModel.camera_id == camera_id)
            if event_type:
                q = q.filter(SnapshotModel.event_type == event_type)
            if track_id is not None:
                q = q.filter(SnapshotModel.track_id == track_id)
            if run_id is not None:
                q = q.filter(SnapshotModel.run_id == run_id)
            rows = q.order_by(desc(SnapshotModel.timestamp), desc(SnapshotModel.id)).limit(limit).all()
            return [
                SnapshotOut(
                    id=r.id,
                    event_id=r.event_id,
                    session_id=r.session_id,
                    camera_id=r.camera_id,
                    camera_name=r.camera_name,
                    track_id=r.track_id,
                    event_type=_normalize_event_type(r.event_type),
                    event_date=r.event_date,
                    timestamp=r.timestamp,
                    file_path=r.file_path,
                    confidence=r.confidence,
                    run_id=r.run_id,
                )
                for r in rows
            ]

    def _event_to_out(self, row: PersonEventModel) -> EventOut:
        return EventOut(
            id=row.id,
            camera_id=row.camera_id,
            camera_name=row.camera_name,
            track_id=row.track_id,
            event_type=_normalize_event_type(row.event_type),
            event_status=EventStatus(row.event_status),
            event_date=row.event_date,
            timestamp=row.timestamp,
            rfid_tag_id=row.rfid_tag_id,
            rfid_verification_status=RFIDVerificationStatus(row.rfid_verification_status),
            snapshot_id=row.snapshot_id,
            snapshot_path=row.snapshot_path,
            detection_confidence=row.detection_confidence,
            full_body_validated=row.full_body_validated,
            validation_notes=row.validation_notes,
            session_id=row.session_id,
            run_id=row.run_id,
        )

    # ---------- Monitoring Sessions (Transactional) ----------

    def entry_vectors(self, session_ids: list[int]) -> dict[int, list[float]]:
        """Keep appearance data out of session API responses and exports."""
        with self._lock, self._session() as db:
            rows = db.query(MonitoringSessionModel.id, MonitoringSessionModel.entry_osnet).filter(
                MonitoringSessionModel.id.in_(session_ids),
                MonitoringSessionModel.entry_osnet.isnot(None))
            return {sid: json.loads(vector) for sid, vector in rows}

    def bind_person(self, session_id: int, track: int, label: str, permanent_id: int | None = None,
                    entry_vector: list[float] | None = None) -> bool:
        """Never move an open visit onto another visit's track in this run."""
        with self._lock, self._session() as db:
            row = db.get(MonitoringSessionModel, session_id)
            active = (SessionStatus.INSIDE.value, SessionStatus.INCOMPLETE.value,
                      SessionStatus.FLAGGED.value)
            if not row or row.status not in active:
                return False
            conflict = db.query(MonitoringSessionModel.id).filter(
                MonitoringSessionModel.id != session_id,
                MonitoringSessionModel.camera_id == row.camera_id,
                MonitoringSessionModel.run_id == row.run_id,
                MonitoringSessionModel.track_id == track,
                MonitoringSessionModel.status.in_(active),
            ).first()
            if conflict:
                return False
            if permanent_id is not None:
                if row.permanent_person_id not in (None, permanent_id):
                    return False
                row.permanent_person_id = permanent_id
                if entry_vector and row.entry_osnet is None:
                    row.entry_osnet = json.dumps(entry_vector, allow_nan=False)
            row.track_id = track
            if label not in (row.notes or ""):
                row.notes = f"{label} | {row.notes or ''}".strip(" |")
            db.commit()
            return True

    def create_session(
        self,
        camera_id: int,
        track_id: int,
        entry_time: datetime,
        entry_event_id: int | None,
        entry_snapshot_path: str | None = None,
        outside_arrival_time: datetime | None = None,
        outside_snapshot_path: str | None = None,
        rfid_tag_id: str | None = None,
        employee_name: str | None = None,
        rfid_verification_status: RFIDVerificationStatus = RFIDVerificationStatus.NOT_APPLICABLE,
        run_id: int | None = None,
    ) -> SessionOut:
        with self._lock, self._session() as db:
            row = MonitoringSessionModel(
                camera_id=camera_id,
                track_id=track_id,
                run_id=run_id,
                outside_arrival_time=outside_arrival_time,
                outside_snapshot_path=outside_snapshot_path,
                entry_time=entry_time,
                entry_snapshot_path=entry_snapshot_path,
                status=SessionStatus.INSIDE.value,
                entry_event_id=entry_event_id,
                rfid_tag_id=rfid_tag_id,
                employee_name=employee_name,
                rfid_verification_status=rfid_verification_status.value,
            )
            db.add(row)
            db.flush()
            ev = db.get(PersonEventModel, entry_event_id) if entry_event_id else None
            if ev:
                ev.session_id = row.id
                if ev.snapshot_id:
                    snap = db.get(SnapshotModel, ev.snapshot_id)
                    if snap:
                        snap.session_id = row.id
            db.commit()
            db.refresh(row)
            return self._session_to_out(row)

    def complete_session(
        self,
        session_id: int,
        exit_time: datetime,
        exit_event_id: int,
        exit_snapshot_path: str | None = None,
    ) -> SessionOut | None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringSessionModel, session_id)
            if not row:
                return None
            row.exit_time = exit_time
            row.exit_event_id = exit_event_id
            row.exit_snapshot_path = exit_snapshot_path
            row.duration_seconds = max(0.0, (exit_time - row.entry_time).total_seconds())
            row.status = SessionStatus.EXITED.value
            ev = db.get(PersonEventModel, exit_event_id)
            if ev:
                ev.session_id = row.id
                if ev.snapshot_id:
                    snap = db.get(SnapshotModel, ev.snapshot_id)
                    if snap:
                        snap.session_id = row.id
            db.commit()
            db.refresh(row)
            return self._session_to_out(row)

    def flag_session_incomplete(self, session_id: int, reason: str, status: str = "INCOMPLETE") -> SessionOut | None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringSessionModel, session_id)
            if not row or row.status in (SessionStatus.EXITED.value, SessionStatus.RECONCILED.value):
                return None
            row.status = status
            if reason:
                row.notes = f"{row.notes} | {reason}".strip(" |")
            db.commit()
            db.refresh(row)
            return self._session_to_out(row)

    def update_session_rfid(
        self,
        session_id: int,
        rfid_tag_id: str | None,
        employee_name: str | None,
        status: RFIDVerificationStatus,
    ) -> SessionOut | None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringSessionModel, session_id)
            if not row:
                return None
            row.rfid_tag_id = rfid_tag_id
            row.employee_name = employee_name
            row.rfid_verification_status = status.value
            db.commit()
            db.refresh(row)
            return self._session_to_out(row)

    def mark_session_extended_alerted(self, session_id: int) -> None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringSessionModel, session_id)
            if row:
                row.extended_stay_alerted = True
                db.commit()

    def is_session_extended_alerted(self, session_id: int) -> bool:
        with self._lock, self._session() as db:
            row = db.get(MonitoringSessionModel, session_id)
            return bool(row.extended_stay_alerted) if row else False

    def reconcile_session(
        self,
        session_id: int,
        exit_time: datetime | None = None,
        target_status: str = SessionStatus.RECONCILED.value,
    ) -> SessionOut | None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringSessionModel, session_id)
            if not row:
                return None
            eff_exit = exit_time or datetime.utcnow()
            row.exit_time = eff_exit
            row.duration_seconds = max(0.0, (eff_exit - row.entry_time).total_seconds())
            row.status = target_status
            row.notes = f"{row.notes} | Manually reconciled".strip(" |")
            db.commit()
            db.refresh(row)
            return self._session_to_out(row)

    def list_sessions(
        self,
        status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        run_id: int | None = None,
        limit: int = 300,
    ) -> list[SessionOut]:
        with self._lock, self._session() as db:
            q = db.query(MonitoringSessionModel)
            if status:
                q = q.filter(MonitoringSessionModel.status == status)
            if date_from:
                start_dt = datetime.strptime(date_from, "%Y-%m-%d")
                q = q.filter(MonitoringSessionModel.entry_time >= start_dt)
            if date_to:
                end_dt = datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1)
                q = q.filter(MonitoringSessionModel.entry_time < end_dt)
            if run_id is not None:
                q = q.filter(MonitoringSessionModel.run_id == run_id)
            rows = q.order_by(desc(MonitoringSessionModel.entry_time), desc(MonitoringSessionModel.id)).limit(limit).all()
            return [self._session_to_out(r) for r in rows]

    def get_active_sessions(self, run_id: int | None = None) -> list[SessionOut]:
        """Return sessions still counted inside the vault (INSIDE, INCOMPLETE, FLAGGED)."""
        with self._lock, self._session() as db:
            q = db.query(MonitoringSessionModel).filter(
                MonitoringSessionModel.status.in_(
                    [
                        SessionStatus.INSIDE.value,
                        SessionStatus.INCOMPLETE.value,
                        SessionStatus.FLAGGED.value,
                    ]
                )
            )
            if run_id is not None:
                q = q.filter(MonitoringSessionModel.run_id == run_id)
            rows = q.order_by(MonitoringSessionModel.entry_time).all()
            return [self._session_to_out(r) for r in rows]

    def _session_to_out(self, row: MonitoringSessionModel) -> SessionOut:
        norm_status = _normalize_session_status(row.status)
        dur = row.duration_seconds
        if norm_status in (SessionStatus.INSIDE.value, SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value) and row.exit_time is None:
            dur = max(0.0, (datetime.utcnow() - row.entry_time).total_seconds())
        return SessionOut(
            id=row.id,
            permanent_person_id=row.permanent_person_id,
            person_label=f"Person {row.permanent_person_id}" if row.permanent_person_id else None,
            camera_id=row.camera_id,
            track_id=row.track_id,
            outside_arrival_time=row.outside_arrival_time,
            outside_snapshot_path=row.outside_snapshot_path,
            entry_time=row.entry_time,
            exit_time=row.exit_time,
            duration_seconds=dur,
            status=norm_status,
            entry_event_id=row.entry_event_id,
            exit_event_id=row.exit_event_id,
            entry_snapshot_path=row.entry_snapshot_path,
            exit_snapshot_path=row.exit_snapshot_path,
            notes=row.notes or "",
            rfid_tag_id=row.rfid_tag_id,
            employee_name=row.employee_name,
            rfid_verification_status=RFIDVerificationStatus(row.rfid_verification_status),
            run_id=row.run_id,
        )

    # ---------- Startup Recovery & Reconciliation ----------

    def recover_on_startup(self) -> dict[str, Any]:
        """Preserve active inside occupancy across restarts and flag stale/interrupted sessions."""
        with self._lock, self._session() as db:
            active_rows = (
                db.query(MonitoringSessionModel)
                .filter(
                    MonitoringSessionModel.status.in_(
                        [SessionStatus.INSIDE.value, SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value]
                    )
                )
                .order_by(MonitoringSessionModel.entry_time)
                .all()
            )
            stale_cutoff = datetime.utcnow() - timedelta(hours=12)
            stale_count = 0
            for sess in active_rows:
                if sess.entry_time < stale_cutoff and sess.status == SessionStatus.INSIDE.value:
                    sess.status = SessionStatus.INCOMPLETE.value
                    sess.notes = f"{sess.notes} | Flagged incomplete on restart (>12h)".strip(" |")
                    stale_count += 1
            db.commit()
            recovered_sessions = [self._session_to_out(r) for r in active_rows]
            return {
                "recovered_active_sessions": len(recovered_sessions),
                "stale_sessions_flagged": stale_count,
                "unresolved_events_flagged": 0,
                "sessions": recovered_sessions,
            }

    # ---------- RFID Cards & Events (Optional / Future Phase) ----------

    def upsert_rfid_card(self, card: RFIDCardIn) -> dict[str, Any]:
        with self._lock, self._session() as db:
            row = db.get(RFIDCardModel, card.tag_id.strip())
            if row is None:
                row = RFIDCardModel(
                    tag_id=card.tag_id.strip(),
                    employee_id=card.employee_id.strip(),
                    employee_name=card.employee_name.strip(),
                    department=card.department.strip(),
                    authorized=card.authorized,
                )
                db.add(row)
            else:
                row.employee_id = card.employee_id.strip()
                row.employee_name = card.employee_name.strip()
                row.department = card.department.strip()
                row.authorized = card.authorized
            db.commit()
            return self.get_rfid_card(card.tag_id) or {}

    def get_rfid_card(self, tag_id: str) -> dict[str, Any] | None:
        with self._lock, self._session() as db:
            row = db.get(RFIDCardModel, tag_id.strip())
            if not row:
                return None
            return {
                "tag_id": row.tag_id,
                "employee_id": row.employee_id,
                "employee_name": row.employee_name,
                "department": row.department,
                "authorized": row.authorized,
            }

    def list_rfid_cards(self) -> list[dict[str, Any]]:
        with self._lock, self._session() as db:
            rows = db.query(RFIDCardModel).order_by(RFIDCardModel.employee_name).all()
            return [
                {
                    "tag_id": r.tag_id,
                    "employee_id": r.employee_id,
                    "employee_name": r.employee_name,
                    "department": r.department,
                    "authorized": r.authorized,
                }
                for r in rows
            ]

    def seed_demo_rfid_cards(self) -> None:
        return

    def create_rfid_event(
        self,
        tag_id: str,
        reader_id: str,
        direction: str,
        timestamp: datetime,
        verification_status: RFIDVerificationStatus,
        matched_event_id: int | None = None,
        raw_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._session() as db:
            row = RFIDEventModel(
                tag_id=tag_id.strip(),
                reader_id=reader_id,
                direction=direction.upper(),
                timestamp=timestamp,
                matched_event_id=matched_event_id,
                verification_status=verification_status.value,
                raw_payload_json=json.dumps(raw_payload or {}),
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return self._rfid_event_to_dict(row)

    def update_rfid_event_match(
        self,
        rfid_event_id: int,
        matched_event_id: int,
        verification_status: RFIDVerificationStatus,
    ) -> None:
        with self._lock, self._session() as db:
            row = db.get(RFIDEventModel, rfid_event_id)
            if row:
                row.matched_event_id = matched_event_id
                row.verification_status = verification_status.value
                db.commit()

    def list_rfid_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._session() as db:
            rows = db.query(RFIDEventModel).order_by(desc(RFIDEventModel.timestamp), desc(RFIDEventModel.id)).limit(limit).all()
            return [self._rfid_event_to_dict(r) for r in rows]

    def _rfid_event_to_dict(self, row: RFIDEventModel) -> dict[str, Any]:
        return {
            "id": row.id,
            "tag_id": row.tag_id,
            "reader_id": row.reader_id,
            "direction": row.direction,
            "timestamp": row.timestamp,
            "matched_event_id": row.matched_event_id,
            "verification_status": row.verification_status,
        }

    # ---------- Alerts ----------

    def create_alert(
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
        timestamp: datetime | None = None,
        run_id: int | None = None,
    ) -> AlertOut:
        with self._lock, self._session() as db:
            row = AlertModel(
                timestamp=timestamp or datetime.utcnow(),
                camera_id=camera_id,
                category=category.value,
                severity=severity.value,
                title=title,
                message=message,
                event_id=event_id,
                session_id=session_id,
                run_id=run_id,
                track_id=track_id,
                rfid_tag_id=rfid_tag_id,
                acknowledged=False,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return self._alert_to_out(row)

    def list_alerts(
        self,
        acknowledged: bool | None = None,
        run_id: int | None = None,
        limit: int = 200,
    ) -> list[AlertOut]:
        with self._lock, self._session() as db:
            q = db.query(AlertModel)
            if acknowledged is not None:
                q = q.filter(AlertModel.acknowledged == acknowledged)
            if run_id is not None:
                q = q.filter(AlertModel.run_id == run_id)
            rows = q.order_by(desc(AlertModel.timestamp), desc(AlertModel.id)).limit(limit).all()
            return [self._alert_to_out(r) for r in rows]

    def acknowledge_alert(self, alert_id: int) -> bool:
        with self._lock, self._session() as db:
            row = db.get(AlertModel, alert_id)
            if not row:
                return False
            row.acknowledged = True
            db.commit()
            return True

    def _alert_to_out(self, row: AlertModel) -> AlertOut:
        return AlertOut(
            id=row.id,
            timestamp=row.timestamp,
            camera_id=row.camera_id,
            category=AlertCategory(row.category),
            severity=AlertSeverity(row.severity),
            title=row.title,
            message=row.message,
            event_id=row.event_id,
            session_id=row.session_id,
            track_id=row.track_id,
            rfid_tag_id=row.rfid_tag_id,
            acknowledged=row.acknowledged,
            run_id=row.run_id,
        )

    # ---------- Monitoring Runs (Separate Start/Stop Operator Sessions) ----------

    def _compute_run_counts(self, db: Session, run_id: int) -> dict[str, int]:
        rows = (
            db.query(PersonEventModel.event_type)
            .filter(
                PersonEventModel.run_id == run_id,
                PersonEventModel.event_status == EventStatus.CONFIRMED.value,
            )
            .all()
        )
        arr = out_in = out_out = v_in = v_out = 0
        for (etype,) in rows:
            norm = _normalize_event_type(etype)
            if norm == EventType.OUTSIDE_ARRIVAL:
                arr += 1
            elif norm == EventType.OUTSIDE_ENTRY:
                out_in += 1
            elif norm == EventType.OUTSIDE_EXIT:
                out_out += 1
            elif norm == EventType.VAULT_ENTRY:
                v_in += 1
            elif norm == EventType.VAULT_EXIT:
                v_out += 1
        inside = (
            db.query(MonitoringSessionModel)
            .filter(
                MonitoringSessionModel.run_id == run_id,
                MonitoringSessionModel.status.in_(
                    [SessionStatus.INSIDE.value, SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value]
                ),
            )
            .count()
        )
        return {
            "outside_arrivals_count": arr,
            "outside_entries_count": out_in,
            "outside_exits_count": out_out,
            "vault_entries_count": v_in,
            "vault_exits_count": v_out,
            "inside_count": inside,
        }

    def _run_to_out(self, db: Session, row: MonitoringRunModel) -> MonitoringRunOut:
        if row.status == "RUNNING":
            c = self._compute_run_counts(db, row.id)
            dur = max(0.0, (datetime.utcnow() - row.started_at).total_seconds())
            return MonitoringRunOut(
                id=row.id,
                name=row.name,
                started_at=row.started_at,
                stopped_at=row.stopped_at,
                duration_seconds=dur,
                status=row.status,
                outside_arrivals_count=c["outside_arrivals_count"],
                outside_entries_count=c["outside_entries_count"],
                outside_exits_count=c["outside_exits_count"],
                vault_entries_count=c["vault_entries_count"],
                vault_exits_count=c["vault_exits_count"],
                inside_count=c["inside_count"],
                notes=row.notes or "",
            )
        inside_rem = (
            db.query(MonitoringSessionModel)
            .filter(
                MonitoringSessionModel.run_id == row.id,
                MonitoringSessionModel.status.in_(
                    [SessionStatus.INSIDE.value, SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value]
                ),
            )
            .count()
        )
        return MonitoringRunOut(
            id=row.id,
            name=row.name,
            started_at=row.started_at,
            stopped_at=row.stopped_at,
            duration_seconds=row.duration_seconds,
            status=row.status,
            outside_arrivals_count=row.outside_arrivals_count,
            outside_entries_count=row.outside_entries_count,
            outside_exits_count=row.outside_exits_count,
            vault_entries_count=row.vault_entries_count,
            vault_exits_count=row.vault_exits_count,
            inside_count=inside_rem,
            notes=row.notes or "",
        )

    def start_monitoring_run(self, name: str | None = None, started_at: datetime | None = None) -> MonitoringRunOut:
        with self._lock, self._session() as db:
            ts = started_at or datetime.utcnow()
            # Ensure no previous run remains RUNNING — never merge runs
            running = db.query(MonitoringRunModel).filter(MonitoringRunModel.status == "RUNNING").all()
            for old in running:
                self._finalize_run_row(db, old, stopped_at=ts, note="Closed cleanly before starting new session")

            row = MonitoringRunModel(
                name=(name or "Session").strip() or "Session",
                started_at=ts,
                status="RUNNING",
            )
            db.add(row)
            db.flush()
            if not name:
                row.name = f"Session #{row.id}"
            db.commit()
            db.refresh(row)
            return self._run_to_out(db, row)

    def _finalize_run_row(
        self,
        db: Session,
        row: MonitoringRunModel,
        stopped_at: datetime,
        note: str = "",
    ) -> None:
        c = self._compute_run_counts(db, row.id)
        row.stopped_at = stopped_at
        row.duration_seconds = max(0.0, (stopped_at - row.started_at).total_seconds())
        row.status = "STOPPED"
        row.outside_arrivals_count = c["outside_arrivals_count"]
        row.outside_entries_count = c["outside_entries_count"]
        row.outside_exits_count = c["outside_exits_count"]
        row.vault_entries_count = c["vault_entries_count"]
        row.vault_exits_count = c["vault_exits_count"]
        if note:
            row.notes = f"{row.notes} | {note}".strip(" |")
        # Mark unexited INSIDE visits inside this run as INCOMPLETE so they stay isolated to this run
        open_visits = (
            db.query(MonitoringSessionModel)
            .filter(
                MonitoringSessionModel.run_id == row.id,
                MonitoringSessionModel.status == SessionStatus.INSIDE.value,
            )
            .all()
        )
        for v in open_visits:
            v.status = SessionStatus.INCOMPLETE.value
            v.notes = f"{v.notes} | Session stopped before exit".strip(" |")

    def stop_monitoring_run(
        self,
        run_id: int,
        stopped_at: datetime | None = None,
        note: str = "",
    ) -> MonitoringRunOut | None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringRunModel, run_id)
            if not row:
                return None
            if row.status == "RUNNING":
                self._finalize_run_row(db, row, stopped_at=stopped_at or datetime.utcnow(), note=note)
                db.commit()
                db.refresh(row)
            return self._run_to_out(db, row)

    def close_stale_running_runs(self, note: str = "Auto-stopped on startup") -> int:
        with self._lock, self._session() as db:
            running = db.query(MonitoringRunModel).filter(MonitoringRunModel.status == "RUNNING").all()
            now = datetime.utcnow()
            for row in running:
                self._finalize_run_row(db, row, stopped_at=now, note=note)
            db.commit()
            return len(running)

    def get_active_monitoring_run(self) -> MonitoringRunOut | None:
        with self._lock, self._session() as db:
            row = (
                db.query(MonitoringRunModel)
                .filter(MonitoringRunModel.status == "RUNNING")
                .order_by(desc(MonitoringRunModel.id))
                .first()
            )
            return self._run_to_out(db, row) if row else None

    def get_monitoring_run(self, run_id: int) -> MonitoringRunOut | None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringRunModel, run_id)
            return self._run_to_out(db, row) if row else None

    def list_monitoring_runs(
        self,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 200,
    ) -> list[MonitoringRunOut]:
        with self._lock, self._session() as db:
            q = db.query(MonitoringRunModel)
            if date_from:
                start_dt = datetime.strptime(date_from, "%Y-%m-%d")
                q = q.filter(MonitoringRunModel.started_at >= start_dt)
            if date_to:
                end_dt = datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1)
                q = q.filter(MonitoringRunModel.started_at < end_dt)
            rows = q.order_by(desc(MonitoringRunModel.id)).limit(limit).all()
            return [self._run_to_out(db, r) for r in rows]

    # ---------- Application Settings & DB Info ----------

    def set_setting(self, key: str, value: Any) -> None:
        with self._lock, self._session() as db:
            row = db.get(ApplicationSettingModel, key)
            payload = json.dumps(value)
            if row is None:
                row = ApplicationSettingModel(key=key, value_json=payload)
                db.add(row)
            else:
                row.value_json = payload
                row.updated_at = datetime.utcnow()
            db.commit()

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock, self._session() as db:
            row = db.get(ApplicationSettingModel, key)
            if row is None:
                return default
            try:
                return json.loads(row.value_json)
            except Exception:
                return default

    def get_db_stats(self) -> dict[str, Any]:
        with self._lock, self._session() as db:
            size_bytes = self.db_path.stat().st_size if self.db_path.is_file() else 0
            return {
                "db_path": str(self.db_path),
                "size_kb": round(size_bytes / 1024.0, 1),
                "events_count": db.query(PersonEventModel).count(),
                "sessions_count": db.query(MonitoringSessionModel).count(),
                "snapshots_count": db.query(SnapshotModel).count(),
                "alerts_count": db.query(AlertModel).count(),
            }

    def vacuum_database(self) -> None:
        with self._lock, self._session() as db:
            db.execute(text("VACUUM"))
            db.commit()
