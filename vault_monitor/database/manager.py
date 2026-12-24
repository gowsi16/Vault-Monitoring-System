"""Database Manager — persistence, encrypted credentials, transactions, and startup recovery."""

from __future__ import annotations

import json
import os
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
    CameraConnectionLogOut,
    CameraRole,
    CameraTamperingEventOut,
    EventOut,
    EventStatus,
    EventType,
    MonitoringRunOut,
    PolygonPoint,
    PolygonROISchema,
    RFIDCardIn,
    RFIDVerificationStatus,
    ROIConfigSchema,
    ROIZoneItem,
    SessionOut,
    SessionStatus,
    SnapshotOut,
    SuspiciousActivityEventOut,
    VirtualLineSchema,
    map_run_display_status,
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
    CameraConnectionLogModel,
    CameraModel,
    CameraTamperingEventModel,
    MonitoringRunModel,
    MonitoringSessionModel,
    PersonEventModel,
    RFIDCardModel,
    RFIDEventModel,
    ROIConfigurationModel,
    SecurityEventModel,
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
                (1, "Camera 01 - Inside Vault Room", CameraRole.VAULT_ROOM.value, "Vault Room Interior", "DUAL_LINES"),
                (2, "Camera 02 - Entrance Room", CameraRole.OUTSIDE_ROOM.value, "Vault Entrance Approach", "POLYGON"),
            ]
            for cam_id, name, role, location, roi_type in defaults:
                if db.get(CameraModel, cam_id) is None:
                    env_url = os.environ.get(f"VAULT_CAMERA{cam_id}_RTSP_URL", "").strip()
                    clean_url, env_user, env_pass = strip_rtsp_credentials(env_url)
                    db.add(
                        CameraModel(
                            id=cam_id,
                            name=name,
                            role=role,
                            location=location,
                            camera_type="RTSP IP Camera",
                            ip_address="",
                            rtsp_url=clean_url,
                            username_enc=self.cipher.encrypt(env_user) if env_user else "",
                            password_enc=self.cipher.encrypt(env_pass) if env_pass else "",
                            resolution_width=1280,
                            resolution_height=720,
                            fps=15,
                            connection_timeout_sec=5.0,
                            reconnect_interval_sec=3.0,
                            enabled=True,
                        )
                    )
                if db.get(ROIConfigurationModel, cam_id) is None:
                    db.add(
                        ROIConfigurationModel(
                            camera_id=cam_id,
                            roi_type=roi_type,
                            polygon_points_json="[]",
                            zones_json="[]",
                            entry_line_json="",
                            exit_line_json="",
                            entry_direction_dx=0.0,
                            entry_direction_dy=1.0,
                            locked=False,
                            reference_width=1280,
                            reference_height=720,
                        )
                    )
            # Migrate the original two-camera preset once. Custom camera roles
            # are left untouched; only the shipped legacy names are remapped.
            cam1, cam2 = db.get(CameraModel, 1), db.get(CameraModel, 2)
            if cam1 and cam2 and cam1.name == "Camera 01 - Outside Room" and cam2.name == "Camera 02 - Inside Vault Room":
                cam1.name, cam1.role, cam1.location = defaults[0][1], defaults[0][2], defaults[0][3]
                cam2.name, cam2.role, cam2.location = defaults[1][1], defaults[1][2], defaults[1][3]
            db.commit()

    # ---------- Cameras ----------

    def get_configured_camera_count(self) -> int:
        val = self.get_setting("camera_count", None)
        if val is None:
            return 2
        try:
            return max(1, min(64, int(val)))
        except Exception:
            return 2

    def set_configured_camera_count(self, count: int) -> int:
        cnt = max(1, min(64, int(count)))
        self.ensure_cameras_up_to(cnt)
        self.set_setting("camera_count", cnt)
        return cnt

    def ensure_cameras_up_to(self, count: int) -> None:
        cnt = max(1, min(64, int(count)))
        with self._lock, self._session() as db:
            for cam_id in range(1, cnt + 1):
                if db.get(CameraModel, cam_id) is None:
                    if cam_id == 1:
                        role, loc, rtype = CameraRole.VAULT_ROOM.value, "Inside Vault Room", "DUAL_LINES"
                    elif cam_id == 2:
                        role, loc, rtype = CameraRole.OUTSIDE_ROOM.value, "Entrance Room", "POLYGON"
                    else:
                        role, loc, rtype = CameraRole.GENERAL_MONITORING.value, f"Security Zone {cam_id:02d}", "COMBINED"
                    db.add(
                        CameraModel(
                            id=cam_id,
                            name=f"Camera {cam_id:02d}",
                            role=role,
                            location=loc,
                            camera_type="RTSP IP Camera",
                            ip_address="",
                            rtsp_url="",
                            username_enc="",
                            password_enc="",
                            resolution_width=1280,
                            resolution_height=720,
                            fps=15,
                            connection_timeout_sec=5.0,
                            reconnect_interval_sec=3.0,
                            enabled=True,
                        )
                    )
                if db.get(ROIConfigurationModel, cam_id) is None:
                    db.add(
                        ROIConfigurationModel(
                            camera_id=cam_id,
                            roi_type="COMBINED",
                            polygon_points_json="[]",
                            zones_json="[]",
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

    def get_cameras(self, only_configured: bool = False) -> list[CameraConfigOut]:
        with self._lock, self._session() as db:
            q = db.query(CameraModel).order_by(CameraModel.id)
            if only_configured:
                cnt = self.get_configured_camera_count()
                q = q.filter(CameraModel.id <= cnt)
            rows = q.all()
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
            env_url = os.environ.get(f"VAULT_CAMERA{camera_id}_RTSP_URL", "").strip()
            username = self.cipher.decrypt(row.username_enc)
            password = self.cipher.decrypt(row.password_enc)
            resolved_url = row.rtsp_url
            if not resolved_url and env_url:
                # Environment defaults are read-only fallbacks and never logged
                # or persisted, so credentials remain outside source control.
                row_url, env_user, env_pass = strip_rtsp_credentials(env_url)
                resolved_url = row_url
                username = env_user
                password = env_pass
            full_url = build_rtsp_url(
                rtsp_url=resolved_url,
                ip_address=row.ip_address,
                username=username,
                password=password,
            )
            return {
                "id": row.id,
                "name": row.name,
                "role": CameraRole(row.role),
                "location": getattr(row, "location", "") or "",
                "camera_type": getattr(row, "camera_type", "RTSP IP Camera") or "RTSP IP Camera",
                "ip_address": row.ip_address,
                "rtsp_url": full_url,
                "rtsp_url_masked": mask_rtsp_url(full_url),
                "resolution_width": row.resolution_width,
                "resolution_height": row.resolution_height,
                "fps": row.fps,
                "connection_timeout_sec": row.connection_timeout_sec,
                "reconnect_interval_sec": float(getattr(row, "reconnect_interval_sec", 3.0) or 3.0),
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
            row.location = (cfg.location or "").strip()
            row.camera_type = (cfg.camera_type or "RTSP IP Camera").strip()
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
            row.reconnect_interval_sec = float(getattr(cfg, "reconnect_interval_sec", 3.0) or 3.0)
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
            location=getattr(row, "location", "") or "",
            camera_type=getattr(row, "camera_type", "RTSP IP Camera") or "RTSP IP Camera",
            ip_address=row.ip_address,
            rtsp_url_masked=mask_rtsp_url(full_url),
            username=username,
            has_password=bool(password),
            resolution_width=row.resolution_width,
            resolution_height=row.resolution_height,
            fps=row.fps,
            connection_timeout_sec=row.connection_timeout_sec,
            reconnect_interval_sec=float(getattr(row, "reconnect_interval_sec", 3.0) or 3.0),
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
            raw_zones = json.loads(getattr(row, "zones_json", "[]") or "[]")
            zones = [ROIZoneItem(**z) for z in raw_zones]
            return ROIConfigSchema(
                camera_id=row.camera_id,
                roi_type=row.roi_type,
                polygon_points=pts,
                inside_region=inside_pts,
                outside_region=outside_pts,
                zones=zones,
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
            row.zones_json = json.dumps([z.model_dump() for z in getattr(cfg, "zones", [])])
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

    def save_general_snapshot(self, run, camera, name, timestamp, path, confidence):
        with self._lock, self._session() as db:
            db.add(SnapshotModel(run_id=run, camera_id=camera, camera_name=name, track_id=0,
                                 event_type=EventType.GENERAL_DETECTION.value,
                                 event_date=timestamp.strftime("%Y-%m-%d"), timestamp=timestamp,
                                 file_path=path, confidence=confidence))
            db.commit()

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
            original_entry_time=getattr(row, "original_entry_time", None),
            carried_over_from_visit_id=getattr(row, "carried_over_from_visit_id", None),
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

    def active_alert_count(self, run_id):
        with self._lock, self._session() as db:
            return db.query(AlertModel).filter_by(run_id=run_id, acknowledged=False).count()

    def acknowledge_alert(self, alert_id: int) -> bool:
        with self._lock, self._session() as db:
            row = db.get(AlertModel, alert_id)
            if not row:
                return False
            row.acknowledged = True
            if row.security_event_id:
                event = db.get(SecurityEventModel, row.security_event_id)
                if event and event.event_status == "New":
                    event.event_status = "Acknowledged"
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
            security_event_id=row.security_event_id,
            run_id=row.run_id,
        )

    # ---------- Monitoring Runs (Separate Start/Stop Operator Sessions) ----------

    @staticmethod
    def _parse_json(raw: str | None, fallback: Any) -> Any:
        if not raw:
            return fallback
        try:
            return json.loads(raw)
        except Exception:
            return fallback

    def _compute_run_counts(self, db: Session, run_id: int) -> dict[str, int]:
        rows = (
            db.query(PersonEventModel.event_type, PersonEventModel.track_id)
            .filter(
                PersonEventModel.run_id == run_id,
                PersonEventModel.event_status == EventStatus.CONFIRMED.value,
            )
            .all()
        )
        arr = out_in = out_out = v_in = v_out = 0
        observed_tracks: set[int] = set()
        for etype, tid in rows:
            observed_tracks.add(int(tid))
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
        sessions_in_run = (
            db.query(MonitoringSessionModel)
            .filter(MonitoringSessionModel.run_id == run_id)
            .all()
        )
        inside = sum(
            1
            for s in sessions_in_run
            if s.status in (SessionStatus.INSIDE.value, SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value)
            and s.exit_time is None
        )
        observed_people: set[str] = set()
        for s in sessions_in_run:
            if s.permanent_person_id:
                observed_people.add(f"P{s.permanent_person_id}")
            else:
                observed_people.add(f"T{s.track_id}")
        total_observed = max(len(observed_people), len(observed_tracks))
        tampering_cnt = db.query(CameraTamperingEventModel).filter(CameraTamperingEventModel.run_id == run_id).count()
        suspicious_cnt = db.query(SecurityEventModel).filter(SecurityEventModel.run_id == run_id).count()
        return {
            "outside_arrivals_count": arr,
            "outside_entries_count": out_in,
            "outside_exits_count": out_out,
            "vault_entries_count": v_in,
            "vault_exits_count": v_out,
            "inside_count": inside,
            "total_people_observed": total_observed,
            "tampering_events_count": tampering_cnt,
            "suspicious_events_count": suspicious_cnt,
        }

    def _run_to_out(self, db: Session, row: MonitoringRunModel) -> MonitoringRunOut:
        code = getattr(row, "session_code", "") or f"SESS-{row.id:04d}"
        cam_init = self._parse_json(getattr(row, "camera_init_summary_json", "[]"), [])
        pipe_init = self._parse_json(getattr(row, "pipeline_init_summary_json", "{}"), {})
        occ_ver = getattr(row, "occupancy_verification_status", "") or "Verified"
        init_occ = int(getattr(row, "initial_occupancy_count", 0) or 0)
        rec_st = getattr(row, "recovery_status", "") or ""
        disp_st = map_run_display_status(row.status)
        if row.status in ("RUNNING", "INITIALIZING", "STOPPING"):
            c = self._compute_run_counts(db, row.id)
            dur = max(0.0, (datetime.utcnow() - row.started_at).total_seconds())
            return MonitoringRunOut(
                id=row.id,
                session_code=code,
                name=row.name,
                started_at=row.started_at,
                stopped_at=row.stopped_at,
                duration_seconds=dur,
                status=row.status,
                display_status=disp_st,
                outside_arrivals_count=c["outside_arrivals_count"],
                outside_entries_count=c["outside_entries_count"],
                outside_exits_count=c["outside_exits_count"],
                vault_entries_count=c["vault_entries_count"],
                vault_exits_count=c["vault_exits_count"],
                inside_count=c["inside_count"],
                occupancy_verification_status=occ_ver,
                initial_occupancy_count=init_occ,
                final_occupancy_count=c["inside_count"],
                total_people_observed=c["total_people_observed"],
                tampering_events_count=c["tampering_events_count"],
                suspicious_events_count=c["suspicious_events_count"],
                camera_init_summary=cam_init,
                pipeline_init_summary=pipe_init,
                recovery_status=rec_st,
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
        final_occ = int(getattr(row, "final_occupancy_count", inside_rem) or inside_rem)
        return MonitoringRunOut(
            id=row.id,
            session_code=code,
            name=row.name,
            started_at=row.started_at,
            stopped_at=row.stopped_at,
            duration_seconds=row.duration_seconds,
            status=row.status,
            display_status=disp_st,
            outside_arrivals_count=row.outside_arrivals_count,
            outside_entries_count=row.outside_entries_count,
            outside_exits_count=row.outside_exits_count,
            vault_entries_count=row.vault_entries_count,
            vault_exits_count=row.vault_exits_count,
            inside_count=inside_rem,
            occupancy_verification_status=occ_ver,
            initial_occupancy_count=init_occ,
            final_occupancy_count=final_occ,
            total_people_observed=int(getattr(row, "total_people_observed", 0) or 0),
            tampering_events_count=int(getattr(row, "tampering_events_count", 0) or 0),
            suspicious_events_count=int(getattr(row, "suspicious_events_count", 0) or 0),
            camera_init_summary=cam_init,
            pipeline_init_summary=pipe_init,
            recovery_status=rec_st,
            notes=row.notes or "",
        )

    def begin_initializing_run(
        self,
        name: str | None = None,
        started_at: datetime | None = None,
    ) -> MonitoringRunOut:
        """Step 1 of Session Start: transactionally create a unique INITIALIZING session."""
        with self._lock, self._session() as db:
            ts = started_at or datetime.utcnow()
            running = (
                db.query(MonitoringRunModel)
                .filter(MonitoringRunModel.status.in_(["RUNNING", "INITIALIZING"]))
                .all()
            )
            for old in running:
                self._finalize_run_row(db, old, stopped_at=ts, note="Closed cleanly before starting new session")

            row = MonitoringRunModel(
                name=(name or "Session").strip() or "Session",
                started_at=ts,
                status="INITIALIZING",
                occupancy_verification_status="Verifying...",
            )
            db.add(row)
            db.flush()
            row.session_code = f"SESS-{row.id:04d}"
            if not name:
                row.name = f"Session #{row.id}"
            db.commit()
            db.refresh(row)
            return self._run_to_out(db, row)

    def activate_monitoring_run(
        self,
        run_id: int,
        *,
        camera_init_summary: list[dict[str, Any]] | None = None,
        pipeline_init_summary: dict[str, Any] | None = None,
        occupancy_verification_status: str = "Verified",
        initial_occupancy_count: int = 0,
    ) -> MonitoringRunOut | None:
        """Step 6 of Session Start: mark session Active after initialization passes."""
        with self._lock, self._session() as db:
            row = db.get(MonitoringRunModel, run_id)
            if not row:
                return None
            row.status = "RUNNING"
            row.occupancy_verification_status = occupancy_verification_status
            row.initial_occupancy_count = int(initial_occupancy_count)
            if camera_init_summary is not None:
                row.camera_init_summary_json = json.dumps(camera_init_summary)
            if pipeline_init_summary is not None:
                row.pipeline_init_summary_json = json.dumps(pipeline_init_summary)
            db.commit()
            db.refresh(row)
            return self._run_to_out(db, row)

    def fail_monitoring_run_init(
        self,
        run_id: int,
        reason: str,
        *,
        camera_init_summary: list[dict[str, Any]] | None = None,
        pipeline_init_summary: dict[str, Any] | None = None,
    ) -> MonitoringRunOut | None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringRunModel, run_id)
            if not row:
                return None
            now = datetime.utcnow()
            row.status = "FAILED"
            row.stopped_at = now
            row.duration_seconds = max(0.0, (now - row.started_at).total_seconds())
            row.occupancy_verification_status = "Initialization Failed"
            if camera_init_summary is not None:
                row.camera_init_summary_json = json.dumps(camera_init_summary)
            if pipeline_init_summary is not None:
                row.pipeline_init_summary_json = json.dumps(pipeline_init_summary)
            if reason:
                row.notes = f"{row.notes} | {reason}".strip(" |")
            db.commit()
            db.refresh(row)
            return self._run_to_out(db, row)

    def set_run_occupancy_verification(
        self,
        run_id: int,
        verification_status: str,
        initial_occupancy_count: int | None = None,
    ) -> MonitoringRunOut | None:
        with self._lock, self._session() as db:
            row = db.get(MonitoringRunModel, run_id)
            if not row:
                return None
            row.occupancy_verification_status = verification_status
            if initial_occupancy_count is not None:
                row.initial_occupancy_count = int(initial_occupancy_count)
            db.commit()
            db.refresh(row)
            return self._run_to_out(db, row)

    def start_monitoring_run(self, name: str | None = None, started_at: datetime | None = None) -> MonitoringRunOut:
        run = self.begin_initializing_run(name=name, started_at=started_at)
        return self.activate_monitoring_run(run.id) or run

    def _finalize_run_row(
        self,
        db: Session,
        row: MonitoringRunModel,
        stopped_at: datetime,
        note: str = "",
        target_status: str = "STOPPED",
    ) -> None:
        c = self._compute_run_counts(db, row.id)
        row.stopped_at = stopped_at
        row.duration_seconds = max(0.0, (stopped_at - row.started_at).total_seconds())
        row.status = target_status
        row.outside_arrivals_count = c["outside_arrivals_count"]
        row.outside_entries_count = c["outside_entries_count"]
        row.outside_exits_count = c["outside_exits_count"]
        row.vault_entries_count = c["vault_entries_count"]
        row.vault_exits_count = c["vault_exits_count"]
        row.final_occupancy_count = c["inside_count"]
        row.total_people_observed = c["total_people_observed"]
        row.tampering_events_count = c["tampering_events_count"]
        row.suspicious_events_count = c["suspicious_events_count"]
        # Mark unexited INSIDE visits inside this run as INCOMPLETE so they stay isolated and unresolved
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
            reason = "Session interrupted before exit" if target_status == "INTERRUPTED" else "Session stopped before exit"
            if reason not in (v.notes or ""):
                v.notes = f"{v.notes} | {reason}".strip(" |")
        if c["inside_count"] > 0 and "Verification" not in (row.occupancy_verification_status or ""):
            row.occupancy_verification_status = f"Unresolved ({c['inside_count']} Inside)"
        elif c["inside_count"] == 0 and (row.occupancy_verification_status or "") in ("", "Verifying..."):
            row.occupancy_verification_status = "Verified (0 Inside)"
        if note:
            row.notes = f"{row.notes} | {note}".strip(" |")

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
            if row.status in ("RUNNING", "INITIALIZING", "STOPPING"):
                self._finalize_run_row(
                    db,
                    row,
                    stopped_at=stopped_at or datetime.utcnow(),
                    note=note,
                    target_status="STOPPED",
                )
                db.commit()
                db.refresh(row)
            return self._run_to_out(db, row)

    def recover_interrupted_runs(self, note: str = "Interrupted by unexpected shutdown/restart") -> list[MonitoringRunOut]:
        """Detect previously active sessions on startup, mark Interrupted cleanly without duplicating."""
        with self._lock, self._session() as db:
            running = (
                db.query(MonitoringRunModel)
                .filter(MonitoringRunModel.status.in_(["RUNNING", "INITIALIZING", "STOPPING"]))
                .order_by(MonitoringRunModel.id)
                .all()
            )
            if not running:
                return []
            now = datetime.utcnow()
            out: list[MonitoringRunOut] = []
            for row in running:
                # Prefer last recorded event timestamp if available, else startup detection time
                last_ev = (
                    db.query(PersonEventModel.timestamp)
                    .filter(PersonEventModel.run_id == row.id)
                    .order_by(desc(PersonEventModel.timestamp))
                    .first()
                )
                eff_stop = max(row.started_at, last_ev[0]) if last_ev and last_ev[0] else now
                row.recovery_status = "RECOVERED_ON_STARTUP"
                self._finalize_run_row(db, row, stopped_at=eff_stop, note=note, target_status="INTERRUPTED")
            db.commit()
            for row in running:
                db.refresh(row)
                out.append(self._run_to_out(db, row))
            return out

    def resolve_interrupted_run(self, run_id: int, close_as_completed: bool = False, note: str = "") -> MonitoringRunOut | None:
        """Allow authorized operator review/closure of an interrupted session."""
        with self._lock, self._session() as db:
            row = db.get(MonitoringRunModel, run_id)
            if not row:
                return None
            if close_as_completed and row.status == "INTERRUPTED":
                row.status = "STOPPED"
            row.recovery_status = "OPERATOR_REVIEWED"
            if note:
                row.notes = f"{row.notes} | {note}".strip(" |")
            db.commit()
            db.refresh(row)
            return self._run_to_out(db, row)

    def close_stale_running_runs(self, note: str = "Interrupted session recovered on startup") -> int:
        return len(self.recover_interrupted_runs(note=note))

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
        status: str | None = None,
        session_id: int | None = None,
        limit: int = 200,
    ) -> list[MonitoringRunOut]:
        with self._lock, self._session() as db:
            q = db.query(MonitoringRunModel)
            if session_id is not None:
                q = q.filter(MonitoringRunModel.id == session_id)
            if date_from:
                start_dt = datetime.strptime(date_from, "%Y-%m-%d")
                q = q.filter(MonitoringRunModel.started_at >= start_dt)
            if date_to:
                end_dt = datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1)
                q = q.filter(MonitoringRunModel.started_at < end_dt)
            if status:
                st_norm = status.strip().lower()
                status_map = {
                    "active": "RUNNING",
                    "running": "RUNNING",
                    "completed": "STOPPED",
                    "stopped": "STOPPED",
                    "interrupted": "INTERRUPTED",
                    "initializing": "INITIALIZING",
                    "initialization failed": "FAILED",
                    "failed": "FAILED",
                }
                db_st = status_map.get(st_norm, status.strip())
                q = q.filter(MonitoringRunModel.status == db_st)
            rows = q.order_by(desc(MonitoringRunModel.id)).limit(limit).all()
            return [self._run_to_out(db, r) for r in rows]

    # ---------- Unfinished Visits & Carry-Forward Verification ----------

    def list_unfinished_prior_visits(self, exclude_run_id: int | None = None) -> list[SessionOut]:
        """List prior INSIDE/INCOMPLETE visits with no exit that have not yet been carried forward or closed."""
        with self._lock, self._session() as db:
            carried_ids = {
                int(r[0])
                for r in db.query(MonitoringSessionModel.carried_over_from_visit_id)
                .filter(MonitoringSessionModel.carried_over_from_visit_id.isnot(None))
                .all()
            }
            q = db.query(MonitoringSessionModel).filter(
                MonitoringSessionModel.exit_time.is_(None),
                MonitoringSessionModel.status.in_(
                    [SessionStatus.INSIDE.value, SessionStatus.INCOMPLETE.value, SessionStatus.FLAGGED.value]
                ),
            )
            if exclude_run_id is not None:
                q = q.filter(
                    (MonitoringSessionModel.run_id != exclude_run_id) | (MonitoringSessionModel.run_id.is_(None))
                )
            rows = q.order_by(MonitoringSessionModel.entry_time).all()
            return [self._session_to_out(r) for r in rows if r.id not in carried_ids]

    def carry_forward_visit(
        self,
        prior_visit_id: int,
        target_run_id: int,
        track_id: int = 0,
        permanent_person_id: int | None = None,
        person_label: str | None = None,
    ) -> SessionOut | None:
        """Carry an existing occupant's visit into the new session WITHOUT fabricating a new entry event or mutating the prior session."""
        with self._lock, self._session() as db:
            prior = db.get(MonitoringSessionModel, prior_visit_id)
            if not prior:
                return None
            existing = (
                db.query(MonitoringSessionModel)
                .filter(
                    MonitoringSessionModel.run_id == target_run_id,
                    MonitoringSessionModel.carried_over_from_visit_id == prior_visit_id,
                )
                .first()
            )
            if existing:
                return self._session_to_out(existing)
            orig_ts = getattr(prior, "original_entry_time", None) or prior.entry_time
            pid = permanent_person_id or prior.permanent_person_id
            lbl = person_label or (f"Person {pid}" if pid else "")
            note = f"{lbl} | Verified occupant carried forward from Session #{prior.run_id}".strip(" |")
            row = MonitoringSessionModel(
                camera_id=prior.camera_id,
                track_id=track_id if track_id > 0 else prior.track_id,
                run_id=target_run_id,
                permanent_person_id=pid,
                entry_osnet=prior.entry_osnet,
                outside_arrival_time=prior.outside_arrival_time,
                outside_snapshot_path=prior.outside_snapshot_path,
                entry_time=orig_ts,
                original_entry_time=orig_ts,
                carried_over_from_visit_id=prior_visit_id,
                entry_snapshot_path=prior.entry_snapshot_path,
                status=SessionStatus.INSIDE.value,
                notes=note,
                rfid_tag_id=prior.rfid_tag_id,
                employee_name=prior.employee_name,
                rfid_verification_status=prior.rfid_verification_status,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return self._session_to_out(row)

    # ---------- Camera Connection Logs (Camera Health Report) ----------

    def log_camera_connection(
        self,
        camera_id: int,
        camera_name: str,
        event_type: str,
        new_status: str,
        *,
        previous_status: str = "",
        run_id: int | None = None,
        timestamp: datetime | None = None,
        duration_seconds: float | None = None,
        detail: str = "",
    ) -> CameraConnectionLogOut:
        with self._lock, self._session() as db:
            ts = timestamp or datetime.utcnow()
            calc_dur = float(duration_seconds) if duration_seconds is not None else 0.0
            if duration_seconds is None and event_type == "CONNECTED":
                last_disc = (
                    db.query(CameraConnectionLogModel)
                    .filter(
                        CameraConnectionLogModel.camera_id == camera_id,
                        CameraConnectionLogModel.event_type.in_(["DISCONNECTED", "RECONNECTING", "ERROR"]),
                    )
                    .order_by(desc(CameraConnectionLogModel.timestamp), desc(CameraConnectionLogModel.id))
                    .first()
                )
                if last_disc and ts >= last_disc.timestamp:
                    calc_dur = max(0.0, (ts - last_disc.timestamp).total_seconds())
            row = CameraConnectionLogModel(
                camera_id=camera_id,
                camera_name=camera_name,
                run_id=run_id,
                event_type=event_type,
                previous_status=previous_status,
                new_status=new_status,
                timestamp=ts,
                duration_seconds=calc_dur,
                detail=detail,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return CameraConnectionLogOut(
                id=row.id,
                camera_id=row.camera_id,
                camera_name=row.camera_name,
                run_id=row.run_id,
                event_type=row.event_type,
                previous_status=row.previous_status,
                new_status=row.new_status,
                timestamp=row.timestamp,
                duration_seconds=row.duration_seconds,
                detail=row.detail,
            )

    def list_camera_connection_logs(
        self,
        camera_id: int | None = None,
        run_id: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 1000,
    ) -> list[CameraConnectionLogOut]:
        with self._lock, self._session() as db:
            q = db.query(CameraConnectionLogModel)
            if camera_id is not None:
                q = q.filter(CameraConnectionLogModel.camera_id == camera_id)
            if run_id is not None:
                q = q.filter(CameraConnectionLogModel.run_id == run_id)
            if date_from:
                q = q.filter(CameraConnectionLogModel.timestamp >= datetime.strptime(date_from, "%Y-%m-%d"))
            if date_to:
                q = q.filter(CameraConnectionLogModel.timestamp < datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1))
            rows = q.order_by(CameraConnectionLogModel.timestamp, CameraConnectionLogModel.id).limit(limit).all()
            return [
                CameraConnectionLogOut(
                    id=r.id,
                    camera_id=r.camera_id,
                    camera_name=r.camera_name,
                    run_id=r.run_id,
                    event_type=r.event_type,
                    previous_status=r.previous_status,
                    new_status=r.new_status,
                    timestamp=r.timestamp,
                    duration_seconds=r.duration_seconds,
                    detail=r.detail,
                )
                for r in rows
            ]

    # ---------- Camera Tampering Events ----------

    def record_tampering_event(
        self,
        camera_id: int,
        camera_name: str,
        tampering_type: str,
        *,
        run_id: int | None = None,
        detection_time: datetime | None = None,
        confirmation_time: datetime | None = None,
        severity: str = "WARNING",
        event_status: str = "Suspected",
        evidence_snapshot_path: str | None = None,
        detail: str = "",
    ) -> CameraTamperingEventOut:
        with self._lock, self._session() as db:
            ts = detection_time or datetime.utcnow()
            # Update open (unrecovered) event for this camera & run instead of flooding per frame
            open_ev = (
                db.query(CameraTamperingEventModel)
                .filter(
                    CameraTamperingEventModel.camera_id == camera_id,
                    CameraTamperingEventModel.run_id == run_id,
                    CameraTamperingEventModel.event_status.in_(["Suspected", "Confirmed", "Recovering"]),
                )
                .order_by(desc(CameraTamperingEventModel.id))
                .first()
            )
            if open_ev is not None:
                open_ev.tampering_type = tampering_type or open_ev.tampering_type
                open_ev.severity = severity
                open_ev.event_status = event_status
                if confirmation_time and open_ev.confirmation_time is None:
                    open_ev.confirmation_time = confirmation_time
                if evidence_snapshot_path and not open_ev.evidence_snapshot_path:
                    open_ev.evidence_snapshot_path = evidence_snapshot_path
                if detail:
                    open_ev.detail = detail
                if run_id is not None and open_ev.run_id is None:
                    open_ev.run_id = run_id
                db.commit()
                db.refresh(open_ev)
                row = open_ev
            else:
                row = CameraTamperingEventModel(
                    run_id=run_id,
                    camera_id=camera_id,
                    camera_name=camera_name,
                    tampering_type=tampering_type,
                    detection_time=ts,
                    confirmation_time=confirmation_time,
                    severity=severity,
                    event_status=event_status,
                    evidence_snapshot_path=evidence_snapshot_path,
                    detail=detail,
                )
                db.add(row)
                db.commit()
                db.refresh(row)
            return CameraTamperingEventOut(
                id=row.id,
                run_id=row.run_id,
                session_code=f"SESS-{row.run_id:04d}" if row.run_id else "",
                camera_id=row.camera_id,
                camera_name=row.camera_name,
                tampering_type=row.tampering_type,
                detection_time=row.detection_time,
                confirmation_time=row.confirmation_time,
                recovery_time=row.recovery_time,
                duration_seconds=row.duration_seconds,
                severity=row.severity,
                event_status=row.event_status,
                evidence_snapshot_path=row.evidence_snapshot_path,
                detail=row.detail,
            )

    def resolve_tampering_event(
        self,
        camera_id: int,
        recovery_time: datetime | None = None,
        status: str = "Recovered",
        run_id: int | None = None,
    ) -> CameraTamperingEventOut | None:
        with self._lock, self._session() as db:
            ts = recovery_time or datetime.utcnow()
            row = (
                db.query(CameraTamperingEventModel)
                .filter(
                    CameraTamperingEventModel.camera_id == camera_id,
                    CameraTamperingEventModel.run_id == run_id,
                    CameraTamperingEventModel.event_status.in_(["Suspected", "Confirmed", "Recovering"]),
                )
                .order_by(desc(CameraTamperingEventModel.id))
                .first()
            )
            if not row:
                return None
            row.event_status = status
            if status == "Recovered":
                row.recovery_time = ts
                row.duration_seconds = max(0.0, (ts - row.detection_time).total_seconds())
            db.commit()
            db.refresh(row)
            return CameraTamperingEventOut(
                id=row.id,
                run_id=row.run_id,
                session_code=f"SESS-{row.run_id:04d}" if row.run_id else "",
                camera_id=row.camera_id,
                camera_name=row.camera_name,
                tampering_type=row.tampering_type,
                detection_time=row.detection_time,
                confirmation_time=row.confirmation_time,
                recovery_time=row.recovery_time,
                duration_seconds=row.duration_seconds,
                severity=row.severity,
                event_status=row.event_status,
                evidence_snapshot_path=row.evidence_snapshot_path,
                detail=row.detail,
            )

    def list_tampering_events(
        self,
        run_id: int | None = None,
        camera_id: int | None = None,
        tampering_type: str | None = None,
        severity: str | None = None,
        event_status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 500,
    ) -> list[CameraTamperingEventOut]:
        with self._lock, self._session() as db:
            q = db.query(CameraTamperingEventModel)
            if run_id is not None:
                q = q.filter(CameraTamperingEventModel.run_id == run_id)
            if camera_id is not None:
                q = q.filter(CameraTamperingEventModel.camera_id == camera_id)
            if tampering_type:
                q = q.filter(CameraTamperingEventModel.tampering_type == tampering_type)
            if severity:
                q = q.filter(CameraTamperingEventModel.severity == severity)
            if event_status:
                q = q.filter(CameraTamperingEventModel.event_status == event_status)
            if date_from:
                q = q.filter(CameraTamperingEventModel.detection_time >= datetime.strptime(date_from, "%Y-%m-%d"))
            if date_to:
                q = q.filter(CameraTamperingEventModel.detection_time < datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1))
            rows = q.order_by(desc(CameraTamperingEventModel.detection_time), desc(CameraTamperingEventModel.id)).limit(limit).all()
            return [
                CameraTamperingEventOut(
                    id=r.id,
                    run_id=r.run_id,
                    session_code=f"SESS-{r.run_id:04d}" if r.run_id else "",
                    camera_id=r.camera_id,
                    camera_name=r.camera_name,
                    tampering_type=r.tampering_type,
                    detection_time=r.detection_time,
                    confirmation_time=r.confirmation_time,
                    recovery_time=r.recovery_time,
                    duration_seconds=r.duration_seconds,
                    severity=r.severity,
                    event_status=r.event_status,
                    evidence_snapshot_path=r.evidence_snapshot_path,
                    detail=r.detail,
                )
                for r in rows
            ]

    # ---------- Rule Engine Suspicious Activity Events ----------

    def create_security_event(
        self,
        *,
        rule_id: str,
        rule_name: str,
        activity_type: str,
        description: str,
        severity: str = "WARNING",
        run_id: int | None = None,
        person_id: int | None = None,
        person_label: str = "Unknown",
        camera_id: int | None = None,
        camera_name: str = "",
        track_id: int | None = None,
        detection_time: datetime | None = None,
        evidence_path: str | None = None,
        event_status: str = "Open",
        camera_role: str | None = None,
        alert_category: AlertCategory | None = None,
        alerts_enabled: bool = True,
        on_alert=None,
    ) -> SuspiciousActivityEventOut:
        with self._lock, self._session() as db:
            ts = detection_time or datetime.utcnow()
            row = SecurityEventModel(
                camera_role=camera_role,
                run_id=run_id,
                rule_id=rule_id,
                rule_name=rule_name,
                activity_type=activity_type,
                person_id=person_id,
                person_label=person_label or "Unknown",
                camera_id=camera_id,
                camera_name=camera_name,
                track_id=track_id,
                detection_time=ts,
                severity=severity,
                description=description,
                evidence_path=evidence_path,
                event_status=event_status,
            )
            db.add(row)
            alert = None
            if alert_category and alerts_enabled:
                db.flush()
                alert = AlertModel(timestamp=ts, camera_id=camera_id, run_id=run_id,
                                   category=alert_category.value, severity=severity,
                                   title=rule_name, message=description, security_event_id=row.id)
                db.add(alert)
            if alert_category == AlertCategory.CAMERA_TAMPERING:
                db.add(CameraTamperingEventModel(
                    camera_id=camera_id, camera_name=camera_name, run_id=run_id,
                    detection_time=ts, confirmation_time=ts, tampering_type=activity_type,
                    event_status="New", severity=severity, detail=f"{rule_id} | {description}",
                    evidence_snapshot_path=evidence_path))
            db.commit()
            db.refresh(row)
            if alert and on_alert:
                on_alert(self._alert_to_out(alert))
            return SuspiciousActivityEventOut(
                camera_role=row.camera_role,
                id=row.id,
                run_id=row.run_id,
                session_code=f"SESS-{row.run_id:04d}" if row.run_id else "",
                rule_id=row.rule_id,
                rule_name=row.rule_name,
                activity_type=row.activity_type,
                person_id=row.person_id,
                person_label=row.person_label,
                camera_id=row.camera_id,
                camera_name=row.camera_name,
                track_id=row.track_id,
                detection_time=row.detection_time,
                severity=row.severity,
                description=row.description,
                evidence_path=row.evidence_path,
                event_status=row.event_status,
            )

    def update_security_event_status(self, event_id: int, event_status: str) -> bool:
        with self._lock, self._session() as db:
            row = db.get(SecurityEventModel, event_id)
            if not row:
                return False
            row.event_status = event_status
            for alert in db.query(AlertModel).filter_by(security_event_id=row.id):
                alert.acknowledged = event_status not in ("New", "Open")
            db.commit()
            return True

    def list_security_events(
        self,
        run_id: int | None = None,
        camera_id: int | None = None,
        person_id: int | None = None,
        activity_type: str | None = None,
        severity: str | None = None,
        event_status: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 500,
    ) -> list[SuspiciousActivityEventOut]:
        with self._lock, self._session() as db:
            q = db.query(SecurityEventModel)
            if run_id is not None:
                q = q.filter(SecurityEventModel.run_id == run_id)
            if camera_id is not None:
                q = q.filter(SecurityEventModel.camera_id == camera_id)
            if person_id is not None:
                q = q.filter(SecurityEventModel.person_id == person_id)
            if activity_type:
                q = q.filter(SecurityEventModel.activity_type == activity_type)
            if severity:
                q = q.filter(SecurityEventModel.severity == severity)
            if event_status:
                q = q.filter(SecurityEventModel.event_status == event_status)
            if date_from:
                q = q.filter(SecurityEventModel.detection_time >= datetime.strptime(date_from, "%Y-%m-%d"))
            if date_to:
                q = q.filter(SecurityEventModel.detection_time < datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1))
            rows = q.order_by(desc(SecurityEventModel.detection_time), desc(SecurityEventModel.id)).limit(limit).all()
            return [
                SuspiciousActivityEventOut(
                    camera_role=r.camera_role,
                    id=r.id,
                    run_id=r.run_id,
                    session_code=f"SESS-{r.run_id:04d}" if r.run_id else "",
                    rule_id=r.rule_id,
                    rule_name=r.rule_name,
                    activity_type=r.activity_type,
                    person_id=r.person_id,
                    person_label=r.person_label,
                    camera_id=r.camera_id,
                    camera_name=r.camera_name,
                    track_id=r.track_id,
                    detection_time=r.detection_time,
                    severity=r.severity,
                    description=r.description,
                    evidence_path=r.evidence_path,
                    event_status=r.event_status,
                )
                for r in rows
            ]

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
