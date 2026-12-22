"""SQLAlchemy ORM models and database engine setup for all 7 Vault Monitoring tables."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


class CameraModel(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True)
    name = Column(String(120), nullable=False)
    role = Column(String(40), nullable=False)
    ip_address = Column(String(128), default="", nullable=False)
    rtsp_url = Column(String(512), default="", nullable=False)  # credentials stripped
    username_enc = Column(Text, default="", nullable=False)
    password_enc = Column(Text, default="", nullable=False)
    resolution_width = Column(Integer, default=1280, nullable=False)
    resolution_height = Column(Integer, default=720, nullable=False)
    fps = Column(Integer, default=15, nullable=False)
    connection_timeout_sec = Column(Float, default=5.0, nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class ROIConfigurationModel(Base):
    __tablename__ = "roi_configurations"

    camera_id = Column(Integer, ForeignKey("cameras.id"), primary_key=True)
    roi_type = Column(String(30), default="COMBINED", nullable=False)
    polygon_points_json = Column(Text, default="[]", nullable=False)  # Doorway polygon
    inside_region_json = Column(Text, default="[]", nullable=False)
    outside_region_json = Column(Text, default="[]", nullable=False)
    entry_line_json = Column(Text, default="", nullable=False)
    exit_line_json = Column(Text, default="", nullable=False)
    outer_line_json = Column(Text, default="", nullable=False)
    inner_line_json = Column(Text, default="", nullable=False)
    entry_direction_dx = Column(Float, default=0.0, nullable=False)
    entry_direction_dy = Column(Float, default=1.0, nullable=False)
    locked = Column(Boolean, default=False, nullable=False)
    reference_width = Column(Integer, default=1280, nullable=False)
    reference_height = Column(Integer, default=720, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class MonitoringRunModel(Base):
    __tablename__ = "monitoring_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), nullable=False)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    stopped_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, default=0.0, nullable=False)
    status = Column(String(30), default="RUNNING", nullable=False, index=True)
    outside_arrivals_count = Column(Integer, default=0, nullable=False)
    outside_entries_count = Column(Integer, default=0, nullable=False)
    outside_exits_count = Column(Integer, default=0, nullable=False)
    vault_entries_count = Column(Integer, default=0, nullable=False)
    vault_exits_count = Column(Integer, default=0, nullable=False)
    notes = Column(Text, default="", nullable=False)


class PersonEventModel(Base):
    __tablename__ = "person_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False, index=True)
    camera_name = Column(String(120), nullable=False)
    track_id = Column(Integer, nullable=False, index=True)
    event_type = Column(String(50), nullable=False, index=True)
    event_status = Column(String(40), nullable=False, index=True)
    event_date = Column(String(16), nullable=False, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    detection_confidence = Column(Float, default=0.0, nullable=False)
    full_body_validated = Column(Boolean, default=True, nullable=False)
    validation_notes = Column(Text, default="", nullable=False)
    snapshot_id = Column(Integer, nullable=True, index=True)
    snapshot_path = Column(Text, nullable=True)
    session_id = Column(Integer, nullable=True, index=True)
    run_id = Column(Integer, nullable=True, index=True)
    rfid_tag_id = Column(String(128), nullable=True, index=True)
    rfid_verification_status = Column(String(40), default="NOT_APPLICABLE", nullable=False)
    dedup_key = Column(String(160), nullable=True, unique=True)


class MonitoringSessionModel(Base):
    __tablename__ = "monitoring_sessions"

    permanent_person_id = Column(Integer, nullable=True)
    entry_osnet = Column(Text, nullable=True)
    id = Column(Integer, primary_key=True, autoincrement=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False, index=True)
    track_id = Column(Integer, nullable=False, index=True)
    run_id = Column(Integer, nullable=True, index=True)
    outside_arrival_time = Column(DateTime, nullable=True)
    outside_snapshot_path = Column(Text, nullable=True)
    entry_time = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    entry_snapshot_path = Column(Text, nullable=True)
    exit_time = Column(DateTime, nullable=True)
    exit_snapshot_path = Column(Text, nullable=True)
    duration_seconds = Column(Float, default=0.0, nullable=False)
    status = Column(String(40), default="INSIDE", nullable=False, index=True)  # INSIDE, EXITED, INCOMPLETE, FLAGGED, RECONCILED
    entry_event_id = Column(Integer, nullable=True)
    exit_event_id = Column(Integer, nullable=True)
    extended_stay_alerted = Column(Boolean, default=False, nullable=False)
    notes = Column(Text, default="", nullable=False)
    rfid_tag_id = Column(String(128), nullable=True, index=True)
    employee_name = Column(String(128), nullable=True)
    rfid_verification_status = Column(String(40), default="NOT_APPLICABLE", nullable=False)


class SnapshotModel(Base):
    __tablename__ = "snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, ForeignKey("person_events.id"), nullable=True, index=True)
    session_id = Column(Integer, ForeignKey("monitoring_sessions.id"), nullable=True, index=True)
    run_id = Column(Integer, nullable=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False, index=True)
    camera_name = Column(String(120), nullable=False)
    track_id = Column(Integer, nullable=False, index=True)
    event_type = Column(String(50), nullable=False, index=True)
    event_date = Column(String(16), nullable=False, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    file_path = Column(Text, nullable=False)
    confidence = Column(Float, default=0.0, nullable=False)


class AlertModel(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    camera_id = Column(Integer, nullable=True)
    category = Column(String(50), nullable=False, index=True)
    severity = Column(String(30), nullable=False, index=True)
    title = Column(String(200), nullable=False)
    message = Column(Text, nullable=False)
    event_id = Column(Integer, nullable=True)
    session_id = Column(Integer, nullable=True)
    run_id = Column(Integer, nullable=True, index=True)
    track_id = Column(Integer, nullable=True)
    rfid_tag_id = Column(String(128), nullable=True)
    acknowledged = Column(Boolean, default=False, nullable=False)


class ApplicationSettingModel(Base):
    __tablename__ = "application_settings"

    key = Column(String(120), primary_key=True)
    value_json = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


# Optional legacy RFID tables preserved cleanly for future Phase 2 RFID module
class RFIDCardModel(Base):
    __tablename__ = "rfid_cards"

    tag_id = Column(String(128), primary_key=True)
    employee_id = Column(String(64), nullable=False)
    employee_name = Column(String(128), nullable=False)
    department = Column(String(128), default="", nullable=False)
    authorized = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class RFIDEventModel(Base):
    __tablename__ = "rfid_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tag_id = Column(String(128), nullable=False, index=True)
    reader_id = Column(String(128), default="VAULT_DOOR_READER", nullable=False)
    direction = Column(String(20), default="ENTRY", nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    matched_event_id = Column(Integer, nullable=True)
    verification_status = Column(String(40), default="PENDING", nullable=False)
    raw_payload_json = Column(Text, default="{}", nullable=False)


def _run_lightweight_migrations(engine) -> None:
    """Safely upgrade older SQLite databases without losing existing cameras or ROIs."""
    with engine.begin() as conn:
        # Ensure alerts has session_id column and core tables have run_id column
        cols = [r[1] for r in conn.execute(text("PRAGMA table_info(alerts)")).fetchall()]
        if "session_id" not in cols:
            conn.execute(text("ALTER TABLE alerts ADD COLUMN session_id INTEGER"))
        for tbl in ("person_events", "monitoring_sessions", "snapshots", "alerts"):
            tcols = [r[1] for r in conn.execute(text(f"PRAGMA table_info({tbl})")).fetchall()]
            if "run_id" not in tcols:
                conn.execute(text(f"ALTER TABLE {tbl} ADD COLUMN run_id INTEGER"))
            if tbl == "monitoring_sessions" and "permanent_person_id" not in tcols:
                conn.execute(text("ALTER TABLE monitoring_sessions ADD COLUMN permanent_person_id INTEGER"))
            if tbl == "monitoring_sessions" and "entry_osnet" not in tcols:
                conn.execute(text("ALTER TABLE monitoring_sessions ADD COLUMN entry_osnet TEXT"))
        roi_cols = [r[1] for r in conn.execute(text("PRAGMA table_info(roi_configurations)")).fetchall()]
        for col_name, col_def in (
            ("inside_region_json", "TEXT DEFAULT '[]' NOT NULL"),
            ("outside_region_json", "TEXT DEFAULT '[]' NOT NULL"),
            ("outer_line_json", "TEXT DEFAULT '' NOT NULL"),
            ("inner_line_json", "TEXT DEFAULT '' NOT NULL"),
        ):
            if col_name not in roi_cols:
                conn.execute(text(f"ALTER TABLE roi_configurations ADD COLUMN {col_name} {col_def}"))

        # Migrate legacy polygon_rois -> roi_configurations if roi_configurations is empty
        tables = {r[0] for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'")).fetchall()}
        if "polygon_rois" in tables:
            existing_roi_count = conn.execute(text("SELECT COUNT(*) FROM roi_configurations")).scalar() or 0
            if existing_roi_count == 0:
                legacy_rois = conn.execute(
                    text(
                        "SELECT camera_id, points_json, entry_direction_dx, entry_direction_dy, "
                        "locked, reference_width, reference_height, updated_at FROM polygon_rois"
                    )
                ).fetchall()
                for row in legacy_rois:
                    cam_id = int(row[0])
                    roi_type = "POLYGON" if cam_id == 1 else "DUAL_LINES"
                    poly_json = row[1] if cam_id == 1 else "[]"
                    conn.execute(
                        text(
                            "INSERT OR IGNORE INTO roi_configurations "
                            "(camera_id, roi_type, polygon_points_json, entry_line_json, exit_line_json, "
                            "entry_direction_dx, entry_direction_dy, locked, reference_width, reference_height, updated_at) "
                            "VALUES (:cid, :rtype, :pjson, '', '', :dx, :dy, :locked, :rw, :rh, :upd)"
                        ),
                        {
                            "cid": cam_id,
                            "rtype": roi_type,
                            "pjson": poly_json or "[]",
                            "dx": float(row[2] or 0.0),
                            "dy": float(row[3] or 1.0),
                            "locked": bool(row[4]),
                            "rw": int(row[5] or 1280),
                            "rh": int(row[6] or 720),
                            "upd": row[7] or datetime.utcnow(),
                        },
                    )

        # Migrate legacy app_settings -> application_settings if empty
        if "app_settings" in tables:
            cnt = conn.execute(text("SELECT COUNT(*) FROM application_settings")).scalar() or 0
            if cnt == 0:
                for row in conn.execute(text("SELECT key, value_json, updated_at FROM app_settings")).fetchall():
                    conn.execute(
                        text(
                            "INSERT OR IGNORE INTO application_settings (key, value_json, updated_at) "
                            "VALUES (:k, :v, :u)"
                        ),
                        {"k": row[0], "v": row[1], "u": row[2] or datetime.utcnow()},
                    )


def create_db_session_factory(db_path: Path) -> sessionmaker[Session]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(engine)
    _run_lightweight_migrations(engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
