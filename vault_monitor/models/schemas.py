"""Shared data models and enums for the Dual-Camera Vault Monitoring System."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class CameraRole(str, Enum):
    OUTSIDE_ROOM = "OUTSIDE_ROOM"
    VAULT_ROOM = "VAULT_ROOM"
    ENTRANCE = "ENTRANCE"
    CORRIDOR = "CORRIDOR"
    RESTRICTED_AREA = "RESTRICTED_AREA"
    GENERAL_MONITORING = "GENERAL_MONITORING"


class TamperingStatus(str, Enum):
    NORMAL = "Normal"
    SUSPECTED = "Suspected Tampering"
    CONFIRMED = "Tampering Confirmed"
    RECOVERING = "Recovering"
    DISCONNECTED = "Camera Disconnected"


class ConnectionStatus(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    RECONNECTING = "RECONNECTING"
    ERROR = "ERROR"
    UNCONFIGURED = "UNCONFIGURED"


class CrossingState(str, Enum):
    OUTSIDE = "OUTSIDE"
    APPROACHING_ENTRY = "APPROACHING_ENTRY"
    ENTERING_DOORWAY = "ENTERING_DOORWAY"
    INSIDE = "INSIDE"
    APPROACHING_EXIT = "APPROACHING_EXIT"
    EXITING_DOORWAY = "EXITING_DOORWAY"
    EXIT_CONFIRMED = "EXIT_CONFIRMED"
    # Legacy aliases preserved for backward compatibility
    IDLE = "IDLE"
    APPROACHING = "APPROACHING"
    ENTERING_POLYGON = "ENTERING_POLYGON"
    FULL_BODY_INSIDE = "FULL_BODY_INSIDE"
    CROSSING_COMPLETED = "CROSSING_COMPLETED"
    EVENT_REGISTERED = "EVENT_REGISTERED"
    INSIDE_ZONE = "INSIDE_ZONE"
    EXIT_APPROACHING = "EXIT_APPROACHING"
    EXIT_ENTERING_POLYGON = "EXIT_ENTERING_POLYGON"
    EXIT_FULL_BODY_INSIDE = "EXIT_FULL_BODY_INSIDE"
    EXIT_CROSSING_COMPLETED = "EXIT_CROSSING_COMPLETED"
    EXIT_EVENT_REGISTERED = "EXIT_EVENT_REGISTERED"
    UNCERTAIN = "UNCERTAIN"


class CrossingDirection(str, Enum):
    TOWARDS_VAULT = "TOWARDS_VAULT"
    AWAY_FROM_VAULT = "AWAY_FROM_VAULT"
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    UNKNOWN = "UNKNOWN"


class EventType(str, Enum):
    GENERAL_DETECTION = "GENERAL DETECTION"
    OUTSIDE_ARRIVAL = "OUTSIDE ARRIVAL"
    OUTSIDE_ENTRY = "OUTSIDE ENTRY"
    VAULT_ENTRY = "VAULT ENTRY"
    VAULT_EXIT = "VAULT EXIT"
    # Legacy values kept for backward compatibility
    ENTRY_ATTEMPT = "ENTRY_ATTEMPT"
    OUTSIDE_EXIT = "OUTSIDE_EXIT"
    UNCERTAIN_CROSSING = "UNCERTAIN_CROSSING"


class EventStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    UNCERTAIN = "UNCERTAIN"
    WARNING = "WARNING"
    NEEDS_RECONCILIATION = "NEEDS_RECONCILIATION"


class RunLifecycleStatus(str, Enum):
    NOT_STARTED = "Not Started"
    INITIALIZING = "Initializing"
    ACTIVE = "Active"
    STOPPING = "Stopping"
    COMPLETED = "Completed"
    INTERRUPTED = "Interrupted"
    FAILED = "Initialization Failed"


def map_run_display_status(raw_status: str | None) -> str:
    raw = (raw_status or "").strip().upper()
    mapping = {
        "NOT_STARTED": RunLifecycleStatus.NOT_STARTED.value,
        "INITIALIZING": RunLifecycleStatus.INITIALIZING.value,
        "RUNNING": RunLifecycleStatus.ACTIVE.value,
        "ACTIVE": RunLifecycleStatus.ACTIVE.value,
        "STOPPING": RunLifecycleStatus.STOPPING.value,
        "STOPPED": RunLifecycleStatus.COMPLETED.value,
        "COMPLETED": RunLifecycleStatus.COMPLETED.value,
        "INTERRUPTED": RunLifecycleStatus.INTERRUPTED.value,
        "FAILED": RunLifecycleStatus.FAILED.value,
        "INITIALIZATION FAILED": RunLifecycleStatus.FAILED.value,
        "INITIALIZATION_FAILED": RunLifecycleStatus.FAILED.value,
    }
    return mapping.get(raw, raw_status or RunLifecycleStatus.NOT_STARTED.value)


class SessionStatus(str, Enum):
    INSIDE = "INSIDE"
    EXITED = "EXITED"
    INCOMPLETE = "INCOMPLETE"
    FLAGGED = "FLAGGED"
    RECONCILED = "RECONCILED"


class RFIDVerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    MISSING_RFID = "MISSING_RFID"
    MISMATCH = "MISMATCH"
    UNAUTHORIZED = "UNAUTHORIZED"
    PENDING = "PENDING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class LocationStatus(str, Enum):
    INSIDE = "INSIDE"
    OUTSIDE = "OUTSIDE"
    UNKNOWN = "UNKNOWN"


class ActivityStatus(str, Enum):
    PERSON_DETECTED = "PERSON_DETECTED"
    APPROACHING_VAULT = "APPROACHING_VAULT"
    NEAR_ENTRANCE = "NEAR_ENTRANCE"
    ENTERING_VAULT = "ENTERING_VAULT"
    ENTERED_VAULT = "ENTERED_VAULT"
    INSIDE_VAULT = "INSIDE_VAULT"
    APPROACHING_EXIT = "APPROACHING_EXIT"
    NEAR_EXIT = "NEAR_EXIT"
    EXITING_VAULT = "EXITING_VAULT"
    EXITED_VAULT = "EXITED_VAULT"
    OUTSIDE_VAULT = "OUTSIDE_VAULT"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"


class AlertSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    UNCERTAIN = "UNCERTAIN"


class AlertCategory(str, Enum):
    CAMERA_DISCONNECTED = "CAMERA_DISCONNECTED"
    CAMERA_RECONNECTED = "CAMERA_RECONNECTED"
    CAMERA_TAMPERING = "CAMERA_TAMPERING"
    OUTSIDE_ARRIVAL = "OUTSIDE_ARRIVAL"
    OUTSIDE_ENTRY = "OUTSIDE_ENTRY"
    OUTSIDE_EXIT = "OUTSIDE_EXIT"
    VAULT_ENTRY = "VAULT_ENTRY"
    VAULT_EXIT = "VAULT_EXIT"
    INCOMPLETE_SESSION = "INCOMPLETE_SESSION"
    TRACKING_INTERRUPTION = "TRACKING_INTERRUPTION"
    PROCESSING_FAILURE = "PROCESSING_FAILURE"
    EXTENDED_STAY = "EXTENDED_STAY"
    MULTIPLE_ENTRY = "MULTIPLE_ENTRY"
    UNKNOWN_PERSON = "UNKNOWN_PERSON"
    LOW_REID_CONFIDENCE = "LOW_REID_CONFIDENCE"
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    TAILGATING = "TAILGATING"
    EXCESSIVE_WAITING = "EXCESSIVE_WAITING"
    CROWD_DETECTED = "CROWD_DETECTED"
    UNUSUAL_MOVEMENT = "UNUSUAL_MOVEMENT"
    # Legacy RFID / full-body alert categories kept for compatibility
    MISSING_RFID = "MISSING_RFID"
    RFID_MISMATCH = "RFID_MISMATCH"
    UNCERTAIN_CROSSING = "UNCERTAIN_CROSSING"
    UNAUTHORIZED_ACCESS = "UNAUTHORIZED_ACCESS"
    OCCUPANCY_MISMATCH = "OCCUPANCY_MISMATCH"


# ---------- Runtime Pipeline Dataclasses ----------


@dataclass
class BodyVisibilityResult:
    is_full_body: bool
    has_head: bool
    has_torso: bool
    has_legs_feet: bool
    clipped_edges: list[str] = field(default_factory=list)
    occluded: bool = False
    body_span_ratio: float = 0.0
    reason: str = "ok"


@dataclass
class PersonDetection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels
    confidence: float
    class_id: int = 0
    keypoints: list[tuple[float, float, float]] | None = None


@dataclass
class TrackedPerson:
    camera_id: int
    track_id: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    keypoints: list[tuple[float, float, float]] | None = None
    visibility: BodyVisibilityResult | None = None
    crossing_state: CrossingState = CrossingState.IDLE
    crossing_direction: CrossingDirection = CrossingDirection.UNKNOWN
    inside_polygon_ratio: float = 0.0
    foot_point: tuple[float, float] = (0.0, 0.0)
    room_visible: bool | None = None
    identity_label: str = ""
    identity_score: float | None = None
    identity_contours: list = field(default_factory=list)
    center_point: tuple[float, float] = (0.0, 0.0)
    head_point: tuple[float, float] = (0.0, 0.0)
    location_status: str = "UNKNOWN"
    activity_status: str = "PERSON_DETECTED"
    activity_message: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class CrossingResult:
    camera_id: int
    track_id: int
    event_type: EventType
    event_status: EventStatus
    direction: CrossingDirection
    confidence: float
    full_body_validated: bool
    validation_reason: str
    state: CrossingState
    timestamp: datetime
    bbox: tuple[float, float, float, float]
    keypoints: list[tuple[float, float, float]] | None = None
    frame_snapshot: Any = None  # Original raw BGR numpy frame
    snapshot_bbox: tuple[float, float, float, float] | None = None
    segmentation_result: Any = None
    run_id: int | None = None
    snapshot_time: datetime | None = None


# ---------- API / Persistence Pydantic Models ----------


class CameraConfigIn(BaseModel):
    id: int = Field(..., ge=1, le=64)
    name: str = Field(..., min_length=1, max_length=100)
    role: CameraRole = CameraRole.GENERAL_MONITORING
    location: str = ""
    camera_type: str = "RTSP IP Camera"
    ip_address: str = ""
    rtsp_url: str = ""
    username: str = ""
    password: str = ""
    keep_existing_password: bool = True
    resolution_width: int = Field(1280, ge=160, le=7680)
    resolution_height: int = Field(720, ge=120, le=4320)
    fps: int = Field(15, ge=1, le=120)
    connection_timeout_sec: float = Field(5.0, ge=1.0, le=60.0)
    reconnect_interval_sec: float = Field(3.0, ge=0.5, le=120.0)
    enabled: bool = True


class CameraConfigOut(BaseModel):
    id: int
    name: str
    role: CameraRole
    location: str = ""
    camera_type: str = "RTSP IP Camera"
    ip_address: str
    rtsp_url_masked: str
    username: str
    has_password: bool
    resolution_width: int
    resolution_height: int
    fps: int
    connection_timeout_sec: float
    reconnect_interval_sec: float = 3.0
    enabled: bool
    connection_status: ConnectionStatus = ConnectionStatus.UNCONFIGURED
    actual_fps: float = 0.0
    frame_width: int = 0
    frame_height: int = 0
    last_error: str = ""
    last_frame_at: datetime | None = None


class RTSPTestRequest(BaseModel):
    ip_address: str = ""
    rtsp_url: str = ""
    username: str = ""
    password: str = ""
    connection_timeout_sec: float = Field(5.0, ge=1.0, le=60.0)


class RTSPTestResponse(BaseModel):
    success: bool
    message: str
    frame_width: int = 0
    frame_height: int = 0
    fps: float = 0.0
    latency_ms: float = 0.0


class PolygonPoint(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)


class VirtualLineSchema(BaseModel):
    name: str = "ENTRY_LINE"  # ENTRY_LINE or EXIT_LINE
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    x2: float = Field(..., ge=0.0, le=1.0)
    y2: float = Field(..., ge=0.0, le=1.0)
    direction_dx: float = 0.0
    direction_dy: float = 1.0
    enabled: bool = True


class PolygonROISchema(BaseModel):
    camera_id: int = Field(..., ge=1, le=64)
    points: list[PolygonPoint] = Field(default_factory=list)
    entry_direction_dx: float = 0.0
    entry_direction_dy: float = 1.0
    locked: bool = False
    reference_width: int = 1280
    reference_height: int = 720
    updated_at: datetime | None = None


class ROIZoneItem(BaseModel):
    id: str = "roi_1"
    name: str = "ROI 1"
    category: str = "Monitoring Zone"  # Entrance | Exit | Doorway / Crossing | Monitoring Zone | Restricted Zone
    shape: str = "POLYGON"  # POLYGON | RECTANGLE
    points: list[PolygonPoint] = Field(default_factory=list)
    enabled: bool = True
    direction_dx: float = 0.0
    direction_dy: float = 1.0
    full_body_required: bool = True


class Camera2LinesSchema(BaseModel):
    camera_id: int = 2
    entry_line: VirtualLineSchema | None = None
    exit_line: VirtualLineSchema | None = None
    outer_line: VirtualLineSchema | None = None
    inner_line: VirtualLineSchema | None = None
    locked: bool = False
    reference_width: int = 1280
    reference_height: int = 720
    updated_at: datetime | None = None


class ROIConfigSchema(BaseModel):
    camera_id: int = Field(..., ge=1, le=64)
    roi_type: str = "COMBINED"
    polygon_points: list[PolygonPoint] = Field(default_factory=list)  # Doorway polygon
    inside_region: list[PolygonPoint] = Field(default_factory=list)
    outside_region: list[PolygonPoint] = Field(default_factory=list)
    zones: list[ROIZoneItem] = Field(default_factory=list)
    entry_line: VirtualLineSchema | None = None
    exit_line: VirtualLineSchema | None = None
    outer_line: VirtualLineSchema | None = None
    inner_line: VirtualLineSchema | None = None
    entry_direction_dx: float = 0.0
    entry_direction_dy: float = 1.0
    locked: bool = False
    reference_width: int = 1280
    reference_height: int = 720
    updated_at: datetime | None = None


class RFIDScanIn(BaseModel):
    tag_id: str = Field(..., min_length=1, max_length=128)
    reader_id: str = "VAULT_DOOR_READER"
    direction: str = "ENTRY"
    timestamp: datetime | None = None
    raw_payload: dict[str, Any] = Field(default_factory=dict)


class RFIDCardIn(BaseModel):
    tag_id: str = Field(..., min_length=1, max_length=128)
    employee_id: str = Field(..., min_length=1, max_length=64)
    employee_name: str = Field(..., min_length=1, max_length=128)
    department: str = ""
    authorized: bool = True


class AlertOut(BaseModel):
    security_event_id: int | None = None
    id: int
    timestamp: datetime
    camera_id: int | None
    category: AlertCategory
    severity: AlertSeverity
    title: str
    message: str
    event_id: int | None = None
    session_id: int | None = None
    track_id: int | None = None
    rfid_tag_id: str | None = None
    acknowledged: bool = False
    run_id: int | None = None


class EventOut(BaseModel):
    id: int
    camera_id: int
    camera_name: str
    track_id: int
    event_type: EventType
    event_status: EventStatus
    event_date: str = ""
    timestamp: datetime
    rfid_tag_id: str | None = None
    rfid_verification_status: RFIDVerificationStatus = RFIDVerificationStatus.NOT_APPLICABLE
    snapshot_id: int | None = None
    snapshot_path: str | None = None
    detection_confidence: float
    full_body_validated: bool = True
    validation_notes: str = ""
    session_id: int | None = None
    run_id: int | None = None


class SnapshotOut(BaseModel):
    id: int
    event_id: int | None = None
    session_id: int | None = None
    camera_id: int
    camera_name: str
    track_id: int
    event_type: EventType
    event_date: str
    timestamp: datetime
    file_path: str
    confidence: float = 0.0
    run_id: int | None = None


class SessionOut(BaseModel):
    id: int
    permanent_person_id: int | None = None
    person_label: str | None = None
    camera_id: int
    track_id: int
    outside_arrival_time: datetime | None = None
    outside_snapshot_path: str | None = None
    entry_time: datetime
    exit_time: datetime | None = None
    duration_seconds: float = 0.0
    status: str  # INSIDE, EXITED, INCOMPLETE, FLAGGED, RECONCILED
    entry_event_id: int | None = None
    exit_event_id: int | None = None
    entry_snapshot_path: str | None = None
    exit_snapshot_path: str | None = None
    notes: str = ""
    rfid_tag_id: str | None = None
    employee_name: str | None = None
    rfid_verification_status: RFIDVerificationStatus = RFIDVerificationStatus.NOT_APPLICABLE
    run_id: int | None = None
    original_entry_time: datetime | None = None
    carried_over_from_visit_id: int | None = None


class MonitoringRunOut(BaseModel):
    id: int
    session_code: str = ""
    name: str
    started_at: datetime
    stopped_at: datetime | None = None
    duration_seconds: float = 0.0
    status: str = "RUNNING"  # RUNNING | STOPPED | INTERRUPTED | INITIALIZING | STOPPING | FAILED
    display_status: str = "Active"
    outside_arrivals_count: int = 0
    outside_entries_count: int = 0
    outside_exits_count: int = 0
    vault_entries_count: int = 0
    vault_exits_count: int = 0
    inside_count: int = 0
    occupancy_verification_status: str = "Verified"
    initial_occupancy_count: int = 0
    final_occupancy_count: int = 0
    total_people_observed: int = 0
    tampering_events_count: int = 0
    suspicious_events_count: int = 0
    camera_init_summary: list[dict[str, Any]] = Field(default_factory=list)
    pipeline_init_summary: dict[str, Any] = Field(default_factory=dict)
    recovery_status: str = ""
    notes: str = ""


class CameraConnectionLogOut(BaseModel):
    id: int
    camera_id: int
    camera_name: str
    run_id: int | None = None
    event_type: str
    previous_status: str = ""
    new_status: str
    timestamp: datetime
    duration_seconds: float = 0.0
    detail: str = ""


class CameraTamperingEventOut(BaseModel):
    id: int
    run_id: int | None = None
    session_code: str = ""
    camera_id: int
    camera_name: str
    tampering_type: str
    detection_time: datetime
    confirmation_time: datetime | None = None
    recovery_time: datetime | None = None
    duration_seconds: float = 0.0
    severity: str = "WARNING"
    event_status: str = "Suspected"
    evidence_snapshot_path: str | None = None
    detail: str = ""


class SuspiciousActivityEventOut(BaseModel):
    camera_role: str | None = None
    id: int
    run_id: int | None = None
    session_code: str = ""
    rule_id: str
    rule_name: str
    activity_type: str
    person_id: int | None = None
    person_label: str = "Unknown"
    camera_id: int | None = None
    camera_name: str = ""
    track_id: int | None = None
    detection_time: datetime
    severity: str = "WARNING"
    description: str
    evidence_path: str | None = None
    event_status: str = "Open"


class SettingsUpdate(BaseModel):
    detector_backend: str | None = None
    rf_detr_model_size: str | None = None
    rf_detr_inference_interval: float | None = Field(None, ge=0.0, le=5.0)
    detection_model: str | None = None
    pose_model: str | None = None
    tracker_type: str | None = None
    track_buffer: int | None = Field(None, ge=5, le=300)
    device: str | None = None
    detection_confidence: float | None = Field(None, ge=0.1, le=0.95)
    keypoint_confidence: float | None = Field(None, ge=0.05, le=0.95)
    inference_fps: float | None = Field(None, ge=1.0, le=60.0)
    use_pose_for_full_body: bool | None = None
    outside_arrival_overlap_ratio: float | None = Field(None, ge=0.1, le=1.0)
    outside_min_frames: int | None = Field(None, ge=1, le=30)
    outside_retrigger_exit_frames: int | None = Field(None, ge=1, le=30)
    line_deadband_px: float | None = Field(None, ge=2.0, le=80.0)
    duplicate_prevention_seconds: float | None = Field(None, ge=0.5, le=60.0)
    min_inside_frames: int | None = Field(None, ge=1, le=30)
    min_exit_frames: int | None = Field(None, ge=1, le=30)
    min_inside_area_ratio: float | None = Field(None, ge=0.5, le=1.0)
    crossing_cooldown_sec: float | None = Field(None, ge=0.5, le=30.0)
    extended_stay_seconds: int | None = Field(None, ge=10, le=86400)
    rfid_match_window_seconds: int | None = Field(None, ge=2, le=300)
    tracking_interruption_seconds: float | None = Field(None, ge=0.5, le=120.0)
    multi_person_window_seconds: float | None = Field(None, ge=0.5, le=30.0)
    camera_disconnect_grace_seconds: float | None = Field(None, ge=1.0, le=60.0)
    alerts_enabled: bool | None = None
    alert_on_outside_arrival: bool | None = None
    alert_on_vault_entry: bool | None = None
    alert_on_vault_exit: bool | None = None
    alert_on_camera_events: bool | None = None
    alert_on_incomplete_session: bool | None = None
    capture_outside_arrival: bool | None = None
    capture_vault_entry: bool | None = None
    capture_vault_exit: bool | None = None
    snapshot_storage_dir: str | None = None
    show_ai_overlays_default: bool | None = None
    ui_video_refresh_ms: int | None = Field(None, ge=15, le=500)
    ui_data_refresh_ms: int | None = Field(None, ge=150, le=5000)
    rfid_mode: str | None = None
