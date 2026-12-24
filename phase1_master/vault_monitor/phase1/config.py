from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Phase1Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    branch_id: str = Field("BR001", pattern=r"^[A-Za-z0-9_-]{1,32}$")
    branch_name: str = "Vault Branch"
    device_id: str = Field("DEV001", pattern=r"^[A-Za-z0-9_-]{1,32}$")
    entrance_camera: int = Field(1, ge=1, le=64)
    vault_camera: int = Field(2, ge=1, le=64)
    entrance_roi: list[tuple[float, float]] = []
    presentation_roi: list[tuple[float, float]] = []
    door_roi: list[tuple[float, float]] = []
    inside_zone: list[tuple[float, float]] = []
    outside_zone: list[tuple[float, float]] = []
    ignored_entrance: list[tuple[float, float]] = []
    ignored_vault: list[tuple[float, float]] = []
    restricted_zone: list[tuple[float, float]] = []
    crossing_mode: Literal["zones", "line"] = "zones"
    crossing_line: list[tuple[float, float]] = []
    entry_side: Literal[-1, 1] = 1
    line_deadband: float = Field(.025, ge=.005, le=.2)
    confirm_seconds: float = Field(1.0, ge=.1, le=30)
    entrance_frames: int = Field(3, ge=2, le=30)
    crossing_frames: int = Field(3, ge=2, le=30)
    crossing_cooldown: float = Field(.5, ge=.1, le=30)
    continuity_seconds: float = Field(2.0, ge=.2, le=30)
    association_iou: float = Field(.45, ge=.2, le=.95)
    capture_frames: int = Field(3, ge=2, le=30)
    confidence: float = Field(.45, ge=.1, le=1)
    card_confidence: float = Field(.65, ge=.1, le=1)
    face_confidence: float = Field(.85, ge=.1, le=1)
    crop_min_width: int = Field(64, ge=16, le=1000)
    crop_min_height: int = Field(64, ge=16, le=1000)
    min_blur: float = Field(40, ge=0, le=10000)
    capture_timeout: float = Field(60, ge=1, le=3600)
    entry_timeout: float = Field(60, ge=1, le=3600)
    max_vault_seconds: float = Field(900, ge=1, le=86400)
    empty_seconds: float = Field(7, ge=1, le=60)
    cancel_seconds: float = Field(120, ge=1, le=86400)
    stale_seconds: float = Field(3, ge=.5, le=60)
    inference_fps: float = Field(6, ge=1, le=30)
    inference_resolution: int = Field(416, ge=160, le=1280)
    track_buffer: int = Field(35, ge=5, le=300)
    person_model: str = "yolo11n.pt"
    card_model: str = ""
    card_class_id: int = Field(0, ge=0)
    face_model: str = ""
    compute_device: str = "auto"
    debug_overlay: bool = False
    recording_enabled: bool = False
    retention_days: int = Field(90, ge=1, le=3650)
    min_persons: int = Field(0, ge=0)
    max_persons: int = Field(0, ge=0)

    @model_validator(mode="after")
    def validate_geometry(self):
        if self.entrance_camera == self.vault_camera:
            raise ValueError("Entrance and vault cameras must be independent")
        for name in ("entrance_roi", "presentation_roi", "door_roi", "inside_zone",
                     "outside_zone", "ignored_entrance", "ignored_vault", "restricted_zone", "crossing_line"):
            points = getattr(self, name)
            if points and (len(points) != 2 if name == "crossing_line" else len(points) < 3):
                raise ValueError(f"Invalid {name} geometry")
            if any(not 0 <= v <= 1 for p in points for v in p):
                raise ValueError("ROI points must be normalized to 0..1")
            if len(points) > 64:
                raise ValueError("Use at most 64 vertices per region")
            if points and name != "crossing_line":
                area = abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(points, points[1:]+points[:1])))/2
                if area < 1e-6 or len(set(points)) != len(points):
                    raise ValueError(f"{name} must be a non-degenerate polygon")
        if self.crossing_line and self.crossing_line[0] == self.crossing_line[1]:
            raise ValueError("Crossing line must have length")
        if self.max_persons and self.max_persons < self.min_persons:
            raise ValueError("Maximum persons must be at least minimum persons")
        return self

    def readiness(self):
        missing = [n for n in ("entrance_roi", "presentation_roi", "inside_zone") if not getattr(self, n)]
        needed = ("outside_zone", "door_roi") if self.crossing_mode == "zones" else ("crossing_line",)
        return missing + [n for n in needed if not getattr(self, n)]


DISABLED_FEATURES = dict.fromkeys(("rfid", "face_recognition", "face_embeddings", "employee_verification",
                                 "id_ocr", "id_face_comparison", "cross_camera_identity"), False)
