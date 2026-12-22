"""Centralized application configuration and hardware/model settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def detect_compute_device(preferred: str = "auto") -> str:
    """Resolve compute device ('auto', 'cpu', or 'cuda:0') with safe CPU fallback."""
    pref = (preferred or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    if pref.startswith("cuda"):
        if torch.cuda.is_available():
            try:
                idx = int(pref.split(":")[1]) if ":" in pref else 0
                if idx < torch.cuda.device_count():
                    return f"cuda:{idx}"
            except Exception:
                pass
        return "cpu"
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return "cuda:0"
    return "cpu"


def get_hardware_summary() -> dict[str, object]:
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = None
    if cuda_ok and torch.cuda.device_count() > 0:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "CUDA GPU"
    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu_count": torch.cuda.device_count() if cuda_ok else 0,
        "gpu_name": gpu_name,
        "active_default_device": detect_compute_device("auto"),
    }


@dataclass
class AppPaths:
    root: Path = field(default_factory=get_project_root)
    data_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    snapshots_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    db_path: Path = field(init=False)
    key_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data_dir = self.root / "data"
        self.models_dir = self.root / "models"
        self.snapshots_dir = Path(os.environ.get("VAULT_SNAPSHOTS_DIR", str(self.data_dir / "snapshots")))
        self.logs_dir = self.data_dir / "logs"
        self.db_path = Path(os.environ.get("VAULT_DB_PATH", str(self.data_dir / "vault_monitor.db")))
        self.key_path = Path(os.environ.get("VAULT_KEY_PATH", str(self.data_dir / ".vault_key")))
        for d in (self.data_dir, self.models_dir, self.snapshots_dir, self.logs_dir, self.db_path.parent):
            d.mkdir(parents=True, exist_ok=True)

    def resolve_person_db_path(self) -> Path:
        """Store permanent Re-ID identity DB alongside the main vault DB (isolated cleanly per workspace/test)."""
        return self.db_path.parent / "vault_persons.db"


@dataclass
class AIConfig:
    # RF-DETR is the primary detector. YOLO remains an explicit fallback when
    # the optional RF-DETR package/weights cannot be loaded.
    detector_backend: str = "rf_detr"
    rf_detr_model_size: str = "nano"  # nano, small, medium, large, 2xlarge
    rf_detr_inference_interval: float = 0.0
    detection_model: str = "yolo11n.pt"
    pose_model: str = "yolo11n-pose.pt"
    seg_model: str = "yolo11n-seg.pt"
    tracker_type: Literal["bytetrack", "botsort"] = "bytetrack"
    track_buffer: int = 35
    device: str = "auto"  # 'auto', 'cpu', 'cuda:0'
    detection_confidence: float = 0.45
    keypoint_confidence: float = 0.30
    inference_fps: float = 10.0
    imgsz: int = 416
    use_pose_for_full_body: bool = False
    reid_match_threshold: float = 0.78
    reid_uncertain_threshold: float = 0.60
    reid_margin_threshold: float = 0.06
    # Combined global identity score. Keep these configurable for camera-specific calibration.
    reid_weight: float = 0.65
    appearance_weight: float = 0.25
    body_weight: float = 0.10
    detect_snap_min_frames: int = 4
    recheck_interval_seconds: float = 3.0


@dataclass
class CrossingThresholds:
    # Outside Camera 1 Polygon arrival thresholds
    outside_arrival_overlap_ratio: float = 0.85
    outside_min_frames: int = 2
    outside_retrigger_exit_frames: int = 3
    # Doorway-based dual-line sequence thresholds
    line_deadband_px: float = 12.0
    duplicate_prevention_seconds: float = 5.0
    doorway_confirm_frames: int = 2
    doorway_cancel_frames: int = 3
    doorway_pending_timeout_sec: float = 8.0
    doorway_polygon_margin_px: float = 24.0
    occlusion_grace_seconds: float = 6.0
    approach_margin_px: float = 70.0
    # Legacy/optional full-body pose parameters preserved for compatibility
    min_inside_frames: int = 2
    min_exit_frames: int = 2
    min_inside_area_ratio: float = 0.80
    min_body_span_ratio: float = 0.50
    edge_clip_margin_ratio: float = 0.015
    min_person_height_ratio: float = 0.12
    crossing_cooldown_sec: float = 4.0
    approach_margin_ratio: float = 0.12
    occlusion_iou_threshold: float = 0.45


@dataclass
class SnapshotConfig:
    capture_outside_arrival: bool = True
    capture_vault_entry: bool = True
    capture_vault_exit: bool = True
    image_format: str = "png"
    min_blur_variance: float = 25.0
    retry_window_seconds: float = 2.0


@dataclass
class AlertThresholds:
    extended_stay_seconds: int = 300
    rfid_match_window_seconds: int = 20
    tracking_interruption_seconds: float = 5.0
    multi_person_window_seconds: float = 3.0
    camera_disconnect_grace_seconds: float = 5.0
    occupancy_mismatch_check_seconds: float = 10.0
    alerts_enabled: bool = True
    alert_on_outside_arrival: bool = True
    alert_on_vault_entry: bool = True
    alert_on_vault_exit: bool = True
    alert_on_camera_events: bool = True
    alert_on_incomplete_session: bool = True


@dataclass
class AppPreferences:
    show_ai_overlays_default: bool = True
    ui_video_refresh_ms: int = 33
    ui_data_refresh_ms: int = 500


@dataclass
class RuntimeConfig:
    paths: AppPaths = field(default_factory=AppPaths)
    ai: AIConfig = field(default_factory=AIConfig)
    crossing: CrossingThresholds = field(default_factory=CrossingThresholds)
    snapshots: SnapshotConfig = field(default_factory=SnapshotConfig)
    alerts: AlertThresholds = field(default_factory=AlertThresholds)
    preferences: AppPreferences = field(default_factory=AppPreferences)
    api_host: str = "127.0.0.1"
    api_port: int = 8765
    rfid_mode: str = "disabled"  # Optional / Coming Soon
    require_manual_session: bool = False
