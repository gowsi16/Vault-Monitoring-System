"""Module 1: Camera Manager — manages Camera 1 (Outside Room) and Camera 2 (Inside Vault Room) independently."""

from __future__ import annotations

import logging
from typing import Callable

from vault_monitor.database.manager import DatabaseManager
from vault_monitor.models.schemas import (
    CameraConfigIn,
    CameraConfigOut,
    ConnectionStatus,
    RTSPTestRequest,
    RTSPTestResponse,
)
from vault_monitor.security import build_rtsp_url
from .rtsp_handler import FramePacket, RTSPStreamHandler

logger = logging.getLogger(__name__)


class CameraManager:
    """Coordinates independent RTSP stream handlers for both surveillance cameras."""

    def __init__(
        self,
        db: DatabaseManager,
        on_status_change: Callable[[int, ConnectionStatus, str], None] | None = None,
    ) -> None:
        self.db = db
        self._on_status_change = on_status_change
        self._handlers: dict[int, RTSPStreamHandler] = {}
        self._init_handlers()

    def _init_handlers(self) -> None:
        cnt = self.db.get_configured_camera_count()
        self.db.ensure_cameras_up_to(cnt)
        for cam in self.db.get_cameras():
            self._create_or_update_handler(cam.id, auto_start=False)

    def _create_or_update_handler(self, camera_id: int, auto_start: bool = False) -> RTSPStreamHandler | None:
        resolved = self.db.get_camera_resolved_rtsp(camera_id)
        if not resolved:
            return None
        handler = self._handlers.get(camera_id)
        if handler is None:
            handler = RTSPStreamHandler(
                camera_id=camera_id,
                camera_name=resolved["name"],
                rtsp_url=resolved["rtsp_url"],
                target_fps=resolved["fps"],
                target_width=resolved["resolution_width"],
                target_height=resolved["resolution_height"],
                connection_timeout_sec=resolved["connection_timeout_sec"],
                reconnect_interval_sec=resolved["reconnect_interval_sec"],
                on_status_change=self._handle_status_change,
            )
            self._handlers[camera_id] = handler
        else:
            handler.update_config(
                camera_name=resolved["name"],
                rtsp_url=resolved["rtsp_url"],
                target_fps=resolved["fps"],
                target_width=resolved["resolution_width"],
                target_height=resolved["resolution_height"],
                connection_timeout_sec=resolved["connection_timeout_sec"],
                enabled=resolved["enabled"],
                reconnect_interval_sec=resolved["reconnect_interval_sec"],
                auto_start=auto_start,
            )
        return handler

    @property
    def configured_camera_count(self) -> int:
        return self.db.get_configured_camera_count()

    def set_camera_count(self, count: int) -> int:
        new_count = self.db.set_configured_camera_count(count)
        for cid in range(1, new_count + 1):
            if cid not in self._handlers:
                self._create_or_update_handler(cid, auto_start=False)
        for cid, handler in list(self._handlers.items()):
            if cid > new_count:
                handler.stop()
        return new_count

    def _handle_status_change(self, camera_id: int, status: ConnectionStatus, error: str) -> None:
        if self._on_status_change:
            self._on_status_change(camera_id, status, error)

    def start_all(self) -> None:
        cnt = self.configured_camera_count
        for cam in self.db.get_cameras(only_configured=True):
            if cam.id > cnt:
                continue
            handler = self._handlers.get(cam.id) or self._create_or_update_handler(cam.id, auto_start=False)
            if handler and cam.enabled and handler.rtsp_url:
                handler.start()

    def stop_all(self) -> None:
        for handler in self._handlers.values():
            handler.stop()

    def restart_camera(self, camera_id: int) -> None:
        self._create_or_update_handler(camera_id, auto_start=True)

    def connect_camera(self, camera_id: int) -> CameraConfigOut | None:
        """Explicitly connect/enable a single camera stream independently."""
        cam = self.db.get_camera(camera_id)
        if not cam:
            return None
        resolved = self.db.get_camera_resolved_rtsp(camera_id)
        if resolved and resolved["rtsp_url"]:
            if not cam.enabled:
                self.db.save_camera(
                    CameraConfigIn(
                        id=cam.id,
                        name=cam.name,
                        role=cam.role,
                        location=cam.location,
                        camera_type=cam.camera_type,
                        ip_address=cam.ip_address,
                        rtsp_url=resolved["rtsp_url"],
                        username=cam.username,
                        keep_existing_password=True,
                        resolution_width=cam.resolution_width,
                        resolution_height=cam.resolution_height,
                        fps=cam.fps,
                        connection_timeout_sec=cam.connection_timeout_sec,
                        reconnect_interval_sec=cam.reconnect_interval_sec,
                        enabled=True,
                    )
                )
            self._create_or_update_handler(camera_id, auto_start=True)
        return self.get_camera_status(camera_id)

    def disconnect_camera(self, camera_id: int) -> CameraConfigOut | None:
        """Explicitly disconnect a single camera stream without affecting the other camera."""
        handler = self._handlers.get(camera_id)
        if handler:
            handler.stop()
        return self.get_camera_status(camera_id)

    def save_camera_config(self, cfg: CameraConfigIn) -> CameraConfigOut:
        """Persist camera config cleanly WITHOUT automatically connecting or marking connected."""
        saved = self.db.save_camera(cfg)
        self._create_or_update_handler(cfg.id, auto_start=False)
        return self.get_camera_status(cfg.id) or saved

    def save_and_apply_camera(self, cfg: CameraConfigIn) -> CameraConfigOut:
        saved = self.db.save_camera(cfg)
        self.restart_camera(cfg.id)
        return self.get_camera_status(cfg.id) or saved

    def test_rtsp(self, req: RTSPTestRequest, existing_camera_id: int | None = None) -> RTSPTestResponse:
        password = req.password
        username = req.username
        if existing_camera_id is not None and not password:
            resolved = self.db.get_camera_resolved_rtsp(existing_camera_id)
            if resolved and not req.rtsp_url:
                return RTSPStreamHandler.test_connection(resolved["rtsp_url"], req.connection_timeout_sec)
        url = build_rtsp_url(
            rtsp_url=req.rtsp_url,
            ip_address=req.ip_address,
            username=username,
            password=password,
        )
        return RTSPStreamHandler.test_connection(url, req.connection_timeout_sec)

    def get_latest_frame(self, camera_id: int) -> FramePacket | None:
        handler = self._handlers.get(camera_id)
        return handler.get_latest_frame() if handler else None

    def get_camera_status(self, camera_id: int) -> CameraConfigOut | None:
        cam = self.db.get_camera(camera_id)
        if not cam:
            return None
        handler = self._handlers.get(camera_id)
        if handler:
            tel = handler.get_telemetry()
            cam.connection_status = tel["status"]  # type: ignore[assignment]
            cam.actual_fps = float(tel["actual_fps"])  # type: ignore[arg-type]
            cam.frame_width = int(tel["frame_width"])  # type: ignore[arg-type]
            cam.frame_height = int(tel["frame_height"])  # type: ignore[arg-type]
            cam.last_error = str(tel["last_error"])
            cam.last_frame_at = tel["last_frame_at"]  # type: ignore[assignment]
        return cam

    def get_all_camera_statuses(self, only_configured: bool = True) -> list[CameraConfigOut]:
        result: list[CameraConfigOut] = []
        for cam in self.db.get_cameras(only_configured=only_configured):
            st = self.get_camera_status(cam.id)
            if st:
                result.append(st)
        return result
