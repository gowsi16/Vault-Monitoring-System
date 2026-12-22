"""Module 2: RTSP Stream Handler — independent threaded capture, SHA-256 auth relay, and connection testing."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from vault_monitor.models.schemas import ConnectionStatus, RTSPTestResponse
from .rtsp_relay import RTSPAuthRelay, probe_rtsp_requires_auth_relay

logger = logging.getLogger(__name__)

# Configure low-latency FFmpeg RTSP-over-TCP options without buffer accumulation
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000|timeout;5000000|rw_timeout;5000000",
)


@dataclass
class FramePacket:
    frame: np.ndarray
    timestamp: datetime
    monotonic_ts: float
    sequence: int
    width: int
    height: int


def _open_cv_capture(source: str | int, timeout_sec: float) -> cv2.VideoCapture | None:
    timeout_ms = max(1000, int(timeout_sec * 1000))
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
    elif source.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        try:
            cap = cv2.VideoCapture(
                source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    timeout_ms,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    timeout_ms,
                ],
            )
        except Exception:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)

    if not cap or not cap.isOpened():
        if cap:
            cap.release()
        return None
    return cap


def _generate_synthetic_frame(
    camera_id: int,
    width: int,
    height: int,
    tick: float,
    role_label: str,
) -> np.ndarray:
    """Generate a synthetic test camera frame when an explicit sim:// stream URL is configured."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (28, 34, 42)
    # Draw floor perspective grid
    cv2.line(img, (0, int(height * 0.35)), (width, int(height * 0.35)), (55, 65, 78), 2)
    cv2.rectangle(
        img,
        (int(width * 0.35), int(height * 0.25)),
        (int(width * 0.65), int(height * 0.85)),
        (45, 58, 72),
        2,
    )
    # Moving pedestrian silhouette (head + torso + legs) walking across center zone
    cycle = (tick * 0.28 + (camera_id - 1) * 0.45) % 1.0
    if cycle < 0.5:
        y_norm = 0.18 + (cycle / 0.5) * 0.62
    else:
        y_norm = 0.80 - ((cycle - 0.5) / 0.5) * 0.62
    cx = int(width * 0.50)
    cy = int(height * y_norm)
    person_h = int(height * 0.28)
    head_y = max(30, cy - person_h // 2)
    hip_y = cy
    foot_y = min(height - 20, cy + person_h // 2)
    # Draw realistic human-like proportions for visual feedback
    cv2.circle(img, (cx, head_y), max(10, person_h // 10), (195, 205, 215), -1)
    cv2.rectangle(img, (cx - person_h // 8, head_y + 10), (cx + person_h // 8, hip_y), (140, 175, 210), -1)
    cv2.line(img, (cx - person_h // 14, hip_y), (cx - person_h // 12, foot_y), (120, 150, 180), 8)
    cv2.line(img, (cx + person_h // 14, hip_y), (cx + person_h // 12, foot_y), (120, 150, 180), 8)
    cv2.putText(
        img,
        f"SIM STREAM | CAM {camera_id} ({role_label}) | {datetime.now().strftime('%H:%M:%S')}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )
    return img


class RTSPStreamHandler:
    """Manages an independent video capture stream with latest-frame buffering and auto-reconnect."""

    def __init__(
        self,
        camera_id: int,
        camera_name: str,
        rtsp_url: str = "",
        target_fps: int = 15,
        target_width: int = 1280,
        target_height: int = 720,
        connection_timeout_sec: float = 5.0,
        reconnect_interval_sec: float = 3.0,
        on_status_change: Callable[[int, ConnectionStatus, str], None] | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.rtsp_url = rtsp_url.strip()
        self.target_fps = max(1, int(target_fps))
        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self.connection_timeout_sec = max(1.0, float(connection_timeout_sec))
        self.reconnect_interval_sec = max(0.5, float(reconnect_interval_sec))
        self._on_status_change = on_status_change

        self._lock = threading.Lock()
        self._latest_packet: FramePacket | None = None
        self._status = ConnectionStatus.UNCONFIGURED if not self.rtsp_url else ConnectionStatus.DISCONNECTED
        self._last_error: str = ""
        self._actual_fps: float = 0.0
        self._frame_width: int = 0
        self._frame_height: int = 0
        self._last_frame_at: datetime | None = None
        self._frame_seq: int = 0

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._relay: RTSPAuthRelay | None = None

    def start(self) -> None:
        self.stop()
        if not self.rtsp_url:
            self._set_status(ConnectionStatus.UNCONFIGURED, "RTSP URL not configured")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"RTSPStream-Cam{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._release_capture()
        if self.rtsp_url:
            self._set_status(ConnectionStatus.DISCONNECTED, "")

    def update_config(
        self,
        camera_name: str,
        rtsp_url: str,
        target_fps: int,
        target_width: int,
        target_height: int,
        connection_timeout_sec: float,
        enabled: bool = True,
        reconnect_interval_sec: float | None = None,
        auto_start: bool = True,
    ) -> None:
        self.stop()
        self.camera_name = camera_name
        self.rtsp_url = rtsp_url.strip()
        self.target_fps = max(1, int(target_fps))
        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self.connection_timeout_sec = max(1.0, float(connection_timeout_sec))
        if reconnect_interval_sec is not None:
            self.reconnect_interval_sec = max(0.5, float(reconnect_interval_sec))
        with self._lock:
            self._latest_packet = None
        if auto_start and enabled and self.rtsp_url:
            self.start()
        elif not self.rtsp_url:
            self._set_status(ConnectionStatus.UNCONFIGURED, "RTSP URL not configured")
        else:
            self._set_status(ConnectionStatus.DISCONNECTED, "" if enabled else "Camera disabled")

    def get_latest_frame(self) -> FramePacket | None:
        with self._lock:
            return self._latest_packet

    def get_telemetry(self) -> dict[str, object]:
        with self._lock:
            return {
                "status": self._status,
                "last_error": self._last_error,
                "actual_fps": round(self._actual_fps, 1),
                "frame_width": self._frame_width,
                "frame_height": self._frame_height,
                "last_frame_at": self._last_frame_at,
            }

    def _set_status(self, new_status: ConnectionStatus, error_msg: str = "") -> None:
        callback_needed = False
        with self._lock:
            if self._status != new_status or (error_msg and error_msg != self._last_error):
                if new_status != ConnectionStatus.CONNECTED:
                    self._latest_packet = None
                self._status = new_status
                self._last_error = error_msg
                callback_needed = True
            else:
                self._last_error = error_msg
        if callback_needed and self._on_status_change:
            try:
                self._on_status_change(self.camera_id, new_status, error_msg)
            except Exception:
                logger.exception("Error in status change callback for camera %s", self.camera_id)

    def _open_capture(self) -> tuple[cv2.VideoCapture | None, RTSPAuthRelay | None]:
        source: str | int = int(self.rtsp_url) if self.rtsp_url.isdigit() else self.rtsp_url
        relay: RTSPAuthRelay | None = None

        if isinstance(source, str) and source.startswith("rtsp://"):
            if probe_rtsp_requires_auth_relay(source, timeout_sec=self.connection_timeout_sec):
                relay = RTSPAuthRelay(source, timeout_sec=self.connection_timeout_sec)
                source = relay.start()
                logger.info("Camera %s using SHA-256 RTSP auth relay at %s", self.camera_id, source)

        cap = _open_cv_capture(source, self.connection_timeout_sec)
        if cap is None:
            if relay is not None:
                relay.stop()
            return None, None

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if isinstance(source, int):
            if self.target_width > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            if self.target_height > 0:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            if self.target_fps > 0:
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        return cap, relay

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._relay is not None:
            try:
                self._relay.stop()
            except Exception:
                pass
            self._relay = None

    def _run_loop(self) -> None:
        if self.rtsp_url.startswith("sim://"):
            self._run_synthetic_loop()
            return

        backoff = max(0.5, float(self.reconnect_interval_sec))
        is_file_source = Path(self.rtsp_url).is_file()
        attempt = 0
        while not self._stop_event.is_set():
            status = ConnectionStatus.CONNECTING if attempt == 0 else ConnectionStatus.RECONNECTING
            attempt += 1
            self._set_status(status, "" if status == ConnectionStatus.CONNECTING else self._last_error)

            cap_box: list[tuple[cv2.VideoCapture | None, RTSPAuthRelay | None]] = [(None, None)]
            open_done = threading.Event()
            timed_out = threading.Event()

            def _do_open() -> None:
                c, rel = self._open_capture()
                if timed_out.is_set():
                    if c is not None:
                        c.release()
                    if rel is not None:
                        rel.stop()
                    return
                cap_box[0] = (c, rel)
                open_done.set()

            opener = threading.Thread(target=_do_open, daemon=True)
            opener.start()
            if not open_done.wait(timeout=self.connection_timeout_sec + 1.0):
                timed_out.set()
                self._set_status(
                    ConnectionStatus.RECONNECTING,
                    f"Connection timed out after {self.connection_timeout_sec:.1f}s",
                )
                self._wait_backoff(backoff)
                backoff = min(30.0, max(self.reconnect_interval_sec, backoff * 1.5))
                continue

            self._cap, self._relay = cap_box[0]
            if self._cap is None:
                self._set_status(
                    ConnectionStatus.RECONNECTING,
                    "Unable to open RTSP/video stream",
                )
                self._wait_backoff(backoff)
                backoff = min(30.0, max(self.reconnect_interval_sec, backoff * 1.5))
                continue

            # Connected! Reset backoff and read frames
            backoff = max(0.5, float(self.reconnect_interval_sec))
            self._set_status(ConnectionStatus.CONNECTED, "")
            last_good_ts = time.monotonic()
            consecutive_fails = 0
            fps_counter = 0
            fps_window_start = time.monotonic()
            min_interval = 1.0 / max(1, self.target_fps)

            while not self._stop_event.is_set():
                ok, frame = self._cap.read()
                now_mono = time.monotonic()
                if not ok or frame is None:
                    if is_file_source:
                        # Loop local test video smoothly
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = self._cap.read()
                    if not ok or frame is None:
                        consecutive_fails += 1
                        if is_file_source or consecutive_fails >= 5 or (now_mono - last_good_ts) > min(3.0, self.connection_timeout_sec):
                            self._set_status(
                                ConnectionStatus.RECONNECTING,
                                "Stream interrupted or EOF; reconnecting...",
                            )
                            break
                        self._stop_event.wait(0.005)
                        continue

                consecutive_fails = 0
                last_good_ts = now_mono
                fps_counter += 1
                elapsed = now_mono - fps_window_start
                if elapsed >= 1.0:
                    with self._lock:
                        self._actual_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_window_start = now_mono

                h, w = frame.shape[:2]
                self._frame_seq += 1
                now_dt = datetime.utcnow()
                pkt = FramePacket(
                    frame=frame,
                    timestamp=now_dt,
                    monotonic_ts=now_mono,
                    sequence=self._frame_seq,
                    width=w,
                    height=h,
                )
                with self._lock:
                    self._latest_packet = pkt
                    self._frame_width = w
                    self._frame_height = h
                    self._last_frame_at = now_dt

                if is_file_source:
                    time.sleep(min_interval)

            self._release_capture()
            if not self._stop_event.is_set():
                self._wait_backoff(backoff)
                backoff = min(10.0, backoff * 2.0)

    def _run_synthetic_loop(self) -> None:
        self._set_status(ConnectionStatus.CONNECTED, "")
        w = self.target_width or 1280
        h = self.target_height or 720
        role_label = "OUTSIDE" if "outside" in self.rtsp_url else "VAULT"
        interval = 1.0 / max(1, self.target_fps)
        fps_counter = 0
        fps_window_start = time.monotonic()
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            frame = _generate_synthetic_frame(self.camera_id, w, h, t0, role_label)
            self._frame_seq += 1
            now_dt = datetime.utcnow()
            pkt = FramePacket(
                frame=frame,
                timestamp=now_dt,
                monotonic_ts=t0,
                sequence=self._frame_seq,
                width=w,
                height=h,
            )
            fps_counter += 1
            elapsed = t0 - fps_window_start
            if elapsed >= 1.0:
                with self._lock:
                    self._actual_fps = fps_counter / elapsed
                fps_counter = 0
                fps_window_start = t0
            with self._lock:
                self._latest_packet = pkt
                self._frame_width = w
                self._frame_height = h
                self._last_frame_at = now_dt
            dt = time.monotonic() - t0
            if dt < interval:
                self._stop_event.wait(interval - dt)

    def _wait_backoff(self, seconds: float) -> None:
        self._stop_event.wait(seconds)

    @staticmethod
    def test_connection(rtsp_url: str, timeout_sec: float = 5.0) -> RTSPTestResponse:
        """Synchronously test an RTSP / video URL within a bounded timeout before saving."""
        url = (rtsp_url or "").strip()
        if not url:
            return RTSPTestResponse(success=False, message="RTSP URL or IP address is required")

        if url.startswith("sim://"):
            return RTSPTestResponse(
                success=True,
                message="Synthetic local stream ready",
                frame_width=1280,
                frame_height=720,
                fps=15.0,
                latency_ms=1.0,
            )

        t_start = time.perf_counter()
        eff_timeout = max(1.0, float(timeout_sec))
        result: dict[str, object] = {"ok": False, "msg": "Connection timed out", "w": 0, "h": 0, "fps": 0.0}
        done = threading.Event()

        def _probe() -> None:
            cap = None
            relay = None
            try:
                src: str | int = int(url) if url.isdigit() else url
                if isinstance(src, str) and src.startswith("rtsp://"):
                    if probe_rtsp_requires_auth_relay(src, timeout_sec=eff_timeout):
                        relay = RTSPAuthRelay(src, timeout_sec=eff_timeout)
                        src = relay.start()
                cap = _open_cv_capture(src, eff_timeout)
                if cap is None:
                    result["msg"] = "Failed to open stream (check IP, port, path, or credentials)"
                    return
                ok, frame = cap.read()
                if not ok or frame is None:
                    result["msg"] = "Stream opened but failed to decode an initial video frame"
                    return
                h, w = frame.shape[:2]
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                result.update({"ok": True, "msg": "Connection verified and frame decoded", "w": w, "h": h, "fps": fps})
            except Exception as exc:
                result["msg"] = f"Stream probe error: {exc}"
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                if relay is not None:
                    try:
                        relay.stop()
                    except Exception:
                        pass
                done.set()

        t = threading.Thread(target=_probe, daemon=True)
        t.start()
        done.wait(timeout=eff_timeout + 1.5)
        latency = round((time.perf_counter() - t_start) * 1000.0, 1)
        return RTSPTestResponse(
            success=bool(result["ok"]),
            message=str(result["msg"]),
            frame_width=int(result["w"]),  # type: ignore[arg-type]
            frame_height=int(result["h"]),  # type: ignore[arg-type]
            fps=round(float(result["fps"]), 1),  # type: ignore[arg-type]
            latency_ms=latency,
        )
