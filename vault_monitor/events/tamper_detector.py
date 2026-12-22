"""Independent OpenCV Camera Tampering & Signal Integrity Detector."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from vault_monitor.models.schemas import ConnectionStatus, TamperingStatus


@dataclass
class CameraTamperState:
    camera_id: int
    status: TamperingStatus = TamperingStatus.DISCONNECTED
    detail: str = "Camera Disconnected"
    tampering_type: str = ""
    suspect_streak: int = 0
    normal_streak: int = 0
    frozen_streak: int = 0
    baseline_lap_var: float = 0.0
    baseline_grid: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    last_reason: str = ""
    detected_at: datetime | None = None
    confirmed_at: datetime | None = None
    updated_at: datetime = field(default_factory=datetime.utcnow)


class CameraTamperDetector:
    """Evaluates raw camera frames independently of AI person detection for obstruction, blur, displacement, freeze, glare & corruption."""

    def __init__(
        self,
        suspect_frames: int = 2,
        confirm_frames: int = 6,
        recover_frames: int = 4,
        freeze_confirm_frames: int = 18,
    ) -> None:
        self.suspect_frames = max(1, int(suspect_frames))
        self.confirm_frames = max(self.suspect_frames + 1, int(confirm_frames))
        self.recover_frames = max(2, int(recover_frames))
        self.freeze_confirm_frames = max(6, int(freeze_confirm_frames))
        self._lock = threading.RLock()
        self._states: dict[int, CameraTamperState] = {}

    def get_state(self, camera_id: int) -> CameraTamperState:
        with self._lock:
            st = self._states.get(camera_id)
            if st is None:
                st = CameraTamperState(camera_id=camera_id)
                self._states[camera_id] = st
            return CameraTamperState(
                camera_id=st.camera_id,
                status=st.status,
                detail=st.detail,
                tampering_type=st.tampering_type,
                suspect_streak=st.suspect_streak,
                normal_streak=st.normal_streak,
                frozen_streak=st.frozen_streak,
                baseline_lap_var=st.baseline_lap_var,
                last_reason=st.last_reason,
                detected_at=st.detected_at,
                confirmed_at=st.confirmed_at,
                updated_at=st.updated_at,
            )

    def reset_camera(self, camera_id: int) -> None:
        with self._lock:
            self._states.pop(camera_id, None)

    def update_connection_status(self, camera_id: int, conn_status: ConnectionStatus) -> CameraTamperState:
        """Keep network disconnections distinct from physical tampering classifications."""
        with self._lock:
            st = self._states.setdefault(camera_id, CameraTamperState(camera_id=camera_id))
            if conn_status != ConnectionStatus.CONNECTED:
                st.status = TamperingStatus.DISCONNECTED
                st.detail = f"Camera Disconnected ({conn_status.value})"
                st.tampering_type = ""
                st.suspect_streak = 0
                st.normal_streak = 0
                st.frozen_streak = 0
                st.prev_gray = None
                st.updated_at = datetime.utcnow()
            elif st.status == TamperingStatus.DISCONNECTED:
                st.status = TamperingStatus.NORMAL
                st.detail = "Normal"
                st.tampering_type = ""
                st.updated_at = datetime.utcnow()
            return self.get_state(camera_id)

    def evaluate_frame(
        self,
        camera_id: int,
        frame_bgr: np.ndarray | None,
        conn_status: ConnectionStatus = ConnectionStatus.CONNECTED,
        now_dt: datetime | None = None,
    ) -> CameraTamperState:
        now = now_dt or datetime.utcnow()
        if conn_status != ConnectionStatus.CONNECTED or frame_bgr is None or frame_bgr.size == 0:
            return self.update_connection_status(
                camera_id,
                conn_status if conn_status != ConnectionStatus.CONNECTED else ConnectionStatus.DISCONNECTED,
            )

        if frame_bgr.ndim < 2 or frame_bgr.shape[0] < 16 or frame_bgr.shape[1] < 16:
            return self._record_anomaly(camera_id, "Frame Corruption", "Corrupted frame dimensions", now)

        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        mean_luma = float(np.mean(gray))
        std_luma = float(np.std(gray))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        grid = cv2.resize(gray, (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32)

        anomaly_type = ""
        anomaly_reason = ""
        if mean_luma < 12.0 and std_luma < 14.0:
            anomaly_type = "Camera Blackout"
            anomaly_reason = "Lens covered / signal blackout"
        elif std_luma < 7.5:
            anomaly_type = "Lens Obstruction"
            anomaly_reason = "Uniform obstruction / low scene contrast"
        elif mean_luma > 246.0 and std_luma < 14.0:
            anomaly_type = "Lens Obstruction"
            anomaly_reason = "Extreme glare / overexposure"
        else:
            # Check for frame corruption (large flat horizontal tear bands across >= 55% of rows)
            row_stds = np.std(gray, axis=1)
            flat_row_ratio = float(np.mean(row_stds < 1.2))
            if flat_row_ratio > 0.65 and std_luma > 8.0:
                anomaly_type = "Frame Corruption"
                anomaly_reason = "Corrupted scanline bands detected"

        with self._lock:
            st = self._states.setdefault(camera_id, CameraTamperState(camera_id=camera_id))
            if not anomaly_type and st.baseline_lap_var > 45.0 and lap_var < max(8.0, st.baseline_lap_var * 0.14):
                anomaly_type = "Camera Blur"
                anomaly_reason = "Severe defocus or lens obstruction"

            # Frozen frame detection only when variance indicates real texture and consecutive diffs are ~0
            if not anomaly_type and st.prev_gray is not None and std_luma >= 7.5:
                frame_diff = float(np.mean(cv2.absdiff(gray, st.prev_gray)))
                if frame_diff < 0.08:
                    st.frozen_streak += 1
                    if st.frozen_streak >= self.freeze_confirm_frames:
                        anomaly_type = "Frozen Frame"
                        anomaly_reason = f"Static identical frame for {st.frozen_streak} frames"
                else:
                    st.frozen_streak = 0
            elif anomaly_type:
                st.frozen_streak = 0

            # Camera displacement: majority of 16x9 spatial blocks shifted strongly without reverting
            if not anomaly_type and st.baseline_grid is not None:
                block_diff = np.abs(grid - st.baseline_grid)
                changed_fraction = float(np.mean(block_diff > 42.0))
                if changed_fraction >= 0.85 and lap_var > 20.0:
                    anomaly_type = "Camera Displacement"
                    anomaly_reason = f"Major scene shift ({changed_fraction * 100:.0f}% blocks displaced)"

            st.prev_gray = gray.copy()

            if anomaly_type:
                if st.suspect_streak == 0:
                    st.detected_at = now
                st.suspect_streak += 1
                st.normal_streak = 0
                st.tampering_type = anomaly_type
                st.last_reason = anomaly_reason
                if anomaly_type == "Frozen Frame":
                    st.status = TamperingStatus.CONFIRMED
                    st.confirmed_at = st.confirmed_at or now
                    st.detail = f"Tampering Confirmed ({anomaly_type}: {anomaly_reason})"
                elif st.suspect_streak >= self.confirm_frames:
                    st.status = TamperingStatus.CONFIRMED
                    st.confirmed_at = st.confirmed_at or now
                    st.detail = f"Tampering Confirmed ({anomaly_type}: {anomaly_reason})"
                elif st.suspect_streak >= self.suspect_frames:
                    st.status = TamperingStatus.SUSPECTED
                    st.detail = f"Suspected Tampering ({anomaly_type}: {anomaly_reason})"
            else:
                st.suspect_streak = 0
                if st.status in (TamperingStatus.CONFIRMED, TamperingStatus.SUSPECTED, TamperingStatus.RECOVERING):
                    st.normal_streak += 1
                    if st.normal_streak >= self.recover_frames:
                        st.status = TamperingStatus.NORMAL
                        st.detail = "Normal"
                        st.tampering_type = ""
                        st.last_reason = ""
                        st.detected_at = None
                        st.confirmed_at = None
                    else:
                        st.status = TamperingStatus.RECOVERING
                        st.detail = "Recovering"
                else:
                    st.status = TamperingStatus.NORMAL
                    st.detail = "Normal"
                    st.tampering_type = ""
                    st.last_reason = ""
                    st.detected_at = None
                    st.confirmed_at = None

                if lap_var > 15.0:
                    st.baseline_lap_var = (
                        lap_var if st.baseline_lap_var <= 0.0 else (0.92 * st.baseline_lap_var + 0.08 * lap_var)
                    )
                if st.baseline_grid is None:
                    st.baseline_grid = grid.copy()
                else:
                    st.baseline_grid = 0.96 * st.baseline_grid + 0.04 * grid
            st.updated_at = now
            return self.get_state(camera_id)

    def _record_anomaly(
        self,
        camera_id: int,
        tamper_type: str,
        reason: str,
        now: datetime,
    ) -> CameraTamperState:
        with self._lock:
            st = self._states.setdefault(camera_id, CameraTamperState(camera_id=camera_id))
            st.suspect_streak += 1
            st.normal_streak = 0
            st.detected_at = st.detected_at or now
            st.tampering_type = tamper_type
            st.last_reason = reason
            if st.suspect_streak >= self.confirm_frames:
                st.status = TamperingStatus.CONFIRMED
                st.confirmed_at = st.confirmed_at or now
                st.detail = f"Tampering Confirmed ({tamper_type})"
            elif st.suspect_streak >= self.suspect_frames:
                st.status = TamperingStatus.SUSPECTED
                st.detail = f"Suspected Tampering ({tamper_type})"
            st.updated_at = now
            return self.get_state(camera_id)
