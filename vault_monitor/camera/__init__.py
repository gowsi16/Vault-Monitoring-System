"""Camera management and RTSP streaming package."""

from .manager import CameraManager
from .rtsp_handler import FramePacket, RTSPStreamHandler
from .rtsp_relay import RTSPAuthRelay, compute_authorization_header, probe_rtsp_requires_auth_relay

__all__ = [
    "CameraManager",
    "FramePacket",
    "RTSPAuthRelay",
    "RTSPStreamHandler",
    "compute_authorization_header",
    "probe_rtsp_requires_auth_relay",
]
