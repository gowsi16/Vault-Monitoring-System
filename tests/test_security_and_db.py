"""Tests for credential encryption, database persistence, polygon lock, and restart session recovery."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from urllib.parse import unquote, urlparse

import pytest

from vault_monitor.database.manager import DatabaseManager
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.events.occupancy_engine import OccupancyMonitoringEngine
from vault_monitor.models.schemas import (
    CameraConfigIn,
    CameraRole,
    EventStatus,
    EventType,
    PolygonPoint,
    PolygonROISchema,
    RFIDVerificationStatus,
)
from vault_monitor.roi.polygon_manager import PolygonROIManager
from vault_monitor.security import CredentialCipher, build_rtsp_url, mask_rtsp_url


def test_credential_encryption_and_masking(tmp_path) -> None:
    key_path = tmp_path / ".vault_key"
    db_path = tmp_path / "vault.db"
    cipher = CredentialCipher(key_path=key_path)
    db = DatabaseManager(db_path=db_path, cipher=cipher)

    secret_pw = "VaultSuperSecret!2026"
    saved = db.save_camera(
        CameraConfigIn(
            id=1,
            name="Outside Cam",
            role=CameraRole.OUTSIDE_ROOM,
            ip_address="10.20.30.40",
            rtsp_url=f"rtsp://admin:{secret_pw}@10.20.30.40:554/stream1",
            username="admin",
            password=secret_pw,
        )
    )
    assert secret_pw not in saved.rtsp_url_masked
    assert "****" in saved.rtsp_url_masked
    assert saved.has_password is True

    # Verify raw SQLite columns never contain plaintext password
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT rtsp_url, username_enc, password_enc FROM cameras WHERE id = 1").fetchone()
    conn.close()
    assert secret_pw not in (row[0] or "")
    assert secret_pw not in (row[1] or "")
    assert secret_pw not in (row[2] or "")

    resolved = db.get_camera_resolved_rtsp(1)
    assert resolved is not None
    parsed = urlparse(resolved["rtsp_url"])
    assert unquote(parsed.password or "") == secret_pw
    assert mask_rtsp_url(build_rtsp_url("", "10.20.30.40", "u", "p")) == "rtsp://u:****@10.20.30.40:554/stream1"


def test_polygon_persistence_and_lock_guard(tmp_path) -> None:
    cipher = CredentialCipher(key_path=tmp_path / ".key")
    db = DatabaseManager(db_path=tmp_path / "vault.db", cipher=cipher)
    mgr = PolygonROIManager(db)

    pts = [
        PolygonPoint(x=0.2, y=0.3),
        PolygonPoint(x=0.8, y=0.3),
        PolygonPoint(x=0.8, y=0.7),
        PolygonPoint(x=0.2, y=0.7),
    ]
    mgr.save_polygon(PolygonROISchema(camera_id=1, points=pts, entry_direction_dx=0.0, entry_direction_dy=1.0))
    locked = mgr.lock_polygon(1)
    assert locked.locked is True

    # Editing or resetting while locked must be blocked
    with pytest.raises(PermissionError):
        mgr.save_polygon(PolygonROISchema(camera_id=1, points=pts[:3], locked=True))
    with pytest.raises(PermissionError):
        mgr.reset_polygon(1)

    # Re-instantiate from DB (simulating restart) and verify coordinates persist identically
    mgr2 = PolygonROIManager(DatabaseManager(db_path=tmp_path / "vault.db", cipher=cipher))
    reloaded = mgr2.get_polygon(1)
    assert reloaded.locked is True
    assert len(reloaded.points) == 4
    assert pytest.approx(reloaded.points[1].x, abs=1e-5) == 0.8

    # Pixel scaling remains consistent on resized frames
    px_720 = mgr2.to_pixel_points(1, 1280, 720)
    px_1080 = mgr2.to_pixel_points(1, 1920, 1080)
    assert px_720[1] == pytest.approx((1024.0, 216.0))
    assert px_1080[1] == pytest.approx((1536.0, 324.0))


def test_restart_recovers_active_sessions_and_flags_unresolved_events(tmp_path) -> None:
    db_path = tmp_path / "vault.db"
    cipher = CredentialCipher(key_path=tmp_path / ".key")
    db1 = DatabaseManager(db_path=db_path, cipher=cipher)

    ev_recent = db1.create_event(
        camera_id=2,
        camera_name="Vault Cam",
        track_id=11,
        event_type=EventType.VAULT_ENTRY,
        event_status=EventStatus.CONFIRMED,
        timestamp=datetime.utcnow() - timedelta(minutes=5),
        detection_confidence=0.92,
        full_body_validated=True,
    )
    ev_stale = db1.create_event(
        camera_id=2,
        camera_name="Vault Cam",
        track_id=12,
        event_type=EventType.VAULT_ENTRY,
        event_status=EventStatus.CONFIRMED,
        timestamp=datetime.utcnow() - timedelta(hours=15),
        detection_confidence=0.90,
        full_body_validated=True,
    )
    assert ev_recent is not None and ev_stale is not None
    sess_recent = db1.create_session(camera_id=2, track_id=11, entry_time=ev_recent.timestamp, entry_event_id=ev_recent.id)
    sess_stale = db1.create_session(camera_id=2, track_id=12, entry_time=ev_stale.timestamp, entry_event_id=ev_stale.id)
    assert sess_recent.status == "INSIDE" and sess_stale.status == "INSIDE"

    # Simulate application restart
    db2 = DatabaseManager(db_path=db_path, cipher=cipher)
    alerts = AlertManager(db2)
    occ = OccupancyMonitoringEngine(db2, alerts)
    summary = occ.get_summary()

    # Inside occupancy must NOT reset to 0 on restart, and stale session (>12h) is flagged INCOMPLETE
    assert summary["people_currently_inside"] == 2
    assert summary["startup_recovery"]["recovered_active_sessions"] == 2
    assert summary["startup_recovery"]["stale_sessions_flagged"] == 1

    reloaded_stale = [s for s in db2.list_sessions() if s.id == sess_stale.id][0]
    assert reloaded_stale.status == "INCOMPLETE"


def test_rtsp_sha256_relay_and_ip_port_url_builder() -> None:
    import hashlib
    import re
    import socket
    import threading
    from vault_monitor.camera.rtsp_relay import (
        RTSPAuthRelay,
        compute_authorization_header,
        probe_rtsp_requires_auth_relay,
    )

    # build_rtsp_url must not duplicate :554 when ip_address already includes port
    built = build_rtsp_url("", ip_address="192.0.2.10:554", username="admin", password="Test@Pass123")
    assert built == "rtsp://admin:Test%40Pass123@192.0.2.10:554/stream1"

    # Mock RTSP server demanding SHA-256 Digest Auth
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    nonce = "testnonce123"
    realm = "RTSP SERVER"
    stop = threading.Event()

    def _serve() -> None:
        while not stop.is_set():
            srv.settimeout(0.2)
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(2.0)
            try:
                while True:
                    data = conn.recv(4096).decode("utf-8", "ignore")
                    if not data:
                        break
                    first_line = data.splitlines()[0]
                    method, uri, _ = first_line.split(" ", 2)
                    cseq = re.search(r"CSeq:\s*(\d+)", data).group(1)
                    auth_m = re.search(r"Authorization:\s*(.+)", data)
                    expected_ha1 = hashlib.sha256(f"admin:{realm}:Test@Pass123".encode()).hexdigest()
                    expected_ha2 = hashlib.sha256(f"{method}:{uri}".encode()).hexdigest()
                    expected_resp = hashlib.sha256(f"{expected_ha1}:{nonce}:{expected_ha2}".encode()).hexdigest()
                    if not auth_m or expected_resp not in auth_m.group(1):
                        conn.sendall(
                            f'RTSP/1.0 401 Unauthorized\r\nCSeq: {cseq}\r\n'
                            f'WWW-Authenticate: Digest realm="{realm}", nonce="{nonce}", algorithm="SHA-256"\r\n\r\n'.encode()
                        )
                    else:
                        conn.sendall(f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nPublic: OPTIONS, DESCRIBE\r\n\r\n".encode())
            except Exception:
                pass
            finally:
                conn.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        target_url = f"rtsp://admin:Test%40Pass123@127.0.0.1:{port}/cam/realmonitor?channel=1&subtype=0"
        assert probe_rtsp_requires_auth_relay(target_url, timeout_sec=2.0) is True
        relay = RTSPAuthRelay(target_url, timeout_sec=2.0)
        local_url = relay.start()
        try:
            # Connect as an unauthenticated client to the relay; relay handles SHA-256 upstream
            c = socket.create_connection(("127.0.0.1", int(local_url.split(":")[2].split("/")[0])), timeout=2.0)
            c.sendall(f"OPTIONS {local_url} RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode())
            reply = c.recv(4096).decode("utf-8", "ignore")
            c.close()
            assert "RTSP/1.0 200 OK" in reply
        finally:
            relay.stop()
    finally:
        stop.set()
        srv.close()
        t.join(timeout=1.0)

    # Verify compute_authorization_header supports SHA-512 too
    hdr = compute_authorization_header(
        'Digest realm="Vault", nonce="n1", algorithm="SHA-512"',
        "DESCRIBE",
        "rtsp://127.0.0.1:554/stream1",
        "admin",
        "Test@Pass123",
        1,
    )
    assert hdr is not None and 'algorithm="SHA-512"' in hdr


def test_combined_polygon_and_lines_persist_independently_both_cameras(tmp_path) -> None:
    from vault_monitor.models.schemas import Camera2LinesSchema, VirtualLineSchema

    db_path = tmp_path / "vault.db"
    cipher = CredentialCipher(key_path=tmp_path / ".key")
    mgr = PolygonROIManager(DatabaseManager(db_path=db_path, cipher=cipher))

    for cam_id in (1, 2):
        pts = [
            PolygonPoint(x=0.15, y=0.20),
            PolygonPoint(x=0.85, y=0.20),
            PolygonPoint(x=0.85, y=0.80),
            PolygonPoint(x=0.15, y=0.80),
        ]
        mgr.save_polygon(PolygonROISchema(camera_id=cam_id, points=pts))
        mgr.save_camera_lines(
            Camera2LinesSchema(
                camera_id=cam_id,
                entry_line=VirtualLineSchema(name="ENTRY_LINE", x1=0.2, y1=0.35, x2=0.8, y2=0.35, direction_dx=0.0, direction_dy=1.0),
                exit_line=VirtualLineSchema(name="EXIT_LINE", x1=0.2, y1=0.70, x2=0.8, y2=0.70, direction_dx=0.0, direction_dy=-1.0),
            )
        )

    mgr2 = PolygonROIManager(DatabaseManager(db_path=db_path, cipher=cipher))
    for cam_id in (1, 2):
        cfg = mgr2.get_roi_config(cam_id)
        assert cfg.roi_type == "COMBINED"
        assert len(cfg.polygon_points) == 4
        assert cfg.entry_line is not None and cfg.exit_line is not None
        assert mgr2.get_polygon(cam_id).points[0].x == pytest.approx(0.15, abs=1e-4)
        lines = mgr2.get_camera_lines(cam_id)
        assert lines.camera_id == cam_id and lines.entry_line is not None and lines.exit_line is not None

