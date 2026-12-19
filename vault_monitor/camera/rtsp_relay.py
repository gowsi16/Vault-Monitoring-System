"""Transparent local RTSP-over-TCP Digest Auth relay supporting SHA-256, SHA-512, MD5, and Basic auth.

OpenCV's bundled FFmpeg RTSP client only supports MD5/Basic authentication. Many modern IP cameras
(including newer Dahua/CP Plus firmware) require `algorithm="SHA-256"` Digest authentication.
This relay accepts a local TCP RTSP connection from OpenCV and transparently authenticates
upstream RTSP requests with SHA-256/SHA-512/MD5/Basic while streaming RTP/RTCP packets directly.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import socket
import threading
from urllib.parse import unquote, urlparse, urlunparse

logger = logging.getLogger(__name__)


def _tune_stream_sock(sock: socket.socket) -> None:
    """Enable TCP_NODELAY and 1MB socket buffers to prevent Nagle stalls and RTP drops."""
    for (level, optname), val in (
        ((socket.IPPROTO_TCP, socket.TCP_NODELAY), 1),
        ((socket.SOL_SOCKET, socket.SO_RCVBUF), 1048576),
        ((socket.SOL_SOCKET, socket.SO_SNDBUF), 1048576),
    ):
        try:
            sock.setsockopt(level, optname, val)
        except OSError:
            pass


class _BufferedSocketReader:
    """64KB buffered parser for interleaved RTSP text and coalesced RTP ('$') packets."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.buf = bytearray()

    def _fill(self, stop_event: threading.Event | None, ignore_timeouts: bool) -> bool:
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                if ignore_timeouts:
                    continue
                return False
            except OSError:
                return False
            if not chunk:
                return False
            self.buf.extend(chunk)
            return True

    def read_message(
        self,
        stop_event: threading.Event | None = None,
        ignore_timeouts: bool = False,
    ) -> tuple[str, bytes] | None:
        """Read either batched interleaved RTP packets ('$') or one full RTSP text message."""
        if not self.buf:
            if not self._fill(stop_event, ignore_timeouts):
                return None

        if self.buf[0] == 0x24:  # ord('$')
            out = bytearray()
            while True:
                while len(self.buf) < 4:
                    if out:
                        return ("rtp", bytes(out))
                    if not self._fill(stop_event, ignore_timeouts):
                        return None
                if self.buf[0] != 0x24:
                    break
                length = int.from_bytes(self.buf[2:4], "big")
                total_len = 4 + length
                if len(self.buf) < total_len:
                    if out:
                        return ("rtp", bytes(out))
                    while len(self.buf) < total_len:
                        if not self._fill(stop_event, ignore_timeouts):
                            return None
                out.extend(self.buf[:total_len])
                del self.buf[:total_len]
                if not self.buf or len(out) >= 65536:
                    break
            return ("rtp", bytes(out))

        while b"\r\n\r\n" not in self.buf:
            if len(self.buf) > 65536:
                return None
            if not self._fill(stop_event, ignore_timeouts):
                return None

        hdr_end = self.buf.index(b"\r\n\r\n") + 4
        header_text = bytes(self.buf[:hdr_end]).decode("latin-1")
        m_len = re.search(r"(?im)^Content-Length:\s*(\d+)\s*$", header_text)
        body_len = int(m_len.group(1)) if m_len else 0
        total_len = hdr_end + body_len
        while len(self.buf) < total_len:
            if not self._fill(stop_event, ignore_timeouts):
                return None
        payload = bytes(self.buf[:total_len])
        del self.buf[:total_len]
        return ("rtsp", payload)


def _read_rtsp_message(
    sock: socket.socket,
    first_byte: bytes | None = None,
    stop_event: threading.Event | None = None,
    ignore_timeouts: bool = False,
) -> tuple[str, bytes] | None:
    """Read either an interleaved RTP packet ('$') or a full RTSP text message from sock."""
    reader = _BufferedSocketReader(sock)
    if first_byte:
        reader.buf.extend(first_byte)
    return reader.read_message(stop_event=stop_event, ignore_timeouts=ignore_timeouts)


def _parse_digest_params(header_val: str) -> dict[str, str]:
    params: dict[str, str] = {}
    for m in re.finditer(r'(\w+)\s*=\s*(?:"([^"]*)"|([^\s,]+))', header_val):
        params[m.group(1).lower()] = m.group(2) if m.group(2) is not None else m.group(3)
    return params


def compute_authorization_header(
    www_auth: str,
    method: str,
    uri: str,
    username: str,
    password: str,
    nc_counter: int,
) -> str | None:
    """Compute RTSP Basic or Digest (MD5 / SHA-256 / SHA-512) Authorization header."""
    val = www_auth.strip()
    if val.lower().startswith("basic"):
        token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        return f"Basic {token}"

    if not val.lower().startswith("digest"):
        return None

    params = _parse_digest_params(val)
    realm = params.get("realm", "")
    nonce = params.get("nonce", "")
    alg = params.get("algorithm", "MD5").upper()
    qop_raw = params.get("qop", "")
    opaque = params.get("opaque", "")

    if "512" in alg:
        hash_fn = hashlib.sha512
    elif "256" in alg:
        hash_fn = hashlib.sha256
    else:
        hash_fn = hashlib.md5

    def h(s: str) -> str:
        return hash_fn(s.encode("utf-8")).hexdigest()

    ha1 = h(f"{username}:{realm}:{password}")
    if alg.endswith("-SESS"):
        cnonce = os.urandom(8).hex()
        ha1 = h(f"{ha1}:{nonce}:{cnonce}")
    else:
        cnonce = os.urandom(8).hex()

    ha2 = h(f"{method}:{uri}")

    qop_choices = [q.strip().lower() for q in qop_raw.split(",") if q.strip()]
    if "auth" in qop_choices:
        nc_str = f"{nc_counter:08x}"
        response = h(f"{ha1}:{nonce}:{nc_str}:{cnonce}:auth:{ha2}")
        parts = [
            f'username="{username}"',
            f'realm="{realm}"',
            f'nonce="{nonce}"',
            f'uri="{uri}"',
            f'algorithm="{alg}"',
            f'response="{response}"',
            'qop=auth',
            f'nc={nc_str}',
            f'cnonce="{cnonce}"',
        ]
    else:
        response = h(f"{ha1}:{nonce}:{ha2}")
        parts = [
            f'username="{username}"',
            f'realm="{realm}"',
            f'nonce="{nonce}"',
            f'uri="{uri}"',
            f'algorithm="{alg}"',
            f'response="{response}"',
        ]
    if opaque:
        parts.append(f'opaque="{opaque}"')
    return "Digest " + ", ".join(parts)


def probe_rtsp_requires_auth_relay(rtsp_url: str, timeout_sec: float = 3.0) -> bool:
    """Return True when the RTSP camera requests SHA-256/SHA-512 Digest auth unsupported by OpenCV FFmpeg."""
    parsed = urlparse(rtsp_url)
    if parsed.scheme.lower() != "rtsp" or not parsed.hostname or not parsed.username:
        return False
    host = parsed.hostname
    port = parsed.port or 554
    clean_uri = urlunparse(("rtsp", f"{host}:{port}", parsed.path, parsed.params, parsed.query, ""))
    sock = None
    try:
        sock = socket.create_connection((host, port), timeout=min(timeout_sec, 3.0))
        sock.settimeout(min(timeout_sec, 3.0))
        req = f"DESCRIBE {clean_uri} RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n\r\n"
        sock.sendall(req.encode("latin-1"))
        msg = _read_rtsp_message(sock)
        if msg and msg[0] == "rtsp":
            text = msg[1].decode("latin-1", "ignore")
            if re.search(r"(?im)^WWW-Authenticate:.*algorithm\s*=\s*\"?SHA-(256|512)", text):
                return True
    except Exception:
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
    return False


class RTSPAuthRelay:
    """Local loopback RTSP proxy that authenticates upstream SHA-256/SHA-512/MD5 RTSP cameras."""

    def __init__(self, target_rtsp_url: str, timeout_sec: float = 5.0) -> None:
        self.target_rtsp_url = target_rtsp_url
        self.timeout_sec = max(2.0, float(timeout_sec))

        parsed = urlparse(target_rtsp_url)
        self._cam_host = parsed.hostname or ""
        self._cam_port = parsed.port or 554
        self._username = unquote(parsed.username) if parsed.username else ""
        self._password = unquote(parsed.password) if parsed.password else ""
        self._path_query = parsed.path or ""
        if parsed.query:
            self._path_query += f"?{parsed.query}"

        self._server_sock: socket.socket | None = None
        self._local_port: int = 0
        self._stop_event = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._active_sockets: list[socket.socket] = []
        self._sock_lock = threading.Lock()

    @property
    def local_rtsp_url(self) -> str:
        return f"rtsp://127.0.0.1:{self._local_port}{self._path_query}"

    def start(self) -> str:
        self.stop()
        self._stop_event.clear()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        srv.settimeout(0.5)
        self._server_sock = srv
        self._local_port = int(srv.getsockname()[1])
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name=f"RTSPRelay-{self._cam_host}:{self._local_port}",
            daemon=True,
        )
        self._accept_thread.start()
        return self.local_rtsp_url

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        with self._sock_lock:
            for s in self._active_sockets:
                try:
                    s.close()
                except OSError:
                    pass
            self._active_sockets.clear()
        if self._accept_thread and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.5)
        self._accept_thread = None

    def _register_sock(self, s: socket.socket) -> None:
        with self._sock_lock:
            self._active_sockets.append(s)

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set() and self._server_sock is not None:
            try:
                client_sock, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._register_sock(client_sock)
            t = threading.Thread(target=self._handle_session, args=(client_sock,), daemon=True)
            t.start()

    def _handle_session(self, client_sock: socket.socket) -> None:
        cam_sock: socket.socket | None = None
        try:
            cam_sock = socket.create_connection((self._cam_host, self._cam_port), timeout=self.timeout_sec)
            cam_sock.settimeout(max(10.0, self.timeout_sec * 2.0))
            client_sock.settimeout(0.5)
            _tune_stream_sock(cam_sock)
            _tune_stream_sock(client_sock)
            self._register_sock(cam_sock)
        except Exception as exc:
            logger.debug("Relay failed connecting to %s:%s (%s)", self._cam_host, self._cam_port, exc)
            try:
                client_sock.close()
            except OSError:
                pass
            return

        state: dict[str, object] = {
            "www_auth": None,
            "nc": 0,
            "pending_req": None,  # (method, uri, headers_lines, body_bytes, auth_retries)
        }
        send_lock = threading.Lock()
        session_stop = threading.Event()

        def _rewrite_to_camera(raw_msg: bytes) -> tuple[str, str, list[str], bytes]:
            text = raw_msg.decode("latin-1")
            head, _, body = text.partition("\r\n\r\n")
            lines = head.split("\r\n")
            req_line = lines[0]
            parts = req_line.split(" ", 2)
            method = parts[0] if len(parts) > 0 else "OPTIONS"
            uri = parts[1] if len(parts) > 1 else "/"
            ver = parts[2] if len(parts) > 2 else "RTSP/1.0"

            # Rewrite 127.0.0.1:<local_port> -> camera host:port
            uri = re.sub(
                rf"rtsp://127\.0\.0\.1:{self._local_port}",
                f"rtsp://{self._cam_host}:{self._cam_port}",
                uri,
                flags=re.IGNORECASE,
            )
            new_headers: list[str] = [f"{method} {uri} {ver}"]
            for line in lines[1:]:
                low = line.lower()
                if low.startswith("authorization:"):
                    continue
                if low.startswith("host:"):
                    new_headers.append(f"Host: {self._cam_host}:{self._cam_port}")
                else:
                    new_headers.append(line)
            return method, uri, new_headers, body.encode("latin-1")

        def _build_outbound(method: str, uri: str, headers: list[str], body: bytes) -> bytes:
            out_lines = list(headers)
            www_auth = state["www_auth"]
            if isinstance(www_auth, str) and self._username:
                state["nc"] = int(state["nc"]) + 1
                auth_hdr = compute_authorization_header(
                    www_auth,
                    method,
                    uri,
                    self._username,
                    self._password,
                    int(state["nc"]),
                )
                if auth_hdr:
                    out_lines.append(f"Authorization: {auth_hdr}")
            return ("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1") + body

        def _rewrite_to_client(raw_msg: bytes) -> bytes:
            hdr_end = raw_msg.index(b"\r\n\r\n") + 4
            head_text = raw_msg[:hdr_end - 4].decode("latin-1")
            body_bytes = raw_msg[hdr_end:]

            # Rewrite camera host/port inside headers and SDP body
            cam_pattern = re.compile(
                rf"rtsp://{re.escape(self._cam_host)}(?::{self._cam_port})?",
                flags=re.IGNORECASE,
            )
            local_prefix = f"rtsp://127.0.0.1:{self._local_port}"
            if body_bytes:
                body_str = body_bytes.decode("latin-1")
                body_str = cam_pattern.sub(local_prefix, body_str)
                body_bytes = body_str.encode("latin-1")

            out_lines: list[str] = []
            saw_cl = False
            for idx, line in enumerate(head_text.split("\r\n")):
                if idx == 0:
                    out_lines.append(line)
                    continue
                low = line.lower()
                if low.startswith("content-length:"):
                    out_lines.append(f"Content-Length: {len(body_bytes)}")
                    saw_cl = True
                elif low.startswith(("content-base:", "content-location:", "location:")):
                    out_lines.append(cam_pattern.sub(local_prefix, line))
                else:
                    out_lines.append(line)
            if body_bytes and not saw_cl:
                out_lines.append(f"Content-Length: {len(body_bytes)}")
            return ("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1") + body_bytes

        def _client_to_cam() -> None:
            reader = _BufferedSocketReader(client_sock)
            try:
                while not self._stop_event.is_set() and not session_stop.is_set():
                    msg = reader.read_message(stop_event=session_stop, ignore_timeouts=True)
                    if msg is None:
                        break
                    kind, payload = msg
                    if kind == "rtp":
                        with send_lock:
                            cam_sock.sendall(payload)
                        continue
                    method, uri, headers, body = _rewrite_to_camera(payload)
                    with send_lock:
                        state["pending_req"] = (method, uri, headers, body, 0)
                        cam_sock.sendall(_build_outbound(method, uri, headers, body))
            except OSError:
                pass
            finally:
                session_stop.set()

        def _cam_to_client() -> None:
            reader = _BufferedSocketReader(cam_sock)
            try:
                while not self._stop_event.is_set() and not session_stop.is_set():
                    msg = reader.read_message(stop_event=session_stop, ignore_timeouts=False)
                    if msg is None:
                        break
                    kind, payload = msg
                    if kind == "rtp":
                        client_sock.sendall(payload)
                        continue

                    text = payload.decode("latin-1", "ignore")
                    status_line = text.split("\r\n", 1)[0]
                    if " 401 " in status_line:
                        # Prefer Digest challenge over Basic if multiple WWW-Authenticate headers exist
                        challenges = re.findall(r"(?im)^WWW-Authenticate:\s*(.+)$", text)
                        chosen = None
                        for ch in challenges:
                            if ch.strip().lower().startswith("digest"):
                                chosen = ch.strip()
                                break
                        if chosen is None and challenges:
                            chosen = challenges[0].strip()

                        pending = state.get("pending_req")
                        if chosen and isinstance(pending, tuple) and pending[4] < 2 and self._username:
                            method, uri, headers, body, retries = pending
                            state["www_auth"] = chosen
                            state["nc"] = 0
                            state["pending_req"] = (method, uri, headers, body, retries + 1)
                            with send_lock:
                                cam_sock.sendall(_build_outbound(method, uri, headers, body))
                            continue

                    client_sock.sendall(_rewrite_to_client(payload))
            except OSError:
                pass
            finally:
                session_stop.set()

        t_up = threading.Thread(target=_client_to_cam, daemon=True)
        t_up.start()
        _cam_to_client()
        session_stop.set()
        for s in (client_sock, cam_sock):
            try:
                s.close()
            except OSError:
                pass
        t_up.join(timeout=1.0)
