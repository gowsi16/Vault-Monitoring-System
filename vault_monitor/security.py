"""Credential encryption and safe RTSP URL handling."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote, unquote, urlparse, urlunparse

from cryptography.fernet import Fernet, InvalidToken


class CredentialCipher:
    """Encrypts and decrypts camera credentials at rest using Fernet symmetric encryption."""

    def __init__(self, key_path: Path | None = None, secret_key: str | None = None) -> None:
        env_key = secret_key or os.environ.get("VAULT_SECRET_KEY")
        if env_key:
            key_bytes = env_key.encode("utf-8")
        elif key_path is not None:
            key_path.parent.mkdir(parents=True, exist_ok=True)
            if key_path.exists():
                key_bytes = key_path.read_bytes().strip()
            else:
                key_bytes = Fernet.generate_key()
                key_path.write_bytes(key_bytes)
                try:
                    os.chmod(key_path, 0o600)
                except OSError:
                    pass
        else:
            key_bytes = Fernet.generate_key()
        self._fernet = Fernet(key_bytes)

    def encrypt(self, plaintext: str) -> str:
        if not plaintext:
            return ""
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    def decrypt(self, ciphertext: str) -> str:
        if not ciphertext:
            return ""
        try:
            return self._fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
        except InvalidToken:
            return ""


def _escape_authority_specials(raw: str) -> str:
    """Escape '#' characters appearing inside URL userinfo before urlparse splits a fragment."""
    if "://" not in raw:
        return raw
    scheme, rest = raw.split("://", 1)
    slash_idx = rest.find("/")
    authority = rest if slash_idx < 0 else rest[:slash_idx]
    tail = "" if slash_idx < 0 else rest[slash_idx:]
    if "@" in authority and "#" in authority.rsplit("@", 1)[0]:
        userinfo, hostinfo = authority.rsplit("@", 1)
        userinfo = userinfo.replace("#", "%23")
        authority = f"{userinfo}@{hostinfo}"
    return f"{scheme}://{authority}{tail}"


def build_rtsp_url(
    rtsp_url: str,
    ip_address: str = "",
    username: str = "",
    password: str = "",
) -> str:
    """Construct a complete RTSP URL without duplicating credentials.

    Supports RTSP, HTTP/HTTPS, local file paths, 'sim://' synthetic streams, and integer device indices.
    """
    raw = (rtsp_url or "").strip()
    if not raw and ip_address:
        ip_clean = ip_address.strip()
        if ":" in ip_clean and not ip_clean.startswith("["):
            raw = f"rtsp://{ip_clean}/stream1"
        else:
            raw = f"rtsp://{ip_clean}:554/stream1"
    if not raw:
        return ""
    if raw.isdigit() or raw.startswith("sim://") or "://" not in raw:
        return raw

    parsed = urlparse(_escape_authority_specials(raw))
    if parsed.scheme.lower() not in ("rtsp", "rtsps", "http", "https"):
        return raw

    host = parsed.hostname or ip_address.strip()
    if not host:
        return raw

    port_part = f":{parsed.port}" if parsed.port else ""
    eff_user = username or (unquote(parsed.username) if parsed.username else "")
    eff_pass = password or (unquote(parsed.password) if parsed.password else "")

    if eff_user:
        user_enc = quote(eff_user, safe="")
        if eff_pass:
            pass_enc = quote(eff_pass, safe="")
            netloc = f"{user_enc}:{pass_enc}@{host}{port_part}"
        else:
            netloc = f"{user_enc}@{host}{port_part}"
    else:
        netloc = f"{host}{port_part}"

    return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))


def mask_rtsp_url(rtsp_url: str) -> str:
    """Mask any embedded password in an RTSP/HTTP URL for safe logging and UI display."""
    raw = (rtsp_url or "").strip()
    if not raw or "://" not in raw:
        return raw
    parsed = urlparse(_escape_authority_specials(raw))
    if not parsed.username and not parsed.password:
        return raw
    host = parsed.hostname or ""
    port_part = f":{parsed.port}" if parsed.port else ""
    user_part = parsed.username or ""
    if parsed.password is not None:
        netloc = f"{user_part}:****@{host}{port_part}"
    else:
        netloc = f"{user_part}@{host}{port_part}"
    return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))


def strip_rtsp_credentials(rtsp_url: str) -> tuple[str, str, str]:
    """Extract (clean_url_without_creds, username, password) so secrets are never stored plaintext in URL."""
    raw = (rtsp_url or "").strip()
    if not raw or "://" not in raw:
        return raw, "", ""
    parsed = urlparse(_escape_authority_specials(raw))
    if parsed.scheme.lower() not in ("rtsp", "rtsps", "http", "https"):
        return raw, "", ""
    username = unquote(parsed.username) if parsed.username else ""
    password = unquote(parsed.password) if parsed.password else ""
    host = parsed.hostname or ""
    port_part = f":{parsed.port}" if parsed.port else ""
    clean_netloc = f"{host}{port_part}" if host else parsed.netloc
    clean_url = urlunparse((parsed.scheme, clean_netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
    return clean_url, username, password
