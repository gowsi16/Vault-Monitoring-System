from __future__ import annotations

import asyncio
import hmac
import os
import secrets
import time
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from vault_monitor.models.schemas import CameraConfigIn
from .config import Phase1Config


class Login(BaseModel):
    token: str = Field(min_length=1, max_length=512)


class Retake(BaseModel):
    person: str
    kind: str


class Review(BaseModel):
    reason: str = Field(min_length=10, max_length=1000)


def create_app(runtime, auto_start=True, tokens=None):
    if tokens is None:
        admin = os.environ.get("VAULT_ADMIN_TOKEN", "")
        if not admin:
            path = runtime.config.paths.data_dir / ".phase1_admin_token"
            if not path.exists():
                path.write_text(secrets.token_urlsafe(32), encoding="utf-8")
                try:
                    path.chmod(0o600)
                except OSError:
                    pass
            admin = path.read_text(encoding="utf-8").strip()
        tokens = {"admin": admin, "operator": os.environ.get("VAULT_OPERATOR_TOKEN", ""),
                  "viewer": os.environ.get("VAULT_VIEWER_TOKEN", "")}
    tokens = {role: token for role, token in tokens.items() if token}
    if any(len(t) < 24 for t in tokens.values()) or len(set(tokens.values())) != len(tokens):
        raise ValueError("Use distinct authentication tokens of at least 24 characters")
    sessions = {}
    attempts = {}

    @asynccontextmanager
    async def lifespan(app):
        if auto_start:
            runtime.start()
        try:
            yield
        finally:
            if auto_start:
                runtime.stop()

    app = FastAPI(title="Vault Monitoring Phase 1", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.runtime = runtime

    def role_for(request):
        bearer = request.headers.get("authorization", "")
        if bearer.startswith("Bearer "):
            for role, token in tokens.items():
                if hmac.compare_digest(bearer[7:], token):
                    return role
        item = sessions.get(request.cookies.get("vault_session", ""))
        return item[0] if item and item[1] > time.monotonic() else None

    def require(request, roles=("admin", "operator", "viewer")):
        role = role_for(request)
        if not role:
            raise HTTPException(401, "Sign in required")
        if role not in roles:
            raise HTTPException(403, "Role does not permit this action")
        return role

    @app.middleware("http")
    async def protect(request, call_next):
        origin = request.headers.get("origin")
        expected = str(request.base_url).rstrip("/")
        if origin and origin != expected:
            return Response("Cross-origin access denied", status_code=403)
        if request.url.path.startswith("/api/") and request.url.path != "/api/login" and not role_for(request):
            return Response("Sign in required", status_code=401)
        result = await call_next(request)
        result.headers["Cache-Control"] = "no-store"
        result.headers["X-Content-Type-Options"] = "nosniff"
        result.headers["Referrer-Policy"] = "no-referrer"
        result.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'"
        return result

    static = Path(__file__).parent / "web"

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    @app.get("/app.js")
    def js():
        return FileResponse(static / "app.js", media_type="text/javascript")

    @app.get("/style.css")
    def css():
        return FileResponse(static / "style.css", media_type="text/css")

    @app.get("/logo.svg")
    def logo():
        return FileResponse(Path(__file__).parents[1] / "ui/assets/vaultguard_logo.svg")

    @app.post("/api/login")
    def login(payload: Login, request: Request, response: Response):
        host = request.client.host if request.client else "local"
        now = time.monotonic()
        failures = [t for t in attempts.get(host, []) if now-t < 60]
        if len(failures) >= 10:
            raise HTTPException(429, "Too many attempts; retry after one minute")
        for role, token in tokens.items():
            if hmac.compare_digest(payload.token, token):
                for key in list(sessions):
                    if sessions[key][1] <= now:
                        sessions.pop(key)
                if len(sessions) >= 100:
                    raise HTTPException(429, "Too many signed-in sessions")
                sid = secrets.token_urlsafe(32)
                sessions[sid] = (role, now+8*3600)
                response.set_cookie("vault_session", sid, httponly=True, samesite="strict", secure=request.url.scheme == "https", max_age=8*3600)
                runtime.store.audit(role, "LOGIN", host)
                attempts.pop(host, None)
                return {"role": role}
        attempts[host] = failures + [now]
        raise HTTPException(401, "Invalid access token")

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        sessions.pop(request.cookies.get("vault_session", ""), None)
        response.delete_cookie("vault_session")
        return {"ok": True}

    @app.get("/api/state")
    def state(request: Request):
        role = require(request)
        snapshot = runtime.snapshot()
        snapshot["role"] = role
        return snapshot

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        expected = ("https://" if ws.url.scheme == "wss" else "http://") + ws.headers.get("host", "")
        if not role_for(ws) or (ws.headers.get("origin") and ws.headers["origin"] != expected):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            while role_for(ws):
                data = await asyncio.to_thread(runtime.snapshot)
                data["role"] = role_for(ws)
                await ws.send_json(data)
                await asyncio.sleep(.5)
            await ws.close(code=1008)
        except (WebSocketDisconnect, RuntimeError):
            pass

    @app.get("/api/events")
    async def events(request: Request):
        require(request)

        async def stream():
            while role_for(request) and not await request.is_disconnected():
                data = await asyncio.to_thread(runtime.snapshot)
                data["role"] = role_for(request)
                yield "data: " + json.dumps(data) + "\n\n"
                await asyncio.sleep(.5)
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    @app.get("/api/frame/{camera}")
    def frame(camera: int, request: Request):
        require(request)
        if camera not in (runtime.settings.entrance_camera, runtime.settings.vault_camera):
            raise HTTPException(404)
        data = runtime.jpeg(camera)
        if data is None:
            raise HTTPException(503, "Camera unavailable")
        return Response(data, media_type="image/jpeg")

    @app.get("/api/settings")
    def settings(request: Request):
        require(request, ("admin",))
        return runtime.settings.model_dump()

    @app.put("/api/settings")
    def settings_save(payload: Phase1Config, request: Request):
        role = require(request, ("admin",))
        try:
            runtime.configure(payload)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        runtime.store.audit(role, "SETTINGS_UPDATED", "phase1")
        return payload.model_dump()

    @app.get("/api/cameras")
    def cameras(request: Request):
        require(request, ("admin",))
        return runtime.camera_manager.get_all_camera_statuses()

    @app.put("/api/cameras/{camera}")
    def save_camera(camera: int, payload: CameraConfigIn, request: Request):
        role = require(request, ("admin",))
        if payload.id != camera or payload.rtsp_url.startswith("sim://"):
            raise HTTPException(422, "Use a real camera or local recorded video source")
        with runtime.lock, runtime.sessions.lock:
            if runtime.sessions.current:
                raise HTTPException(409, "Cannot change camera configuration during an active session")
            runtime.db.ensure_cameras_up_to(camera)
            result = runtime.camera_manager.save_camera_config(payload)
            if camera in (runtime.settings.entrance_camera, runtime.settings.vault_camera):
                runtime.camera_manager.restart_camera(camera)
            runtime.sequences.pop(camera, None)
        runtime.store.audit(role, "CAMERA_UPDATED", str(camera))
        return result

    @app.post("/api/retake")
    def retake(payload: Retake, request: Request):
        role = require(request, ("admin", "operator"))
        try:
            runtime.sessions.retake(payload.person, payload.kind, role)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True}

    @app.post("/api/finalize-review")
    def review(payload: Review, request: Request):
        role = require(request, ("admin",))
        try:
            runtime.sessions.resolve_review(role, payload.reason)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True}

    @app.get("/api/history")
    def history(request: Request, search: str = "", start: str = "", end: str = "", branch: str = "", compliance: str = "", alerts: bool = False):
        require(request)
        return runtime.store.history(search, start, end, branch, compliance, alerts)

    @app.get("/api/history/{sid}")
    def detail(sid: str, request: Request):
        role = require(request)
        record = runtime.store.get(sid)
        if not record:
            raise HTTPException(404)
        runtime.store.audit(role, "SESSION_READ", sid)
        return record

    @app.post("/api/history/{sid}/report")
    def retry_report(sid: str, request: Request):
        role = require(request, ("admin", "operator"))
        record = runtime.store.get(sid)
        if not record or not record["end"]:
            raise HTTPException(409, "Finalized session required")
        if record.get("evidence_expired"):
            raise HTTPException(410, "Evidence retention period expired")
        record["report_status"] = "PENDING"
        runtime.store.save(record)
        runtime.reports.submit(record)
        runtime.store.audit(role, "REPORT_REQUEST", sid)
        return {"ok": True}

    @app.get("/api/evidence")
    def evidence(reference: str, request: Request):
        role = require(request, ("admin", "operator"))
        # Only references in this session's evidence directory can be served.
        parts = reference.split("/")
        record = runtime.store.get(parts[1]) if len(parts) >= 3 else None
        if not record or record.get("evidence_expired"):
            raise HTTPException(404)
        try:
            data = runtime.store.read(reference, role)
        except (ValueError, OSError):
            raise HTTPException(404) from None
        media = "application/pdf" if reference.endswith(".pdf.enc") else "image/jpeg" if reference.endswith(".jpg.enc") else "application/json"
        return Response(data, media_type=media)

    @app.get("/api/history/{sid}/recordings")
    def recordings(sid: str, request: Request):
        role = require(request, ("admin", "operator"))
        record = runtime.store.get(sid)
        if not record or record.get("evidence_expired"):
            raise HTTPException(404)
        folder = runtime.store.root / record["start"][:10] / record["id"] / "recordings"
        runtime.store.audit(role, "RECORDING_READ", sid)
        return [str(p.relative_to(runtime.store.root)).replace("\\", "/") for p in sorted(folder.rglob("*.jpg.enc"))]

    return app
