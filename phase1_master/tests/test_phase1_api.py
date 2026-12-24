import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vault_monitor.config import AppPaths, RuntimeConfig
from vault_monitor.phase1.api import create_app
from vault_monitor.phase1.runtime import Phase1Runtime


@pytest.fixture
def client(tmp_path):
    runtime=Phase1Runtime(RuntimeConfig(paths=AppPaths(root=tmp_path)))
    app=create_app(runtime,auto_start=False,tokens={"admin":"a"*32,"operator":"o"*32,"viewer":"v"*32})
    with TestClient(app) as client:
        yield client,runtime
    runtime.stop()


def login(client, role="admin"):
    token={"admin":"a","operator":"o","viewer":"v"}[role]*32
    response=client.post("/api/login",json={"token":token})
    assert response.status_code==200


def test_authentication_and_role_boundaries(client):
    c,r=client
    assert c.get("/api/state").status_code==401
    assert c.get("/").status_code==200
    login(c,"viewer")
    assert c.get("/api/state").status_code==200
    assert c.get("/api/settings").status_code==403
    assert c.get("/api/evidence?reference=bad").status_code==403
    assert c.post("/api/retake",json={"person":"P1","kind":"face"}).status_code==403
    c.post("/api/logout")
    assert c.get("/api/state").status_code==401


def test_api_state_websocket_and_disabled_legacy(client):
    c,r=client;login(c)
    with c.websocket_connect("/ws") as ws:
        data=ws.receive_json()
        assert data["session"] is None and not any(data["features"].values())
        with r.sessions.lock:r.sessions._start()
        data=ws.receive_json()
        assert data["session"]["id"].startswith("VLT-")
    assert c.get("/api/rfid/cards").status_code==404
    assert c.get("/api/persons").status_code==404


def test_settings_api_and_history(client):
    c,r=client;login(c)
    config=c.get("/api/settings").json();config["branch_name"]="Test branch"
    assert c.put("/api/settings",json=config).status_code==200
    assert r.settings.branch_name=="Test branch"
    r.sessions._start()
    assert c.put("/api/settings",json=config).status_code==409
    r.sessions.alert("REVIEW","Check required",review=True)
    assert c.post("/api/finalize-review",json={"reason":"Physical inspection completed; uncertain movement retained."}).status_code==200
    history=c.get("/api/history?branch=BR001&alerts=true").json()
    assert len(history)==1 and history[0]["compliance"]=="REVIEW REQUIRED"
    assert c.get("/api/history?branch=other").json()==[]


def test_invalid_and_cross_origin_requests(client):
    c,r=client;login(c)
    assert c.post("/api/logout",headers={"Origin":"https://other.invalid"}).status_code==403
    config=c.get("/api/settings").json();config["face_embeddings"]=True
    assert c.put("/api/settings",json=config).status_code==422
    assert c.get("/api/frame/1").status_code==503
    assert c.get("/api/frame/63").status_code==404
    assert c.get("/api/evidence?reference=../../key.enc").status_code==404


def test_runtime_start_stop_without_camera_or_models(client):
    c,r=client;login(c)
    r.start();time.sleep(.3)
    assert r.thread.is_alive()
    assert c.get("/api/state").status_code==200
    assert not (r.config.paths.data_dir/"vault_persons.db").exists()


def test_synthetic_camera_rejected(client):
    c,r=client;login(c)
    assert c.put("/api/cameras/1",json={"id":1,"name":"Test","rtsp_url":"sim://test"}).status_code==422


def test_frontend_assets_security_headers(client):
    c,r=client
    for path in ("/","/style.css","/app.js","/logo.svg"):
        response=c.get(path)
        assert response.status_code==200
        assert response.headers["Cache-Control"]=="no-store"
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
