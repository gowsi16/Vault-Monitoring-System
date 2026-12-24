"""Additive persistence in the existing SQLite file; encrypted evidence at rest."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2


def utcnow():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, db_path: Path, root: Path, cipher):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.cipher = cipher
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS phase1_sessions (
          id TEXT PRIMARY KEY, active INTEGER NOT NULL, started TEXT NOT NULL, data TEXT NOT NULL);
        CREATE UNIQUE INDEX IF NOT EXISTS phase1_one_active ON phase1_sessions(active) WHERE active=1;
        CREATE TABLE IF NOT EXISTS phase1_access (
          id INTEGER PRIMARY KEY, timestamp TEXT, actor TEXT, action TEXT, reference TEXT);
        CREATE TABLE IF NOT EXISTS phase1_movements (event_key TEXT PRIMARY KEY, session_id TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS phase1_sequences (prefix TEXT PRIMARY KEY, value INTEGER NOT NULL);
        """)
        self.db.commit()

    def new_id(self, branch, timestamp):
        prefix = f"VLT-{branch}-{timestamp[:10].replace('-', '')}"
        with self.lock, self.db:
            self.db.execute("INSERT INTO phase1_sequences VALUES (?,1) ON CONFLICT(prefix) DO UPDATE SET value=value+1", (prefix,))
            number = self.db.execute("SELECT value FROM phase1_sequences WHERE prefix=?", (prefix,)).fetchone()[0]
        return f"{prefix}-{number:04d}"

    def save(self, session):
        raw = json.dumps(session, allow_nan=False)
        with self.lock, self.db:
            self.db.execute("INSERT INTO phase1_sessions VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET active=excluded.active,data=excluded.data",
                            (session["id"], int(session["end"] is None), session["start"], raw))
            self.db.executemany("INSERT OR IGNORE INTO phase1_movements VALUES (?,?)",
                                [(e["key"], session["id"]) for e in session["events"] if "camera_track" in e["details"]])

    def movement_seen(self, key):
        with self.lock:
            return self.db.execute("SELECT 1 FROM phase1_movements WHERE event_key=?", (key,)).fetchone() is not None

    def active(self):
        with self.lock:
            row = self.db.execute("SELECT data FROM phase1_sessions WHERE active=1").fetchone()
        return json.loads(row[0]) if row else None

    def get(self, sid):
        with self.lock:
            row = self.db.execute("SELECT data FROM phase1_sessions WHERE id=?", (sid,)).fetchone()
        return json.loads(row[0]) if row else None

    def history(self, search="", start="", end="", branch="", compliance="", alerts=False, limit=200):
        with self.lock:
            rows = self.db.execute("""SELECT data FROM phase1_sessions
              WHERE id LIKE ? AND started >= ? AND (?='' OR substr(started,1,10)<=?)
              AND (?='' OR json_extract(data,'$.branch_id')=?)
              AND (?='' OR json_extract(data,'$.compliance')=?)
              AND (?=0 OR json_array_length(data,'$.alerts')>0)
              ORDER BY started DESC LIMIT ?""",
              (f"%{search}%", start, end, end, branch, branch, compliance, compliance, int(alerts), limit)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def audit(self, actor, action, reference):
        with self.lock, self.db:
            self.db.execute("INSERT INTO phase1_access(timestamp,actor,action,reference) VALUES (?,?,?,?)",
                            (utcnow(), actor, action, reference))

    def put(self, session, relative, data):
        folder = self.root / session["start"][:10] / session["id"]
        target = folder / (relative + ".enc")
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix("." + uuid.uuid4().hex + ".tmp")
        temp.write_bytes(self.cipher._fernet.encrypt(data))
        temp.replace(target)
        return str(target.relative_to(self.root)).replace("\\", "/")

    def image(self, session, relative, frame):
        if frame is None or frame.size == 0:
            return None
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise OSError("Evidence image encoding failed")
        return self.put(session, relative + ".jpg", data.tobytes())

    def read(self, reference, actor):
        path = (self.root / reference).resolve()
        if not path.is_relative_to(self.root) or path.suffix != ".enc":
            raise ValueError("Invalid evidence reference")
        data = self.cipher._fernet.decrypt(path.read_bytes())
        self.audit(actor, "EVIDENCE_READ", reference)
        return data

    def export(self, session):
        self.put(session, "session.json", json.dumps(session, indent=2).encode())
        self.put(session, "events.json", json.dumps(session["events"], indent=2).encode())

    def expire(self, days):
        """Delete only files registered by finalized Phase 1 sessions; keep audit metadata."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self.lock:
            rows = self.db.execute("SELECT data FROM phase1_sessions WHERE active=0 AND started<?", (cutoff,)).fetchall()
        for row in rows:
            s = json.loads(row[0])
            if s.get("evidence_expired"):
                continue
            folder = (self.root / s["start"][:10] / s["id"]).resolve()
            if not folder.is_relative_to(self.root) or folder == self.root:
                continue
            for path in folder.rglob("*.enc"):
                if path.resolve().is_relative_to(folder):
                    path.unlink()
            s["evidence_expired"] = True
            self.save(s)
            self.audit("retention", "EVIDENCE_EXPIRED", s["id"])

    def close(self):
        with self.lock:
            self.db.close()
