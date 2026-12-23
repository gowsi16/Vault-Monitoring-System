"""Versioned, immutable inference configurations. Identity data lives outside this registry."""
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack,contextmanager
import sqlite3
import json
import threading
import time
import logging
import yaml
import cv2
import numpy as np
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
from vault_monitor.ai.identity import Encoder
from vault_monitor.ai.tracker import PersonTrackingEngine
from vault_monitor.ai.live_gallery import Gallery
from .runtime import Network, isolate


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    detector: str
    reid: str
    provider: Literal["CPU","CUDA"]
    threads: int = Field(ge=1, le=16)
    resolution: int = Field(ge=160,le=1280,multiple_of=32)
    confidence: float = Field(gt=0,lt=1)
    person_class: Literal[0]
    masks: bool
    fps: float = Field(ge=1,le=30)
    height: int = Field(ge=64,le=1024)
    width: int = Field(ge=32,le=512)
    normalization: Literal["imagenet","unit"]
    extract: bool
    reid_every: int = Field(ge=1,le=60)
    similarity: float = Field(gt=0,le=1)
    margin: float = Field(gt=0,lt=1)
    novel: float = Field(gt=0,lt=1)
    observations: int = Field(ge=3,le=10)
    confirm_seconds: float = Field(gt=0,le=30)
    references: int = Field(ge=3,le=10)
    unknown: Literal["Unknown","Unknown / review"]
    activation: float = Field(gt=0,lt=1)
    buffer: int = Field(ge=5,le=300)
    matching: float = Field(gt=0,lt=1)
    persist: bool


class Registry:
    def __init__(self, root, data):
        self.root = Path(root)
        self.data = Path(data)
        self.path = self.data / "model_registry.db"
        self.log = logging.getLogger(str(self.path))
        self.log.setLevel(logging.INFO)
        if not self.log.handlers:
            from logging.handlers import RotatingFileHandler
            self.log.addHandler(RotatingFileHandler(self.data/"model_manager.log",maxBytes=500000,backupCount=2))
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS versions(
              id INTEGER PRIMARY KEY, config TEXT UNIQUE, hashes TEXT, status TEXT, detail TEXT DEFAULT '',
              loaded TEXT, active INTEGER DEFAULT 0, previous INTEGER)""")
        rows = self.rows()
        if not rows:
            cfg = {}
            for name in ("model_manager","bytetrack"):
                cfg.update(yaml.safe_load((self.root/"configs"/(name+".yaml")).read_text()))
            self.save(cfg)
        else:
            # Upgrade untouched legacy v1 defaults (similarity=0.84, confirm=8.0, threads=2)
            # to empirically calibrated Re-ID settings while preserving user-created versions.
            legacy = next((r for r in rows if r["id"] == 1 and r["active"]), None)
            if legacy is not None:
                try:
                    c_old = json.loads(legacy["config"])
                    if (
                        c_old.get("reid") == "osnet_x0_5.onnx"
                        and abs(float(c_old.get("similarity", 0.0)) - 0.84) < 1e-6
                        and abs(float(c_old.get("novel", 0.0)) - 0.58) < 1e-6
                        and abs(float(c_old.get("confirm_seconds", 0.0)) - 8.0) < 1e-6
                    ):
                        cfg = {}
                        for name in ("model_manager", "bytetrack"):
                            cfg.update(yaml.safe_load((self.root / "configs" / (name + ".yaml")).read_text()))
                        new_v = self.save(cfg)
                        with self.connect() as db:
                            db.execute("UPDATE versions SET active=0,status='Disabled' WHERE id!=?", (new_v,))
                            db.execute("UPDATE versions SET active=1,status='Validation Required',previous=1 WHERE id=?", (new_v,))
                except Exception:
                    self.log.exception("Skipped legacy config calibration migration")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM versions ORDER BY id DESC")]

    def row(self, version):
        return next(r for r in self.rows() if r["id"]==version)

    def file(self, path):
        return (self.root/"models"/path).resolve()

    def hashes(self,c):
        return {k:sha256(p.read_bytes()).hexdigest() if p.is_file() else None
                for k in ("detector","reid") for p in [self.file(getattr(c,k))]}

    def save(self, values):
        c = Settings(**values)
        if c.extract and not c.persist:
            raise ValueError("Tracking persistence is required for temporal identification")
        if c.extract and not c.masks:
            raise ValueError("Embedding extraction requires person masks")
        if c.novel >= c.similarity or c.references < c.observations:
            raise ValueError("Require novel < similarity and references >= observations")
        hashes = self.hashes(c)
        # Preserve imported versions even if the source is later replaced.
        for kind,digest in hashes.items():
            path = self.file(getattr(c,kind))
            if digest and not path.is_relative_to(self.root/"models"):
                if path.suffix.lower() != ".onnx":
                    raise ValueError("Select an ONNX file")
                import shutil
                target = self.data/"model_uploads"/(digest+".onnx")
                target.parent.mkdir(parents=True,exist_ok=True)
                for existing in self.rows():
                    source = self.file(json.loads(existing["config"])[kind])
                    if (json.loads(existing["hashes"])[kind] == digest and source.is_file()
                            and sha256(source.read_bytes()).hexdigest()==digest):
                        target = source
                        break
                if not target.exists():
                    shutil.copyfile(path,target)
                if sha256(target.read_bytes()).hexdigest() != digest:
                    raise ValueError("Import failed integrity check")
                c = c.model_copy(update={kind:str(target)})
        config = c.model_dump_json()
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO versions(config,hashes,status) VALUES(?,?,'Validation Required')",
                       (config,json.dumps(hashes)))
            version = db.execute("SELECT id FROM versions WHERE config=?", (config,)).fetchone()[0]
        self.log.info("Saved v%s", version)
        return version


class Bundle:
    def __init__(self, registry, row, previous=None):
        self.version = row["id"]
        self.cfg = c = Settings.model_validate_json(row["config"])
        self.hashes = registry.hashes(c)
        for key, digest in json.loads(row["hashes"]).items():
            if digest and self.hashes[key] != digest:
                raise ValueError(f"{key} changed on disk. Upload it as a new version.")
        self.models = {}
        self.last_error = ""
        self.metrics = {}
        self.local = threading.local()
        self.counts = {i: 0 for i in range(1, 6)}
        for kind in ("detector","reid"):
            if kind=="reid" and not c.extract:
                continue
            fields = ("resolution","confidence","masks") if kind=="detector" else ("height","width","normalization")
            if (previous and kind in previous.models and previous.hashes[kind]==self.hashes[kind]
                    and all(getattr(c,k)==getattr(previous.cfg,k) for k in (*fields,"provider","threads"))):
                self.models[kind]=previous.models[kind]
            else:
                self.models[kind]=Network(kind,registry.file(getattr(c,kind)),c)
        self.tracker = PersonTrackingEngine("bytetrack",round(c.fps),c.buffer)
        self.encoder = Encoder(self.embed)
        self.validate_outputs()

    def validate_outputs(self):
        # Verify decoding using a bundled positive example, not just tensor shapes.
        from ultralytics.utils import ASSETS
        frame = cv2.imread(str(ASSETS/"bus.jpg"))
        if frame is None:
            raise ValueError("Ultralytics test image bus.jpg unavailable")
        detector = self.models["detector"]
        results = detector.run(frame, validation=True)
        masks = [isolate(frame,p.bbox,results) for p,_ in results]
        samples = [s.isolated_crop_bgr for s in masks if s.segmented and .1<s.foreground_ratio<.99]
        if not samples:
            raise ValueError("Sample inference produced no usable person masks")
        self.check = f"{len(samples)} person masks"
        if "reid" in self.models:
            encode = self.models["reid"].run
            vectors = np.stack([encode(crop) for crop in samples])
            positives = [v @ encode(cv2.convertScaleAbs(img,alpha=.9,beta=5)) for v,img in zip(vectors,samples)]
            negatives = (vectors @ vectors.T)[np.triu_indices(len(vectors),1)]
            self.check += f"; lighting repeat min {min(positives):.3f}"
            if negatives.size:
                self.check += f"; different boxes max {max(negatives):.3f}"
            self.check += " (sample only, calibrate at site)"

    def measure(self, name, start):
        camera = getattr(self.local,"camera",0)
        now = time.perf_counter()
        old = self.metrics.get((camera,name))
        fps = 1/max(.0001,now-old[0]) if old else 0
        self.metrics[camera,name]=(now,round((now-start)*1000,2),round(fps,2))

    def track(self, camera, frame):
        self.local.camera = camera
        self.counts[camera] = self.counts.get(camera, 0) + 1
        self.local.skip = (self.counts[camera]-1)%self.cfg.reid_every != 0
        start = time.perf_counter()
        self.local.frame = frame
        try:
            self.local.results = self.models["detector"].run(frame)
        except Exception as exc:
            self.last_error = str(exc)
            raise
        self.measure("detection + segmentation",start)
        t = time.perf_counter()
        tracker = self.tracker.get_tracker(camera)
        if not self.cfg.persist:
            counter = tracker._tracker.ids
            tracker.reset()
            tracker._tracker.ids = counter
        tracker._tracker.args.match_thresh = self.cfg.matching
        tracker._tracker.max_time_lost = self.cfg.buffer
        people = tracker.update([p for p,_ in self.local.results],frame,minimum_confidence=self.cfg.activation)
        self.measure("tracking",t)
        return people

    def segment_person(self, frame, target_bbox, **kwargs):
        results = (self.local.results if getattr(self.local,"frame",None) is frame
                   else self.models["detector"].run(frame))
        return isolate(frame,target_bbox,results)

    def embed(self,crop):
        if "reid" not in self.models:
            return None
        start = time.perf_counter()
        try:
            vector = self.models["reid"].run(crop)
        except Exception as exc:
            self.last_error = str(exc)
            raise
        self.measure("OSNet",start)
        return vector


class ModelManager:
    def __init__(self, system):
        self.system = system
        paths = system.config.paths
        self.registry = Registry(paths.root, paths.db_path.parent)
        self.active = None
        self.legacy = (system.segmentation_engine,system.person_reid.encoder,system.person_reid.cross_camera)
        self.lock = threading.Lock()
        rows = self.registry.rows()
        selected = next((r for r in rows if r["active"]),None)
        if selected or (len(rows)==1 and rows[0]["status"]=="Validation Required"):
            try:
                self.action((selected or rows[0])["id"],"Activate")
            except Exception:
                self.registry.log.exception("Using existing pipeline")

    def close(self):
        """Release live sessions after both workers have stopped. Keep activation on disk."""
        with self.lock:
            if self.active:
                segment,encoder,gallery = self.legacy
                s = self.system
                current = s.person_reid.cross_camera
                s.segmentation_engine = s.person_reid.segmentation_engine = segment
                s.outside_line_engine.segmentation_engine = s.inside_line_engine.segmentation_engine = segment
                s.person_reid.encoder = encoder
                s.person_reid.cross_camera = gallery
                for worker in s.workers.values():
                    worker.bundle = None
                self.active = None
                current.db.close()

    def action(self, version, action):
        if action not in ("Validate","Activate","Rollback","Deactivate"):
            raise ValueError("Invalid registry action")
        with self.lock:
            reg = self.registry
            row = reg.row(version)
            if action=="Rollback":
                if not row["active"] or not row["previous"]:
                    raise ValueError("No previous version")
                version = row["previous"]
                row = reg.row(version)
            candidate = None
            detail = "Existing pipeline restored"
            if action!="Deactivate":
                try:
                    candidate = Bundle(reg,row,self.active)
                    detail = candidate.check+" | "+str({k:v.description for k,v in candidate.models.items()})
                except Exception as exc:
                    with reg.connect() as db:
                        db.execute("UPDATE versions SET status='Error',detail=? WHERE id=?",(str(exc),version))
                        if self.active is None:
                            db.execute("UPDATE versions SET active=0 WHERE id=?", (version,))
                    reg.log.exception("Validation failed v%s",version)
                    raise
                if action=="Validate":
                    with reg.connect() as db:
                        db.execute("UPDATE versions SET status=CASE WHEN active THEN 'Loaded' ELSE 'Not Loaded' END,detail=? WHERE id=?",(detail,version))
                    reg.log.info(detail)
                    return detail
            s = self.system
            with s._session_lock, ExitStack() as guards:
                if s._active_run or any(w._recording_enabled for w in s.workers.values()):
                    raise ValueError("Stop monitoring before switching models")
                if action=="Deactivate" and (not self.active or self.active.version!=version):
                    raise ValueError("Select the active version")
                for worker in s.workers.values():
                    guards.enter_context(worker.frame_lock)
                segment,encoder,gallery = self.legacy
                if candidate:
                    c = candidate.cfg
                    key = sha256(str((candidate.hashes,c.height,c.width,c.normalization)).encode()).hexdigest()[:16]
                    gallery = Gallery(reg.data/f"identity_{key}.sqlite3",c.similarity,c.margin,c.novel)
                    gallery.runtime = candidate
                    segment,encoder = candidate,candidate.encoder
                old = self.active
                with reg.connect() as db:
                    db.execute("UPDATE versions SET active=0,status='Disabled' WHERE active=1")
                    if candidate:
                        db.execute("""UPDATE versions SET active=1,status='Loaded',detail=?,loaded=datetime('now'),
                            hashes=?,previous=coalesce(?,previous) WHERE id=?""",
                            (detail,json.dumps(candidate.hashes),old.version if old and old.version!=version else None,version))
                self.active = candidate
                s.segmentation_engine = s.person_reid.segmentation_engine = segment
                s.outside_line_engine.segmentation_engine = s.inside_line_engine.segmentation_engine = segment
                s.person_reid.encoder = encoder
                previous_gallery = s.person_reid.cross_camera
                s.person_reid.cross_camera = gallery
                for worker in s.workers.values():
                    for engine in (worker.outside_line_engine, worker.inside_line_engine):
                        if engine:
                            engine.segmentation_engine = segment
                    worker.bundle = candidate
                    source_fps = candidate.cfg.fps if candidate else s.config.ai.inference_fps
                    worker.set_inference_fps(min(float(source_fps), max(2.0, 30.0 / max(1, len(s.workers)))))
                if old:
                    previous_gallery.db.close()
                reg.log.info("%s v%s %s",action,version,detail)
                return detail
