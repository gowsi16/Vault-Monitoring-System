"""Local, single-writer gallery and temporal verification for live camera tracks."""
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import sqlite3
import threading
import time

import cv2
import numpy as np

from vault_monitor.ai.identity import unit
from vault_monitor.ai.appearance import extract_appearance_features


@dataclass
class Sample:
    vector: np.ndarray
    image: np.ndarray
    attributes: dict
    encoded: tuple | None = None
    captured: datetime | None = None
    mask: np.ndarray | None = None


def describe(result, encoder):
    if not result.segmented or not .15 <= result.foreground_ratio <= .94:
        return None
    crop, mask = result.isolated_crop_bgr, result.mask_crop
    h, w = mask.shape
    if result.foreground_ratio < .25:
        # Side views can leave substantial padding in a moving tracker box.
        # Only trim it when the mask still covers the height of the person.
        x, y, width, height = cv2.boundingRect(mask)
        if height < .9*h or width < .35*w:
            return None
        crop = crop[y:y+height, x:x+width].copy()
        mask = mask[y:y+height, x:x+width].copy()
        h, w = mask.shape
        if not .25 <= np.mean(mask > 0) <= .94:
            return None
    if h < 100 or not .18 <= w / h <= .85:
        return None
    if any(np.mean(part > 0) < .12 for part in np.array_split(mask, 4)):
        return None
    interior = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if not interior.any() or cv2.Laplacian(gray, cv2.CV_32F)[interior].var() < 25:
        return None
    encoded = encoder(crop)
    if encoded is None or not np.isfinite(encoded[0]).all() or np.linalg.norm(encoded[0]) < .99:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    parts = []
    for a, b in ((.2, .5), (.5, .9)):
        rows = slice(int(h*a), int(h*b))
        hist = cv2.calcHist([hsv[rows]], [0, 1, 2], mask[rows],
                            [12, 4, 4], [0, 180, 0, 256, 0, 256])
        parts.append(unit(np.sqrt(hist.ravel())))
    vector = unit(np.concatenate([encoded[0], .35*encoded[1], .4*parts[0], .4*parts[1]]))
    return Sample(vector, crop, extract_appearance_features(crop, mask), encoded, mask=mask)


class Gallery:
    def __init__(self, path, accept=.84, margin=.07, novel=.58):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS profiles(
                id INTEGER PRIMARY KEY, first_seen TEXT, last_seen TEXT, vector BLOB);
            CREATE TABLE IF NOT EXISTS samples(
                person INTEGER, png BLOB, vector BLOB, attributes TEXT);
            CREATE TABLE IF NOT EXISTS history(
                camera INTEGER, track INTEGER, first_seen TEXT, last_seen TEXT,
                person INTEGER, score REAL);
        """)
        if "run_id" not in {row[1] for row in self.db.execute("PRAGMA table_info(history)")}:
            self.db.execute("ALTER TABLE history ADD COLUMN run_id INTEGER")
        self.profiles = {pid: np.frombuffer(blob, np.float32)
                         for pid, blob in self.db.execute("SELECT id,vector FROM profiles")}
        self.accept, self.margin, self.novel = accept, margin, novel
        self.windows = {}
        self.history = {}
        self.last_frame = {}
        self.runtime = None

    @property
    def options(self):
        return self.runtime.cfg if self.runtime else None

    def clear_camera(self, camera):
        with self.lock:
            self.last_frame.pop(camera, None)
            for key in list(self.windows):
                if key[0] == camera:
                    del self.windows[key]
                    self.history.pop(key, None)

    def rank(self, vector, references=None):
        references = self.profiles if references is None else references
        scores = sorted(((float(np.clip(vector @ ref, -1, 1)), pid)
                         for pid, ref in references.items()), reverse=True)
        if not scores:
            return None, None
        score, pid = scores[0]
        if score < self.accept or (len(scores) > 1 and score - scores[1][0] < self.margin):
            return None, score
        return pid, score

    def doorway_vectors(self, track, camera=2):
        """Use only the segmented Camera 2 observations, independent of enrollment."""
        with self.lock:
            samples = self.windows.get((camera, track))
            if not samples or len(samples) < (self.options.observations if self.options else 3) or any(s.encoded is None for s in samples):
                return None
            return np.stack([unit(np.asarray(s.encoded[0], np.float32)) for s in samples])

    def entry_vector(self, track, camera=2):
        vectors = self.doorway_vectors(track, camera)
        return unit(vectors.mean(axis=0)).tolist() if vectors is not None else None

    def contains_crossing(self, track, timestamp, camera=2):
        with self.lock:
            return any(s.captured == timestamp for s in self.windows.get((camera, track), ()))

    def get_track_matching_progress(self, camera_id: int, track_id: int) -> tuple[int, int]:
        """Return (collected_samples, required_samples) for an active camera track."""
        required = (
            (self.options.references if camera_id in getattr(self, "outside_ids", {1}) else self.options.observations)
            if self.options
            else (5 if camera_id in getattr(self, "outside_ids", {1}) else 3)
        )
        with self.lock:
            window = self.windows.get((camera_id, track_id))
            return (len(window) if window is not None else 0, required)

    def match_visit(self, track, entries, camera=2):
        vectors = self.doorway_vectors(track, camera)
        if vectors is None or not entries:
            return None, None
        refs = {sid: np.asarray(value, np.float32) for sid, value in entries.items()}
        if any(v.shape != vectors[0].shape or not np.isfinite(v).all() for v in refs.values()):
            return None, None
        sid, score = self.rank(unit(vectors.mean(axis=0)), refs)
        if sid is None or any(self.rank(v, refs)[0] != sid for v in vectors):
            return None, score
        return sid, score

    def decide(self, cam, samples, stamp, first_seen, enroll):
        required = (self.options.references if cam in getattr(self, "outside_ids", {1}) else self.options.observations) if self.options else (5 if cam in getattr(self, "outside_ids", {1}) else 3)
        if len(samples) < required:
            return None, None
        vectors = np.stack([s.vector for s in samples])
        center = unit(vectors.mean(axis=0)).astype(np.float32)
        if np.min(vectors @ center) < self.accept:
            return None, None
        pid, score = self.rank(center)
        votes = [self.rank(v) for v in vectors]
        if pid and all(p == pid for p, _ in votes):
            # Short passages must independently agree on clothing and OSNet.
            # The leading block of each stored vector is the OSNet embedding.
            if len(samples) < 5:
                if any(s.encoded is None for s in samples):
                    return None, score
                size = samples[0].encoded[0].size
                deep = {i: unit(ref[:size]) for i, ref in self.profiles.items()}
                if any(self.rank(unit(s.encoded[0]), deep)[0] != pid for s in samples):
                    return None, score
            return pid, score
        if cam in getattr(self, "outside_ids", {1}) and all(s is None or s < self.novel for _, s in votes) and (
                score is None or score < self.novel):
            permanent = enroll(samples) if enroll else None
            pid = self.db.execute("INSERT INTO profiles VALUES(?,?,?,?)",
                                  (permanent, first_seen, stamp, center.tobytes())).lastrowid
            for sample in samples:
                png = cv2.imencode(".png", sample.image)[1].tobytes()
                self.db.execute("INSERT INTO samples VALUES(?,?,?,?)",
                                (pid, png, sample.vector.astype(np.float32).tobytes(),
                                 json.dumps(sample.attributes, default=str)))
            self.profiles[pid] = center
            return pid, None
        return None, score

    def observe(self, cam, tracks, stamp, enroll=None, *, captured=None, blocked=(), run=None):
        """Keep recent good samples on a continuous track. Never vote on a rejected frame."""
        for key in list(self.windows):
            if key[0] == cam and key[1] not in tracks:
                del self.windows[key]
                self.history.pop(key, None)
        answers = {}
        with self.db:
            for tid, sample in tracks.items():
                window = self.windows.setdefault((cam, tid), deque(maxlen=self.options.references if self.options else 5))
                if captured is not None:
                    while window and (captured - window[0].captured).total_seconds() > (self.options.confirm_seconds if self.options else 8):
                        window.popleft()
                if sample is None:
                    if captured is None or tid in blocked:
                        window.clear()
                    answers[tid] = None, None
                    continue
                sample.captured = captured
                window.append(sample)
                first_seen = self.history.get((cam, tid), (None, None, stamp))[2]
                answers[tid] = self.decide(cam, window, stamp, first_seen, enroll)
            ids = [pid for pid, _ in answers.values()]
            for tid, (pid, score) in answers.items():
                if pid and ids.count(pid) > 1:
                    pid = None
                    answers[tid] = None, score
                key = cam, tid
                previous = self.history.get(key)
                if previous and previous[0] == pid:
                    self.db.execute("UPDATE history SET last_seen=?,score=? WHERE rowid=?",
                                    (stamp, score, previous[1]))
                else:
                    row = self.db.execute("INSERT INTO history VALUES(?,?,?,?,?,?,?)",
                                          (cam, tid, stamp, stamp, pid, score, run))
                    self.history[key] = pid, row.lastrowid, previous[2] if previous else stamp
                if pid:
                    self.db.execute("UPDATE profiles SET last_seen=max(last_seen,?) WHERE id=?",
                                    (stamp, pid))
        return answers

    def process(self, service, camera, people, frame, timestamp, run):
        """Serialise shared segmentation and profile writes across the camera workers."""
        with self.lock:
            previous = self.last_frame.get(camera)
            if previous is not None and not 0 < (timestamp - previous).total_seconds() <= (self.options.confirm_seconds if self.options else 8):
                self.clear_camera(camera)
            self.last_frame[camera] = timestamp
            tracks = {}
            skip = self.runtime and (getattr(self.runtime.local,'skip',False) or not self.options.extract)
            blocked = set()
            h, w = frame.shape[:2]
            for person in people:
                tid = person.track_id
                tracks[tid] = None
                x, y, r, b = map(int, person.bbox)
                if any(other is not person and
                       max(0, min(r, other.bbox[2])-max(x, other.bbox[0])) *
                       max(0, min(b, other.bbox[3])-max(y, other.bbox[1])) >
                       .3 * min((r-x)*(b-y), (other.bbox[2]-other.bbox[0])*(other.bbox[3]-other.bbox[1]))
                       for other in people):
                    blocked.add(tid)
                    continue
                if person.confidence < (self.options.confidence if self.options else .5) or not (0 < x < r < w and 0 < y < b < h) or b-y < 100:
                    continue
                result = self.runtime.segment_person(frame,person.bbox) if self.runtime else service.segmentation_engine.segment_person(
                    frame[y:b, x:r], (0, 0, r-x, b-y), native_masks=True)
                if result.segmented:
                    contours, _ = cv2.findContours(result.mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    person.identity_contours = [
                        (cv2.approxPolyDP(c, 2, True).reshape(-1, 2) + [x, y]).tolist() for c in contours]
                    if not skip:
                        tracks[tid] = describe(result, service.encoder)

            def enroll(samples):
                # Allocate IDs in the application's existing permanent person database.
                sample = samples[-1]
                reference = service.snapshot_manager.save_person_reference(
                    sample.image, camera, next(t for t, s in tracks.items() if s is sample), timestamp, run)
                deep = unit(np.mean([s.encoded[0] for s in samples], axis=0))
                row = service.person_db.register_new_person(
                    timestamp=timestamp, vault_status="OUTSIDE", quality_score=0.85 if reference else 0.0,
                    original_snapshot_path=reference, best_snapshot_path=reference, mask_path=None,
                    isolated_image_path=reference, embedding=deep.tolist(), appearance_features=sample.attributes)
                return row["person_id"]

            if skip:
                prior = service.verified_samples.get(camera, {})
                carried = {}
                for tid in tracks:
                    pid, score, sample = prior.get(tid, (None,None,None))
                    if tid in blocked or sample is None or (timestamp-sample.captured).total_seconds()>self.options.confirm_seconds:
                        self.windows.pop((camera,tid),None)
                        pid, score, sample = None, None, None
                    carried[tid] = pid, score, sample
                for key in list(self.windows):
                    if key[0]==camera and key[1] not in tracks:
                        self.windows.pop(key)
                        self.history.pop(key,None)
                return carried
            start = time.perf_counter()
            answers = self.observe(camera, tracks, timestamp.isoformat(), enroll,
                                   captured=timestamp, blocked=blocked, run=run)
            if self.runtime:
                self.runtime.measure("matching",start)
            return {tid: (pid, score, tracks[tid]) for tid, (pid, score) in answers.items()}
