"""Local, single-writer gallery and temporal verification for live camera tracks."""
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import math
import sqlite3
import threading
import time

import cv2
import numpy as np

from vault_monitor.ai.identity import Encoder, unit
from vault_monitor.ai.appearance import extract_appearance_features

logger = logging.getLogger(__name__)
MAX_PROTOTYPES = 6


def _has_hard_colour_conflict(attrs_a: dict | None, attrs_b: dict | None) -> bool:
    """Reject unlikely cross-camera transition matches with blatantly conflicting shirt hues."""
    if not attrs_a or not attrs_b:
        return False
    s1 = str((attrs_a.get("upper_body") or {}).get("shirt_colour", "") or "").lower()
    s2 = str((attrs_b.get("upper_body") or {}).get("shirt_colour", "") or "").lower()
    if not s1 or not s2 or s1 == s2 or "unknown" in s1 or "unknown" in s2:
        return False
    opposites = (
        ({"white", "cream", "yellow"}, {"black", "dark blue", "navy"}),
        ({"red", "crimson", "magenta", "maroon", "orange"}, {"green", "lime", "cyan", "blue"}),
    )
    for group_a, group_b in opposites:
        in_a1 = any(tok in s1 for tok in group_a)
        in_b1 = any(tok in s1 for tok in group_b)
        in_a2 = any(tok in s2 for tok in group_a)
        in_b2 = any(tok in s2 for tok in group_b)
        if (in_a1 and in_b2) or (in_b1 and in_a2):
            return True
    return False


@dataclass
class Sample:
    vector: np.ndarray
    image: np.ndarray
    attributes: dict
    encoded: tuple | None = None
    captured: datetime | None = None
    mask: np.ndarray | None = None
    quality: float = 0.5


def describe(result, encoder):
    if not result.segmented or result.mask_crop is None or not .15 <= result.foreground_ratio <= .94:
        return None
    crop, mask = result.isolated_crop_bgr, result.mask_crop
    if mask.ndim == 3:
        mask = mask[:, :, 0]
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
    if h < 100 or w < 24 or (w / max(1, h)) > 1.35:
        return None
    fg_u8 = (mask > 0).astype(np.uint8)
    rx, ry, rw, rh = cv2.boundingRect(fg_u8)
    if rh < 90 or rw < 24 or not .18 <= rw / rh <= 1.15:
        return None
    tight_mask = mask[ry:ry+rh, rx:rx+rw]
    tight_crop = crop[ry:ry+rh, rx:rx+rw]
    if np.mean(tight_mask > 0) < .22:
        return None
    if any(np.mean(part > 0) < .12 for part in np.array_split(tight_mask, 4)):
        return None
    interior = cv2.erode(tight_mask, np.ones((5, 5), np.uint8)) > 0
    gray = cv2.cvtColor(tight_crop, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F)[interior].var()) if interior.any() else 0.0
    if not interior.any() or lap_var < 25:
        return None
    use_tight = (rw < int(0.92 * w) or rh < int(0.92 * h)) and rh >= 60 and rw >= 20
    enc_crop = tight_crop if use_tight else crop
    enc_mask = tight_mask if use_tight else mask
    if isinstance(encoder, Encoder):
        encoded = encoder(enc_crop, mask=enc_mask)
    else:
        encoded = encoder(enc_crop)
    if encoded is None or not np.isfinite(encoded[0]).all() or np.linalg.norm(encoded[0]) < .99:
        return None
    hsv = cv2.cvtColor(tight_crop, cv2.COLOR_BGR2HSV)
    parts = []
    for a, b in ((.18, .52), (.52, .90)):
        r0 = int(rh * a)
        r1 = max(r0 + 1, int(rh * b))
        rows = slice(r0, r1)
        hist = cv2.calcHist([hsv[rows]], [0, 1, 2], tight_mask[rows],
                            [12, 4, 4], [0, 180, 0, 256, 0, 256])
        parts.append(unit(np.sqrt(hist.ravel())))
    vector = unit(np.concatenate([encoded[0], .25*encoded[1], .36*parts[0], .25*parts[1]]))
    q_sharp = min(1.0, lap_var / 180.0)
    q_size = min(1.0, rh / 320.0)
    q_fill = min(1.0, float(np.mean(tight_mask > 0)) / 0.65)
    quality = round(0.45 * q_sharp + 0.35 * q_size + 0.20 * q_fill, 4)
    return Sample(vector, crop, extract_appearance_features(tight_crop, tight_mask), encoded, mask=mask, quality=quality)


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
        if "run_id" not in {row[1] for row in self.db.execute("PRAGMA table_info(profiles)")}:
            self.db.execute("ALTER TABLE profiles ADD COLUMN run_id INTEGER")
        if "run_id" not in {row[1] for row in self.db.execute("PRAGMA table_info(history)")}:
            self.db.execute("ALTER TABLE history ADD COLUMN run_id INTEGER")
        self.current_run_id: int | None = None
        self.profiles: dict[int, np.ndarray] = {}
        self.prototypes: dict[int, list[np.ndarray]] = {}
        self.profile_attrs: dict[int, dict] = {}
        self._load_profiles(None)
        self.accept, self.margin, self.novel = accept, margin, novel
        self.windows = {}
        self.history = {}
        self.last_frame = {}
        self.recent_outside: dict[int, tuple[datetime, dict]] = {}
        self._track_locks: dict[tuple[int, int], tuple[int, float | None, Sample | None, datetime]] = {}
        self._missing_since: dict[tuple[int, int], datetime] = {}
        self._last_reid_ts: dict[tuple[int, int], datetime] = {}
        self.runtime = None

    def _load_profiles(self, run_id: int | None) -> None:
        self.profiles.clear()
        self.prototypes.clear()
        self.profile_attrs.clear()
        if run_id is None:
            rows = self.db.execute("SELECT id, vector FROM profiles WHERE run_id IS NULL").fetchall()
        else:
            rows = self.db.execute("SELECT id, vector FROM profiles WHERE run_id=?", (int(run_id),)).fetchall()
        for pid, blob in rows:
            vec = unit(np.frombuffer(blob, np.float32).copy())
            self.profiles[pid] = vec
            self.prototypes[pid] = []
        if self.profiles:
            pids = tuple(self.profiles.keys())
            placeholders = ",".join("?" for _ in pids)
            for pid, vblob, attr_txt in self.db.execute(
                f"SELECT person, vector, attributes FROM samples WHERE person IN ({placeholders})", pids
            ):
                if pid in self.prototypes:
                    v = unit(np.frombuffer(vblob, np.float32).copy())
                    if len(self.prototypes[pid]) < MAX_PROTOTYPES and v.shape == self.profiles[pid].shape:
                        if not self.prototypes[pid] or max(float(v @ old) for old in self.prototypes[pid]) <= 0.96:
                            self.prototypes[pid].append(v)
                    if pid not in self.profile_attrs and attr_txt:
                        try:
                            self.profile_attrs[pid] = json.loads(attr_txt)
                        except Exception:
                            pass
        for pid, center in self.profiles.items():
            if not self.prototypes.get(pid):
                self.prototypes[pid] = [center]

    def begin_session(self, run_id: int | None) -> None:
        """Scope active Re-ID profiles cleanly to a single monitoring session."""
        with self.lock:
            self.current_run_id = run_id
            self.windows.clear()
            self.history.clear()
            self.last_frame.clear()
            self.recent_outside.clear()
            self._track_locks.clear()
            self._missing_since.clear()
            self._last_reid_ts.clear()
            self._load_profiles(run_id)

    def _add_prototype(self, pid: int, sample: Sample, save_db: bool = False) -> None:
        center = self.profiles.get(pid)
        if center is None or sample.vector.shape != center.shape:
            return
        protos = self.prototypes.setdefault(pid, [center])
        max_sim = max(float(np.clip(sample.vector @ p, -1, 1)) for p in protos)
        if max_sim > 0.96:
            return
        if len(protos) < MAX_PROTOTYPES:
            protos.append(sample.vector)
            new_center = unit(np.mean(protos, axis=0)).astype(np.float32)
            self.profiles[pid] = new_center
            if save_db:
                png = cv2.imencode(".png", sample.image)[1].tobytes()
                self.db.execute(
                    "INSERT INTO samples VALUES(?,?,?,?)",
                    (pid, png, sample.vector.astype(np.float32).tobytes(), json.dumps(sample.attributes, default=str)),
                )
                self.db.execute("UPDATE profiles SET vector=? WHERE id=?", (new_center.tobytes(), pid))

    @property
    def options(self):
        return self.runtime.cfg if self.runtime else None

    def clear_camera(self, camera):
        with self.lock:
            self.last_frame.pop(camera, None)
            for store in (self.windows, self.history, self._track_locks, self._missing_since, self._last_reid_ts):
                for key in list(store):
                    if key[0] == camera:
                        del store[key]

    def _score_all(self, vector, references=None):
        use_proto = references is None
        references = self.profiles if references is None else references
        if not references:
            return []
        use_center_z = use_proto and self.runtime is not None and len(references) >= 3
        mu = None
        if use_center_z:
            valid = [ref for ref in references.values() if ref.shape == vector.shape]
            if len(valid) >= 3:
                mu = np.mean(valid, axis=0)
            else:
                use_center_z = False
        scored = []
        for pid, ref in references.items():
            if ref.shape != vector.shape:
                continue
            c_sc = float(np.clip(vector @ ref, -1, 1))
            if use_proto:
                protos = self.prototypes.get(pid)
                if protos and len(protos) > 1:
                    p_sc = max(float(np.clip(vector @ p, -1, 1)) for p in protos if p.shape == vector.shape)
                    raw_sc = 0.65 * c_sc + 0.35 * p_sc
                else:
                    raw_sc = c_sc
                if use_center_z and mu is not None:
                    z_sc = float(np.clip(unit(vector - mu) @ unit(ref - mu), -1, 1))
                    sc = 0.85 * raw_sc + 0.15 * (0.5 + 0.5 * z_sc)
                else:
                    sc = raw_sc
            else:
                sc = c_sc
            scored.append((sc, pid))
        scored.sort(reverse=True)
        return scored

    def rank(self, vector, references=None):
        scores = self._score_all(vector, references)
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
            (self.options.references if camera_id in getattr(self, "outside_ids", {2}) else self.options.observations)
            if self.options
            else (5 if camera_id in getattr(self, "outside_ids", {2}) else 3)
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

    def decide(self, cam, samples, stamp, first_seen, enroll, *, occupied_pids=()):
        outside = cam in getattr(self, "outside_ids", {2})
        required = (self.options.references if outside else self.options.observations) if self.options else (5 if outside else 3)
        if len(samples) < required:
            return None, None
        sample_list = list(samples)
        vectors = np.stack([s.vector for s in sample_list])
        center = unit(vectors.mean(axis=0)).astype(np.float32)
        if self.options is None:
            if np.min(vectors @ center) < self.accept:
                return None, None
        else:
            if float(np.percentile(vectors @ center, 20)) < max(0.55, self.accept - 0.08):
                return None, None
        scores = self._score_all(center)
        score = scores[0][0] if scores else None
        second_score = scores[1][0] if len(scores) > 1 else None
        top_pid = scores[0][1] if scores else None
        pid = top_pid if (top_pid is not None and score >= self.accept and (second_score is None or (score - second_score) >= self.margin)) else None
        votes = [self.rank(v) for v in vectors]
        need_votes = len(votes) if self.options is None else math.ceil(len(votes) * 0.6)
        agreed = sum(1 for p, _ in votes if p == pid) if pid is not None else 0
        other_votes = [p for p, _ in votes if p is not None and p != pid]
        if pid is not None and pid not in occupied_pids and agreed >= need_votes and not other_votes:
            if len(sample_list) < 5:
                if any(s.encoded is None for s in sample_list):
                    return None, score
                size = sample_list[0].encoded[0].size
                deep = {i: unit(ref[:size]) for i, ref in self.profiles.items()}
                deep_votes = [self.rank(unit(s.encoded[0]), deep)[0] for s in sample_list]
                if self.options is None:
                    if any(v != pid for v in deep_votes):
                        return None, score
                else:
                    deep_ok = sum(1 for v in deep_votes if v == pid)
                    if deep_ok < max(1, math.ceil(len(deep_votes) * 0.5)) and score < (self.accept + 0.04):
                        return None, score
            if self.runtime is not None and score >= (self.accept + 0.02):
                best_s = max(sample_list, key=lambda s: getattr(s, "quality", 0.5))
                self._add_prototype(pid, best_s, save_db=True)
            return pid, score

        # Cross-camera transition evidence (Camera 1 -> Camera 2):
        # Match using both appearance similarity and recent Camera 1 transition timing.
        if (
            not outside
            and self.runtime is not None
            and top_pid is not None
            and top_pid not in occupied_pids
            and score is not None
            and (second_score is None or (score - second_score) >= self.margin)
            and score >= max(self.novel, self.accept - 0.06)
        ):
            rec = self.recent_outside.get(top_pid)
            if rec is not None:
                last_dt, out_attrs = rec
                try:
                    dt_obj = datetime.fromisoformat(stamp) if isinstance(stamp, str) else stamp
                    gap_s = (dt_obj - last_dt).total_seconds()
                except Exception:
                    gap_s = 999.0
                if -1.0 <= gap_s <= 15.0 and not _has_hard_colour_conflict(out_attrs, sample_list[-1].attributes):
                    return top_pid, score

        can_enroll_novel = outside and all(s is None or s < self.novel for _, s in votes) and (score is None or score < self.novel)
        # In live calibrated mode, avoid leaving distinct non-matching outside people trapped
        # in [novel, accept) when consistently below the acceptance threshold (or distinct from an already-occupied live track).
        simultaneous_distinct = top_pid in occupied_pids and len(sample_list) >= required
        sustained_distinct = len(sample_list) >= (required + 1 if score is not None and score < (self.accept - 0.02) else max(required + 2, 6))
        can_enroll_distinct = (
            outside
            and self.runtime is not None
            and (simultaneous_distinct or sustained_distinct)
            and score is not None
            and score < self.accept
            and agreed == 0
            and float(np.mean(vectors @ center)) >= 0.78
        )
        # Ambiguous appearance is not evidence of a new person. Repeated
        # borderline observations must remain unresolved instead of spawning IDs.
        if can_enroll_novel:
            permanent = enroll(sample_list) if enroll else None
            # The gallery key must be the application's permanent person ID.
            # Previously SQLite allocated an independent rowid here, allowing
            # a cross-camera gallery ID to diverge from the person DB/report ID.
            # That divergence is a direct source of apparent identity changes.
            if permanent is None:
                logger.error("Cannot enroll gallery identity without permanent person ID")
                return None, score
            self.db.execute(
                "INSERT OR REPLACE INTO profiles(id,first_seen,last_seen,vector,run_id) VALUES(?,?,?,?,?)",
                (int(permanent), first_seen, stamp, center.tobytes(), self.current_run_id),
            )
            pid = int(permanent)
            for sample in sample_list:
                png = cv2.imencode(".png", sample.image)[1].tobytes()
                self.db.execute("INSERT INTO samples VALUES(?,?,?,?)",
                                (pid, png, sample.vector.astype(np.float32).tobytes(),
                                 json.dumps(sample.attributes, default=str)))
            self.profiles[pid] = center
            self.prototypes[pid] = [center] + [s.vector for s in sample_list[:MAX_PROTOTYPES - 1]]
            self.profile_attrs[pid] = sample_list[-1].attributes
            return pid, None
        return None, score

    def observe(self, cam, tracks, stamp, enroll=None, *, captured=None, blocked=(), run=None, status_out=None):
        """Keep recent good samples on a continuous track. Never vote on a rejected frame."""
        if captured is None:
            for key in list(self.windows):
                if key[0] == cam and key[1] not in tracks:
                    del self.windows[key]
                    self.history.pop(key, None)
                    self._track_locks.pop(key, None)
        else:
            for key in list(self.windows):
                if key[0] == cam:
                    if key[1] in tracks:
                        self._missing_since.pop(key, None)
                    else:
                        miss_at = self._missing_since.setdefault(key, captured)
                        if (captured - miss_at).total_seconds() > 2.5:
                            del self.windows[key]
                            self.history.pop(key, None)
                            self._track_locks.pop(key, None)
                            self._missing_since.pop(key, None)
                            self._last_reid_ts.pop(key, None)

        answers = {}
        outside = cam in getattr(self, "outside_ids", {2})
        required = (self.options.references if outside else self.options.observations) if self.options else (5 if outside else 3)
        maxlen = max(self.options.references if self.options else 5, required + 2, 6)
        visible_pids: set[int] = set()
        prior_owners: dict[int, int] = {}
        now_cmp = captured or datetime.utcnow()
        for (c_cam, t), l_ent in self._track_locks.items():
            if c_cam != cam:
                continue
            if t in tracks or (captured is not None and (now_cmp - l_ent[3]).total_seconds() <= 2.5):
                prior_owners.setdefault(l_ent[0], t)
        with self.db:
            for tid, sample in tracks.items():
                key = (cam, tid)
                window = self.windows.setdefault(key, deque(maxlen=maxlen))
                if captured is not None:
                    win_sec = self.options.confirm_seconds if self.options else 8.0
                    while window and window[0].captured is not None and (captured - window[0].captured).total_seconds() > win_sec:
                        window.popleft()
                lock_entry = self._track_locks.get(key)
                if sample is None:
                    if captured is None:
                        window.clear()
                        self._track_locks.pop(key, None)
                        answers[tid] = None, None
                    elif tid in blocked and lock_entry is not None and (captured - lock_entry[3]).total_seconds() <= 2.0:
                        l_pid, l_sc, _, _ = lock_entry
                        answers[tid] = l_pid, l_sc
                        visible_pids.add(l_pid)
                        if status_out is not None:
                            status_out[tid] = f"Person {l_pid} Identified"
                    elif tid not in blocked and lock_entry is not None and (captured - lock_entry[3]).total_seconds() <= 2.5:
                        l_pid, l_sc, _, _ = lock_entry
                        answers[tid] = l_pid, l_sc
                        visible_pids.add(l_pid)
                        if status_out is not None:
                            status_out[tid] = f"Person {l_pid} Identified"
                    else:
                        if status_out is not None:
                            if tid in blocked:
                                status_out[tid] = f"Capturing Appearance ({len(window)}/{required})" if len(window) else "Detecting Person"
                            else:
                                status_out[tid] = "Capturing Appearance (Low Quality)" if len(window) else "Detecting Person"
                        answers[tid] = None, None
                    continue
                sample.captured = captured
                window.append(sample)
                first_seen = self.history.get(key, (None, None, stamp))[2]
                blocked_pids = {p for p, owner in prior_owners.items() if owner != tid} | visible_pids
                pid, score = self.decide(cam, window, stamp, first_seen, enroll, occupied_pids=blocked_pids)
                if pid is not None:
                    visible_pids.add(pid)
                    self._track_locks[key] = (pid, score, sample, captured or datetime.utcnow())
                    if outside and captured is not None:
                        self.recent_outside[pid] = (captured, sample.attributes)
                elif lock_entry is not None and captured is not None and (captured - lock_entry[3]).total_seconds() <= 3.0:
                    l_pid = lock_entry[0]
                    if l_pid not in visible_pids:
                        pid, score = l_pid, lock_entry[1]
                        visible_pids.add(pid)
                answers[tid] = pid, score
                if status_out is not None:
                    if pid is not None:
                        status_out[tid] = f"Person {pid} Identified"
                    elif len(window) < required:
                        status_out[tid] = f"Capturing Appearance ({len(window)}/{required})"
                    else:
                        status_out[tid] = "Unknown Person"

            ids = [pid for pid, _ in answers.values() if pid is not None]
            for tid, (pid, score) in answers.items():
                if pid and ids.count(pid) > 1:
                    pid = None
                    answers[tid] = None, score
                    if status_out is not None:
                        status_out[tid] = "Unknown Person"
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
            t_start = time.perf_counter()
            previous = self.last_frame.get(camera)
            win_sec = self.options.confirm_seconds if self.options else 8.0
            if previous is not None and not 0 < (timestamp - previous).total_seconds() <= win_sec:
                self.clear_camera(camera)
            self.last_frame[camera] = timestamp
            tracks = {}
            skip = self.runtime and (getattr(self.runtime.local,'skip',False) or not self.options.extract)
            blocked = set()
            cached_tracks: dict[int, tuple[int, float | None, Sample | None]] = {}
            h, w = frame.shape[:2]
            outside = camera in getattr(self, "outside_ids", {2})
            req_samples = (self.options.references if outside else self.options.observations) if self.options else (5 if outside else 3)

            for person in people:
                tid = person.track_id
                tracks[tid] = None
                x, y, r, b = map(int, person.bbox)
                box_w, box_h = r - x, b - y
                if any(other is not person and
                       max(0, min(r, other.bbox[2])-max(x, other.bbox[0])) *
                       max(0, min(b, other.bbox[3])-max(y, other.bbox[1])) >
                       .3 * min(box_w * box_h, (other.bbox[2]-other.bbox[0])*(other.bbox[3]-other.bbox[1]))
                       for other in people):
                    blocked.add(tid)
                    continue
                edge_sliver = (x <= 2 or r >= w - 2) and box_w < 0.35 * max(1, box_h)
                if (person.confidence < (self.options.confidence if self.options else .5)
                        or x < 0 or y < 0 or r > w or b > h or box_h < 95 or edge_sliver):
                    continue

                key = (camera, tid)
                lock_entry = self._track_locks.get(key)
                last_osnet = self._last_reid_ts.get(key)
                in_doorway = person.crossing_state.value in ("ENTERING_DOORWAY", "EXITING_DOORWAY")
                use_cached = (
                    lock_entry is not None
                    and last_osnet is not None
                    and not in_doorway
                    and len(self.prototypes.get(lock_entry[0], ())) >= 3
                    and (timestamp - last_osnet).total_seconds() < 2.0
                )
                if (not use_cached) and (not skip):
                    service.set_identity_status(camera, tid, "Extracting Features")
                result = self.runtime.segment_person(frame, person.bbox) if self.runtime else service.segmentation_engine.segment_person(
                    frame[y:b, x:r], (0, 0, r-x, b-y), native_masks=True)
                if result.segmented:
                    contours, _ = cv2.findContours(result.mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    person.identity_contours = [
                        (cv2.approxPolyDP(c, 2, True).reshape(-1, 2) + [x, y]).tolist() for c in contours]
                if use_cached:
                    cached_tracks[tid] = (lock_entry[0], lock_entry[1], lock_entry[2])
                    continue
                if result.segmented and not skip:
                    try:
                        desc = describe(result, service.encoder)
                        tracks[tid] = desc
                        if desc is not None:
                            self._last_reid_ts[key] = timestamp
                            if outside and lock_entry is not None:
                                self.recent_outside[lock_entry[0]] = (timestamp, desc.attributes)
                    except Exception:
                        logger.exception("[REID_DIAG] cam=%s track=%s feature extraction error", camera, tid)
                        service.set_identity_status(camera, tid, "Identification Failed")

            def enroll(samples):
                # Allocate IDs in the application's existing permanent person database.
                sample = max(samples, key=lambda s: getattr(s, "quality", 0.5))
                tid_match = next((t for t, s in tracks.items() if s is samples[-1] or s is sample), people[-1].track_id if people else 0)
                reference = service.snapshot_manager.save_person_reference(
                    sample.image, camera, tid_match, timestamp, run)
                deep = unit(np.mean([s.encoded[0] for s in samples], axis=0))
                row = service.person_db.register_new_person(
                    timestamp=timestamp, vault_status="OUTSIDE", quality_score=float(getattr(sample, "quality", 0.85)) if reference else 0.0,
                    original_snapshot_path=reference, best_snapshot_path=reference, mask_path=None,
                    isolated_image_path=reference, embedding=deep.tolist(), appearance_features=sample.attributes)
                return row["person_id"]

            if skip:
                prior = service.verified_samples.get(camera, {})
                carried = {}
                win_sec = self.options.confirm_seconds if self.options else 8.0
                for tid in tracks:
                    if tid in cached_tracks:
                        pid, score, sample = cached_tracks[tid]
                    else:
                        pid, score, sample = prior.get(tid, (None, None, None))
                    if tid in blocked:
                        lock_entry = self._track_locks.get((camera, tid))
                        if lock_entry is not None and (timestamp - lock_entry[3]).total_seconds() <= 2.0:
                            pid, score, sample = lock_entry[0], lock_entry[1], lock_entry[2]
                        else:
                            pid, score, sample = None, None, None
                    elif sample is not None and sample.captured is not None and (timestamp - sample.captured).total_seconds() > win_sec:
                        self.windows.pop((camera, tid), None)
                        pid, score, sample = None, None, None
                    carried[tid] = pid, score, sample
                    if pid is not None:
                        num = service._session_person_label_num(run, pid) if hasattr(service, "_session_person_label_num") else pid
                        service.set_identity_status(camera, tid, f"Person {num} Identified")
                    elif not service.identity_status(camera, tid):
                        wlen = len(self.windows.get((camera, tid), ()))
                        service.set_identity_status(
                            camera, tid, f"Capturing Appearance ({wlen}/{req_samples})" if wlen else "Detecting Person"
                        )
                return carried

            start = time.perf_counter()
            eval_tracks = {tid: s for tid, s in tracks.items() if tid not in cached_tracks}
            for tid in eval_tracks:
                if eval_tracks[tid] is not None:
                    service.set_identity_status(camera, tid, "Identifying Person")
            status_map: dict[int, str] = {}
            answers = self.observe(camera, eval_tracks, timestamp.isoformat(), enroll,
                                   captured=timestamp, blocked=blocked, run=run, status_out=status_map) if eval_tracks else {}
            out = {}
            for tid in tracks:
                if tid in cached_tracks:
                    pid, score, sample = cached_tracks[tid]
                    out[tid] = pid, score, sample
                    if pid is not None:
                        lbl = f"Person {service._session_person_label_num(run, pid) if hasattr(service, '_session_person_label_num') else pid}"
                        service.set_identity_status(camera, tid, f"{lbl} Identified")
                else:
                    pid, score = answers.get(tid, (None, None))
                    sample = tracks[tid]
                    out[tid] = pid, score, sample
                    if pid is not None:
                        num = service._session_person_label_num(run, pid) if hasattr(service, "_session_person_label_num") else pid
                        service.set_identity_status(camera, tid, f"Person {num} Identified")
                    elif tid in status_map and service.identity_status(camera, tid) != "Identification Failed":
                        service.set_identity_status(camera, tid, status_map[tid])

            lat_ms = (time.perf_counter() - t_start) * 1000.0
            if self.runtime:
                self.runtime.measure("matching", start)
            if eval_tracks:
                for tid in eval_tracks:
                    pid, score, _ = out[tid]
                    wlen = len(self.windows.get((camera, tid), ()))
                    if pid:
                        num = service._session_person_label_num(run, pid) if hasattr(service, "_session_person_label_num") else pid
                        sel_txt = f"Person {num}(gid={pid})" if str(num) != str(pid) else f"Person {pid}"
                    else:
                        sel_txt = "Unknown"
                    logger.info(
                        "[REID_DIAG] cam=%s track=%s selected=%s sim=%s status=%s samples=%d/%d latency_ms=%.2f",
                        camera, tid,
                        sel_txt,
                        f"{score:.4f}" if score is not None else "None",
                        service.identity_status(camera, tid) or "-",
                        wlen, req_samples, lat_ms,
                    )
            return out
