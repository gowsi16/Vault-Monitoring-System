"""Session-local appearance matching. Only camera workers call inference."""
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, RLock
import logging
import cv2
import numpy as np


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


def colour(patch, mask=None):
    pixels = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    if mask is not None and mask.shape[:2] == patch.shape[:2]:
        fg = pixels[mask > 0]
        if fg.size == 0:
            fg = pixels.reshape(-1, 3)
    else:
        fg = pixels.reshape(-1, 3)
    h, s, v = np.median(fg, axis=0)
    if v < 45:
        return "Black"
    if s < 42:
        return "White" if v > 205 else "Grey"
    return ("Dark " if v < 115 else "") + ("Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Red")[np.searchsorted([8, 22, 34, 85, 100, 132, 165], h)]


class Encoder:
    def __init__(self, backend=None):
        self.backend = backend
        self.lock = Lock()
        self.net = None
        self.failed = False

    def __call__(self, crop, mask=None):
        if self.failed or crop is None or crop.size == 0 or crop.shape[0] < 60 or crop.shape[1] < 20 or crop.std() < 4:
            return None
        image = cv2.resize(crop, (128, 256))
        if self.backend:
            deep = self.backend(crop)
            if deep is None:
                return None
            deep_arr = unit(np.asarray(deep, dtype=np.float32).ravel())
            if deep_arr.size == 0 or not np.isfinite(deep_arr).all():
                return None
            return self.combine(image, crop, deep_arr, mask=mask)
        rgb = image[:, :, ::-1].astype(np.float32) / 255
        rgb = (rgb - [.485, .456, .406]) / [.229, .224, .225]
        with self.lock:
            try:
                if self.net is None:
                    path = Path(__file__).resolve().parents[2] / "models/osnet.onnx"
                    self.net = cv2.dnn.readNet(str(path))
                self.net.setInput(rgb.transpose(2, 0, 1)[None].astype(np.float32))
                raw = np.asarray(self.net.forward(), dtype=np.float32).ravel()
                # A Re-ID checkpoint must expose a feature vector, not classifier
                # logits.  Reject unexpected outputs instead of silently learning
                # unusable identities.
                if raw.size < 128 or not np.isfinite(raw).all():
                    logging.error("OSNet checkpoint returned invalid embedding shape: %s", raw.shape)
                    self.failed = True
                    return None
                mirrored = cv2.flip(image, 1)
                mx = mirrored[:, :, ::-1].astype(np.float32) / 255
                mx = (mx - [.485, .456, .406]) / [.229, .224, .225]
                self.net.setInput(mx.transpose(2, 0, 1)[None].astype(np.float32))
                raw_m = np.asarray(self.net.forward(), dtype=np.float32).ravel()
                if raw_m.shape == raw.shape and np.isfinite(raw_m).all():
                    raw = (raw + raw_m) * 0.5
                deep = unit(raw)
            except cv2.error:
                logging.exception("OSNet unavailable. Identities will remain unknown")
                self.failed = True
                return None
        return self.combine(image, crop, deep, mask=mask)

    def combine(self, image, crop, deep, mask=None):
        shirt, pants = image[50:120, 30:98], image[140:215, 30:98]
        m_img = cv2.resize(mask, (128, 256), interpolation=cv2.INTER_NEAREST) if mask is not None and mask.size > 0 else None
        shirt_m = m_img[50:120, 30:98] if m_img is not None else None
        pants_m = m_img[140:215, 30:98] if m_img is not None else None
        gray = cv2.cvtColor(shirt, cv2.COLOR_BGR2GRAY)
        gradients = [np.abs(cv2.Sobel(gray, cv2.CV_32F, i, 1-i)).mean() for i in (0, 1)]
        pattern = ("Plain", "Stripes", "Checks")[sum(int(g > 50) for g in gradients)]
        # Include head and lateral texture using masked foreground pixels only.
        patch_slices = [
            ((50, 120), (30, 98)),
            ((140, 215), (30, 98)),
            ((0, 40), (40, 88)),
            ((50, 170), (0, 30)),
            ((50, 170), (98, 128)),
        ]
        features = []
        for (r0, r1), (c0, c1) in patch_slices:
            ms = m_img[r0:r1, c0:c1] if m_img is not None else None
            if ms is not None and np.count_nonzero(ms) < 8:
                ms = None
            features.append(unit(cv2.calcHist([image[r0:r1, c0:c1]], [0, 1, 2], ms, [4]*3, [0, 256]*3).ravel()))
        ratio = crop.shape[1] / crop.shape[0]
        visual = unit(np.concatenate([*features, [ratio, *np.clip(np.array(gradients)/100, 0, 1)]]))
        return deep, visual, f"Shirt {colour(shirt, shirt_m)} | Pant {colour(pants, pants_m)} | {pattern} | W/H {ratio:.2f}"


def similarity(a, b):
    return float(.9 * (a[0] @ b[0]) + .1 * (a[1] @ b[1]))


class GlobalIdentityManager:
    """Session-scoped, thread-safe appearance identity authority.

    Camera tracker IDs are deliberately only keys in ``track_map``; they are
    never used as person numbers.  An identity is immutable until ``reset``.
    """
    def __init__(self, encoder, threshold=.78, margin=.06, min_observations=2):
        self.encode = encoder
        self.threshold = float(threshold)
        self.margin = float(margin)
        self.min_observations = max(1, int(min_observations))
        self._lock = RLock()
        self.reset()

    def reset(self):
        with getattr(self, "_lock", RLock()):
            self.next_id = 1
            self.identities = {}
            self.track_map = {}

    def _score(self, sample, profile):
        return similarity(sample, profile["sample"])

    def identify(self, camera_id, track_id, sample, now=None):
        if sample is None:
            return None, 0.0, "Identifying"
        with self._lock:
            ranked = sorted(((self._score(sample, p), pid)
                             for pid, p in self.identities.items()), reverse=True)
            best = ranked[0] if ranked else (0.0, None)
            second = ranked[1][0] if len(ranked) > 1 else -1.0
            pid = best[1] if best[1] is not None and best[0] >= self.threshold and best[0] - second >= self.margin else None
            if pid is None:
                pid = self.next_id
                self.next_id += 1
                self.identities[pid] = {"sample": sample, "observations": 1, "confidence": 0.0,
                                       "history": [(camera_id, track_id, now)]}
                status = "Identifying"
            else:
                entry = self.identities[pid]
                entry["sample"] = sample
                entry["observations"] += 1
                entry["confidence"] = max(entry["confidence"], best[0])
                entry["history"].append((camera_id, track_id, now))
                status = "Reidentified" if entry["observations"] > self.min_observations else "Identified"
            self.track_map[(int(camera_id), int(track_id))] = pid
            return pid, float(best[0]), status


@dataclass
class Profile:
    number: int
    sample: tuple
    track: int
    position: tuple
    seen: float
    zone: str
    score: float
    session: object = None
    exited: bool = False
    crop: np.ndarray | None = field(default=None, repr=False)
    ref_image_path: str | None = None

    @property
    def label(self):
        return f"PERSON {self.number:02} | {self.sample[2]}"


class VerifiedProfile(Profile):
    @property
    def label(self):
        return f"Person {self.number}"


class Registry:
    def __init__(self, encoder):
        self.encode = encoder
        self.profiles = {}
        self.pending = {}
        self.next_id = 1
        self.traversals = {}
        self.initial_inside = None
        self.unresolved = {}
        self.pending_crossings = {}

    def verified(self, people, answers, now):
        matches = {}
        for person in people:
            tid = person.track_id
            pid, score, sample = answers.get(tid, (None, None, None))
            if pid is None or sample is None:
                continue
            profile = self.profiles.get(pid)
            if profile is None:
                profile = VerifiedProfile(pid, sample.encoded, tid, (), now, "", 0., crop=sample.image)
                self.profiles[pid] = profile
            profile.track, profile.seen = tid, now
            profile.sample, profile.score = sample.encoded, score or 0.
            profile.zone = person.crossing_state.value
            matches[tid] = profile
        return matches

    def observe(self, people, frame, now, force):
        visible = {p.track_id for p in people}
        self.pending = {k:v for k,v in self.pending.items() if k in visible}
        result = {}
        for p in people:
            tid = p.track_id
            x,y,r,b = map(int, p.bbox)
            pos = ((x+r)/2, b)
            height = max(1,b-y)
            if any(q is not p and (min(r,q.bbox[2])-max(x,q.bbox[0])) > .3*(r-x)
                   and min(b,q.bbox[3])-max(y,q.bbox[1]) > .3*height for q in people):
                self.pending.pop(tid, None)
                continue
            last, previous, candidate, bound = self.pending.get(tid, (-1e9,None,None,None))
            if bound and np.linalg.norm(np.subtract(pos,bound.position)) > height*.7:
                bound = previous = candidate = None
            if bound and tid not in force and now-last < .65:
                match = bound
            else:
                crop_bgr = frame[max(y,0):max(b,0),max(x,0):max(r,0)]
                sample = self.encode(crop_bgr)
                if sample is None:
                    self.pending.pop(tid,None)
                    continue
                ranked = []
                for profile in self.profiles.values():
                    distance = np.linalg.norm(np.subtract(pos,profile.position))/height
                    score = similarity(sample,profile.sample)
                    ranked.append((score + (.025 if profile is bound else 0),profile.number,distance))
                ranked.sort(reverse=True)
                top, key, dist = ranked[0] if ranked else (0,None,0)
                match = self.profiles.get(key)
                if top < .52:
                    match = None
                elif (top < .80 or (len(ranked)>1 and top-ranked[1][0]<.065)
                      or (match.track != tid and match.track in visible)
                      or (now-match.seen < 2 and dist > 1.2)
                      or any(match is v for v in result.values())):
                    self.pending.pop(tid,None)
                    continue
                if previous is None or candidate is not match or similarity(previous,sample)<.80:
                    self.pending[tid] = (now,sample,match,None)
                    continue
                if match is None:
                    if len(self.profiles)>=128:
                        inactive = [v for v in self.profiles.values() if not v.session and v.track not in visible]
                        if not inactive:
                            continue
                        del self.profiles[min(inactive,key=lambda v:v.seen).number]
                    match = Profile(
                        self.next_id,
                        sample,
                        tid,
                        pos,
                        now,
                        "",
                        similarity(previous, sample),
                        crop=crop_bgr.copy() if crop_bgr.size > 0 else None,
                    )
                    self.profiles[self.next_id] = match
                    self.next_id += 1
                else:
                    match.score = similarity(sample,match.sample)
                self.pending[tid] = (now,sample,match,match)
            match.track, match.position, match.seen = tid,pos,now
            match.zone = p.crossing_state.value
            result[tid] = match
        # A tracker switch during passage must never transfer the previous
        # person's trajectory to another recognized identity.
        self.traversals = {k:v for k,v in self.traversals.items() if now-v[1] < 8}
        for person in people:
            tid = person.track_id
            current = result.get(tid)
            if tid in force:
                origin, _ = self.traversals.pop(tid, (None,now))
                if origin and origin is not current:
                    result.pop(tid,None)
            elif person.crossing_state.value in ("ENTERING_DOORWAY","EXITING_DOORWAY"):
                if current:
                    origin, _ = self.traversals.get(tid,(current,now))
                    self.traversals[tid] = (origin,now)
            else:
                self.traversals.pop(tid,None)
        return result
