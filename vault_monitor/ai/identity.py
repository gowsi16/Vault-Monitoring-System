"""Session-local appearance matching. Only camera workers call inference."""
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
import logging
import cv2
import numpy as np


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


def colour(patch):
    h, s, v = np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0)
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

    def __call__(self, crop):
        if self.failed or crop.shape[0] < 60 or crop.shape[1] < 20 or crop.std() < 4:
            return None
        image = cv2.resize(crop, (128, 256))
        if self.backend:
            deep = self.backend(crop)
            return None if deep is None else self.combine(image, crop, deep)
        rgb = image[:, :, ::-1].astype(np.float32) / 255
        rgb = (rgb - [.485, .456, .406]) / [.229, .224, .225]
        with self.lock:
            try:
                if self.net is None:
                    path = Path(__file__).resolve().parents[2] / "models/osnet.onnx"
                    self.net = cv2.dnn.readNet(str(path))
                self.net.setInput(rgb.transpose(2, 0, 1)[None].astype(np.float32))
                deep = unit(self.net.forward().ravel())
            except cv2.error:
                logging.exception("OSNet unavailable. Identities will remain unknown")
                self.failed = True
                return None
        return self.combine(image, crop, deep)

    def combine(self, image, crop, deep):
        shirt, pants = image[50:120, 30:98], image[140:215, 30:98]
        gray = cv2.cvtColor(shirt, cv2.COLOR_BGR2GRAY)
        gradients = [np.abs(cv2.Sobel(gray, cv2.CV_32F, i, 1-i)).mean() for i in (0, 1)]
        pattern = ("Plain", "Stripes", "Checks")[sum(int(g > 50) for g in gradients)]
        # Include head and lateral texture as visual cues without inferring accessory labels.
        patches = [shirt, pants, image[:40, 40:88], image[50:170, :30], image[50:170, 98:]]
        features = [unit(cv2.calcHist([p], [0, 1, 2], None, [4]*3, [0, 256]*3).ravel()) for p in patches]
        ratio = crop.shape[1] / crop.shape[0]
        visual = unit(np.concatenate([*features, [ratio, *np.clip(np.array(gradients)/100, 0, 1)]]))
        return deep, visual, f"Shirt {colour(shirt)} | Pant {colour(pants)} | {pattern} | W/H {ratio:.2f}"


def similarity(a, b):
    return float(.9 * (a[0] @ b[0]) + .1 * (a[1] @ b[1]))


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
