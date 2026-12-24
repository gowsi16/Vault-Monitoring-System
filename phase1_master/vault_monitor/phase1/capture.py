"""Local detection-only adapters and conservative per-person capture quality gates."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from .geometry import inside, iou


@dataclass
class Detection:
    kind: str
    bbox: tuple[float, float, float, float]  # normalized full-frame coordinates
    confidence: float


class CaptureModels:
    def __init__(self, config, models_dir):
        self.cfg, self.root = config, models_dir
        self.card = self.face = None
        self.status = {"id_card": "UNAVAILABLE - configure local trained card weights",
                       "face": "UNAVAILABLE - configure local YuNet ONNX weights"}
        for kind, name in (("id_card", config.card_model), ("face", config.face_model)):
            if not name:
                continue
            path = Path(name)
            if not path.is_absolute():
                path = models_dir / path
            if not path.is_file():
                self.status[kind] = "UNAVAILABLE - model file missing"
                continue
            try:
                if kind == "id_card":
                    from ultralytics import YOLO
                    self.card = YOLO(str(path))
                else:
                    self.face = cv2.FaceDetectorYN.create(str(path), "", (320, 320), config.face_confidence)
                self.status[kind] = "READY"
            except Exception:
                self.status[kind] = "UNAVAILABLE - invalid model contract"

    def detect(self, frame, needed):
        h, w = frame.shape[:2]
        found = []
        if "id_card" in needed and self.card is not None:
            try:
                from vault_monitor.config import detect_compute_device
                results = self.card.predict(frame, conf=self.cfg.card_confidence, classes=[self.cfg.card_class_id],
                                            imgsz=self.cfg.inference_resolution, device=detect_compute_device(self.cfg.compute_device), verbose=False)
                for r in results:
                    for b, confidence in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist()):
                        found.append(Detection("id_card", (b[0]/w,b[1]/h,b[2]/w,b[3]/h), float(confidence)))
            except Exception:
                self.status["id_card"] = "FAILED - card inference unavailable"
        if "face" in needed and self.face is not None:
            try:
                # Bounded inference resolution; boxes mapped back to the original frame.
                scale = min(1, self.cfg.inference_resolution/max(w, h))
                small = cv2.resize(frame, (int(w*scale), int(h*scale)))
                sh, sw = small.shape[:2]
                self.face.setInputSize((sw, sh))
                _, faces = self.face.detect(small)
                for f in ([] if faces is None else faces):
                    x, y, fw, fh = f[:4]
                    found.append(Detection("face", (x/sw,y/sh,(x+fw)/sw,(y+fh)/sh), float(f[-1])))
            except Exception:
                self.status["face"] = "FAILED - face inference unavailable"
        return found


class CaptureManager:
    def __init__(self, sessions, config):
        self.sessions, self.cfg = sessions, config
        self.candidates = {}
        self.active = None
        self.message = ""

    def select(self, people, mapping):
        selected = [p for p in people if inside(((p["bbox"][0]+p["bbox"][2])/2, p["bbox"][3]), self.cfg.presentation_roi)]
        ambiguous = len(selected) != 1 or not mapping.get(selected[0]["track_id"])
        if not ambiguous:
            ambiguous = any(p["track_id"] != selected[0]["track_id"] and iou(p["bbox"], selected[0]["bbox"]) > .1 for p in people)
        if ambiguous:
            self.candidates.clear()
            self.active = None
            self.message = "Please present one person at a time." if len(selected) > 1 else "Stand in the presentation zone."
            return None, set()
        person = selected[0]
        pid = mapping[person["track_id"]]
        session = self.sessions.current
        record = next(p for p in session["persons"] if p["id"] == pid)
        active = (session["id"], pid)
        if self.active != active:
            self.candidates.clear()
        self.active = active
        self.message = ""
        return person, {k for k in ("id_card", "face") if record[k] is None}

    def process(self, person, detections, needed, frame, now):
        if not self.active:
            return
        _, pid = self.active
        pb = person["bbox"]
        h, w = frame.shape[:2]
        # Card must be within the person's torso; live face within their head.
        head_bottom = pb[1] + .32*(pb[3]-pb[1])
        cards = [d for d in detections if d.kind == "id_card"]
        for kind in needed:
            valid = []
            for d in detections:
                b = d.bbox
                if d.kind != kind or d.confidence < (self.cfg.face_confidence if kind == "face" else self.cfg.card_confidence):
                    continue
                if not (0 < b[0] < b[2] < 1 and 0 < b[1] < b[3] < 1):
                    continue
                if not (pb[0] <= b[0] < b[2] <= pb[2] and pb[1] <= b[1] < b[3] <= pb[3]):
                    continue
                if kind == "face":
                    if b[3] > head_bottom or any(iou(b, card.bbox) > 0 or
                        (card.bbox[0] <= (b[0]+b[2])/2 <= card.bbox[2] and card.bbox[1] <= (b[1]+b[3])/2 <= card.bbox[3]) for card in cards):
                        continue
                elif b[1] < head_bottom:
                    continue
                x1,y1,x2,y2 = int(b[0]*w),int(b[1]*h),int(b[2]*w),int(b[3]*h)
                crop = frame[y1:y2,x1:x2]
                if x2-x1 < self.cfg.crop_min_width or y2-y1 < self.cfg.crop_min_height:
                    continue
                blur = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                if blur < self.cfg.min_blur:
                    continue
                valid.append((d, crop, blur))
            if len(valid) != 1:
                self.candidates.pop(kind, None)
                self.message = "Show a clear, unobstructed ID card and live face; one person at a time."
                continue
            d, crop, blur = valid[0]
            prev = self.candidates.get(kind)
            if prev and now-prev["seen"] <= self.cfg.stale_seconds and iou(prev["box"], d.bbox) >= .5:
                prev["count"] += 1
                prev["seen"] = now
                prev["box"] = d.bbox
                if blur*d.confidence > prev["score"]:
                    prev.update(crop=crop.copy(), full=frame.copy(), score=blur*d.confidence, confidence=d.confidence, blur=blur)
            else:
                prev = dict(count=1, seen=now, box=d.bbox, crop=crop.copy(), full=frame.copy(),
                            score=blur*d.confidence, confidence=d.confidence, blur=blur)
                self.candidates[kind] = prev
            if prev["count"] >= self.cfg.capture_frames:
                self.sessions.capture(pid, kind, prev["crop"], prev["full"], prev["confidence"],
                                      {"status": "ACCEPTED", "blur": prev["blur"], "frames": prev["count"]})
                self.candidates.pop(kind, None)
