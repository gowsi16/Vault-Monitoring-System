"""Module 4: Person Tracking Engine — persistent per-camera ByteTrack / BoT-SORT tracking."""

from __future__ import annotations

import logging
from itertools import count
import threading
from types import SimpleNamespace
from typing import Literal

import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker

from vault_monitor.models.schemas import PersonDetection, TrackedPerson

logger = logging.getLogger(__name__)


class _DetectionsAdapter:
    """Minimal Ultralytics Boxes-compatible adapter for BYTETracker / BOTSORT."""

    def __init__(
        self,
        xyxy: np.ndarray,
        xywh: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xyxy = xyxy
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, item: np.ndarray | slice | int) -> "_DetectionsAdapter":
        return _DetectionsAdapter(
            xyxy=self.xyxy[item],
            xywh=self.xywh[item],
            conf=self.conf[item],
            cls=self.cls[item],
        )


def _build_tracker_args(
    tracker_type: str,
    track_high_thresh: float = 0.30,
    track_buffer: int = 35,
) -> SimpleNamespace:
    return SimpleNamespace(
        tracker_type=tracker_type,
        track_high_thresh=track_high_thresh,
        track_low_thresh=0.10,
        new_track_thresh=max(0.25, track_high_thresh),
        track_buffer=max(5, int(track_buffer)),
        match_thresh=0.80,
        # Score fusion makes the second IoU association impossible below
        # 0.5 confidence. Keep the new-track confidence gate instead.
        fuse_score=False,
        gmc_method="none",  # Static CCTV cameras do not pan; disabling GMC avoids false camera motion shifts
        proximity_thresh=0.50,
        appearance_thresh=0.80,
        with_reid=False,
        model="auto",
    )


class CameraByteTracker(BYTETracker):
    # Ultralytics otherwise resets the process-wide counter when a preview starts.
    def reset_id(self):
        self.ids = count(1)

    def init_track(self, *args, **kwargs):
        tracks = super().init_track(*args, **kwargs)
        for track in tracks:
            track.next_id = self.ids.__next__
        return tracks


class CameraTracker:
    """Independent multi-object tracker instance bound strictly to a single camera."""

    def __init__(
        self,
        camera_id: int,
        tracker_type: Literal["bytetrack", "botsort"] = "bytetrack",
        frame_rate: int = 15,
        track_buffer: int = 35,
    ) -> None:
        self.camera_id = camera_id
        self.tracker_type = tracker_type
        self.frame_rate = max(1, int(frame_rate))
        self.track_buffer = max(5, int(track_buffer))
        self._lock = threading.Lock()
        self._tracker = self._create_tracker()

    def _create_tracker(self) -> BYTETracker | BOTSORT:
        args = _build_tracker_args(self.tracker_type, track_buffer=self.track_buffer)
        if self.tracker_type == "botsort":
            return BOTSORT(args, frame_rate=self.frame_rate)
        return CameraByteTracker(args, frame_rate=self.frame_rate)

    def reconfigure(
        self,
        tracker_type: Literal["bytetrack", "botsort"],
        frame_rate: int,
        track_buffer: int = 35,
    ) -> None:
        with self._lock:
            tb = max(5, int(track_buffer))
            if tracker_type != self.tracker_type or frame_rate != self.frame_rate or tb != self.track_buffer:
                self.tracker_type = tracker_type
                self.frame_rate = max(1, int(frame_rate))
                self.track_buffer = tb
                self._tracker = self._create_tracker()

    def reset(self) -> None:
        with self._lock:
            self._tracker = self._create_tracker()

    def update(self, detections: list[PersonDetection], frame: np.ndarray | None = None,
               *, minimum_confidence: float = .30) -> list[TrackedPerson]:
        with self._lock:
            self._tracker.args.track_high_thresh = minimum_confidence
            self._tracker.args.new_track_thresh = max(.25, minimum_confidence)
            if not detections:
                empty = _DetectionsAdapter(
                    xyxy=np.zeros((0, 4), dtype=np.float32),
                    xywh=np.zeros((0, 4), dtype=np.float32),
                    conf=np.zeros((0,), dtype=np.float32),
                    cls=np.zeros((0,), dtype=np.float32),
                )
                self._tracker.update(empty, frame)
                return []

            xyxy_list = []
            xywh_list = []
            conf_list = []
            cls_list = []
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                w = max(1.0, x2 - x1)
                h = max(1.0, y2 - y1)
                cx = x1 + w * 0.5
                cy = y1 + h * 0.5
                xyxy_list.append([x1, y1, x2, y2])
                xywh_list.append([cx, cy, w, h])
                conf_list.append(det.confidence)
                cls_list.append(float(det.class_id))

            adapter = _DetectionsAdapter(
                xyxy=np.asarray(xyxy_list, dtype=np.float32),
                xywh=np.asarray(xywh_list, dtype=np.float32),
                conf=np.asarray(conf_list, dtype=np.float32),
                cls=np.asarray(cls_list, dtype=np.float32),
            )
            tracks_arr = self._tracker.update(adapter, frame)
            if tracks_arr is None or len(tracks_arr) == 0:
                return []

            tracked: list[TrackedPerson] = []
            for row in tracks_arr:
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                if frame is not None:
                    h, w = frame.shape[:2]
                    x1, y1 = max(0., x1), max(0., y1)
                    x2, y2 = min(float(w), x2), min(float(h), y2)
                    if x1 >= x2 or y1 >= y2:
                        continue
                track_id = int(row[4])
                score = float(row[5]) if len(row) > 5 else 0.0
                orig_idx = int(row[7]) if len(row) > 7 else -1
                kps = detections[orig_idx].keypoints if 0 <= orig_idx < len(detections) else None
                tracked.append(
                    TrackedPerson(
                        camera_id=self.camera_id,
                        track_id=track_id,
                        bbox=(x1, y1, x2, y2),
                        confidence=score,
                        keypoints=kps,
                        foot_point=((x1 + x2) * 0.5, y2),
                        center_point=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                        head_point=((x1 + x2) * 0.5, y1 + (y2 - y1) * 0.12),
                    )
                )
            return tracked


class PersonTrackingEngine:
    """Maintains completely isolated ByteTrack / BoT-SORT trackers per camera ID."""

    def __init__(
        self,
        tracker_type: Literal["bytetrack", "botsort"] = "bytetrack",
        frame_rate: int = 15,
        track_buffer: int = 35,
    ) -> None:
        self.tracker_type: Literal["bytetrack", "botsort"] = tracker_type
        self.frame_rate = frame_rate
        self.track_buffer = max(5, int(track_buffer))
        self._trackers: dict[int, CameraTracker] = {}
        self._lock = threading.Lock()

    def get_tracker(self, camera_id: int) -> CameraTracker:
        with self._lock:
            if camera_id not in self._trackers:
                self._trackers[camera_id] = CameraTracker(
                    camera_id=camera_id,
                    tracker_type=self.tracker_type,
                    frame_rate=self.frame_rate,
                    track_buffer=self.track_buffer,
                )
            return self._trackers[camera_id]

    def update(
        self,
        camera_id: int,
        detections: list[PersonDetection],
        frame: np.ndarray | None = None,
    ) -> list[TrackedPerson]:
        return self.get_tracker(camera_id).update(detections, frame)

    def reconfigure(
        self,
        tracker_type: Literal["bytetrack", "botsort"],
        frame_rate: int,
        track_buffer: int | None = None,
    ) -> None:
        with self._lock:
            self.tracker_type = tracker_type
            self.frame_rate = frame_rate
            if track_buffer is not None:
                self.track_buffer = max(5, int(track_buffer))
            for tracker in self._trackers.values():
                tracker.reconfigure(tracker_type, frame_rate, self.track_buffer)

    def reset_camera(self, camera_id: int) -> None:
        with self._lock:
            if camera_id in self._trackers:
                self._trackers[camera_id].reset()
