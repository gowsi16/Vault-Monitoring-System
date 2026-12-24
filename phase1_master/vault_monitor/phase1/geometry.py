from __future__ import annotations

import math
import cv2
import numpy as np


def inside(point, polygon):
    return bool(len(polygon) >= 3 and cv2.pointPolygonTest(np.asarray(polygon, np.float32), tuple(point), False) >= 0)


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    return intersection / max(1e-9, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


def foot(box):
    return ((box[0] + box[2]) / 2, box[3])


class Crossing:
    """Camera-local directional transitions. Never infer crossing from disappearance."""
    def __init__(self, config):
        self.cfg = config
        self.tracks = {}
        self.sequence = 0

    def observe(self, track, box, now):
        c = self.cfg
        p = foot(box)
        st = self.tracks.get(track)
        if st is None or now - st["seen"] > c.continuity_seconds:
            st = dict(seen=now, origin=None, candidate=None, frames=0, door=False, last=-1e9)
            self.tracks[track] = st
        st["seen"] = now
        if c.crossing_mode == "zones":
            # Overlapping endpoint zones are ambiguous, never a crossing.
            out, inn = inside(p, c.outside_zone), inside(p, c.inside_zone)
            zone = None if out == inn else (1 if inn else -1)
            if inside(p, c.door_roi):
                st["door"] = st["origin"] is not None
        else:
            if len(c.crossing_line) != 2:
                return None
            a, b = c.crossing_line
            dx, dy = b[0]-a[0], b[1]-a[1]
            length = math.hypot(dx, dy)
            projection = ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(length*length)
            if not 0 <= projection <= 1:
                st["origin"] = None
                return None
            distance = (dx*(p[1]-a[1])-dy*(p[0]-a[0]))/length
            zone = None if abs(distance) <= c.line_deadband else (1 if distance*c.entry_side > 0 else -1)
            st["door"] = True
        if zone is None:
            st["frames"] = 0
            st["candidate"] = None
            return None
        st["frames"] = st["frames"] + 1 if zone == st["candidate"] else 1
        st["candidate"] = zone
        if st["frames"] < c.crossing_frames:
            return None
        origin = st["origin"]
        if origin is None:
            st["origin"] = zone
            st["door"] = False
            return None
        if zone == origin:
            return None
        if not st["door"] or now - st["last"] < c.crossing_cooldown:
            return None
        st.update(origin=zone, door=False, last=now)
        self.sequence += 1
        return ("ENTRY" if zone == 1 else "EXIT", self.sequence)

    def prune(self, now):
        self.tracks = {k: v for k, v in self.tracks.items() if now-v["seen"] <= self.cfg.continuity_seconds}
