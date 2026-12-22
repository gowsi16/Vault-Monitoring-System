"""Phases 3 & 4: Outside Polygon Arrival Detector & Inside Directional Entry/Exit Line Crossing Engine."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from vault_monitor.ai.segmentation import (
    SegmenterProtocol,
    verify_full_body_mask_crossed,
    verify_full_body_mask_in_polygon,
)
from vault_monitor.config import CrossingThresholds
from vault_monitor.models.schemas import (
    ActivityStatus,
    Camera2LinesSchema,
    CrossingDirection,
    CrossingResult,
    CrossingState,
    EventStatus,
    EventType,
    LocationStatus,
    PolygonROISchema,
    ROIConfigSchema,
    TrackedPerson,
    VirtualLineSchema,
)
from .crossing_validator import validate_body_visibility
from .polygon_manager import (
    bbox_polygon_overlap_ratio,
    normalize_direction,
    point_in_polygon,
    signed_distance_to_polygon,
)


@dataclass
class _OutsideTrackState:
    track_id: int
    inside_frames: int = 0
    outside_frames: int = 0
    armed: bool = True
    state: CrossingState = CrossingState.IDLE
    last_trigger_mono: float = -1e9
    last_seen_mono: float = field(default_factory=time.monotonic)
    frames_seen: int = 0
    last_poly_dist: float | None = None


class OutsidePolygonArrivalValidator:
    """Camera 1: Triggers OUTSIDE ARRIVAL when complete bbox reaches/enters the fixed Polygon ROI.

    Prevents duplicate triggers while the person remains continuously inside/overlapping the zone,
    and re-arms once the person leaves the zone and approaches again.
    """

    def __init__(
        self,
        camera_id: int = 1,
        thresholds: CrossingThresholds | None = None,
        keypoint_confidence: float = 0.30,
        require_pose: bool = False,
    ) -> None:
        self.camera_id = camera_id
        self.thresholds = thresholds or CrossingThresholds()
        self.keypoint_confidence = keypoint_confidence
        self.require_pose = require_pose
        self._tracks: dict[int, _OutsideTrackState] = {}

    def update_settings(
        self,
        thresholds: CrossingThresholds,
        keypoint_confidence: float,
        require_pose: bool,
    ) -> None:
        self.thresholds = thresholds
        self.keypoint_confidence = keypoint_confidence
        self.require_pose = require_pose

    def reset(self) -> None:
        self._tracks.clear()

    def process_frame(
        self,
        tracked_persons: list[TrackedPerson],
        roi: PolygonROISchema,
        frame_width: int,
        frame_height: int,
        raw_frame: np.ndarray | None = None,
        now_dt: datetime | None = None,
        now_mono: float | None = None,
    ) -> tuple[list[TrackedPerson], list[CrossingResult]]:
        now_dt = now_dt or datetime.utcnow()
        now_m = now_mono if now_mono is not None else time.monotonic()

        stale = [tid for tid, st in self._tracks.items() if (now_m - st.last_seen_mono) > 15.0]
        for tid in stale:
            del self._tracks[tid]

        has_poly = len(roi.points) >= 3
        poly_pts = [(p.x * frame_width, p.y * frame_height) for p in roi.points] if has_poly else []
        events: list[CrossingResult] = []
        all_bboxes = [p.bbox for p in tracked_persons]

        for idx, person in enumerate(tracked_persons):
            st = self._tracks.get(person.track_id)
            if st is None:
                st = _OutsideTrackState(track_id=person.track_id)
                self._tracks[person.track_id] = st
            st.last_seen_mono = now_m
            st.frames_seen += 1

            if not has_poly:
                person.crossing_state = CrossingState.IDLE
                person.location_status = LocationStatus.OUTSIDE.value
                person.activity_status = (
                    ActivityStatus.PERSON_DETECTED.value
                    if st.frames_seen <= 2
                    else ActivityStatus.OUTSIDE_VAULT.value
                )
                continue

            overlap_ratio = bbox_polygon_overlap_ratio(person.bbox, poly_pts)
            person.inside_polygon_ratio = overlap_ratio
            person.center_point = ((person.bbox[0] + person.bbox[2]) * 0.5, (person.bbox[1] + person.bbox[3]) * 0.5)
            person.foot_point = ((person.bbox[0] + person.bbox[2]) * 0.5, person.bbox[3])

            pose_ok = True
            if self.require_pose:
                other_boxes = [b for j, b in enumerate(all_bboxes) if j != idx]
                vis = validate_body_visibility(
                    bbox=person.bbox,
                    keypoints=person.keypoints,
                    other_bboxes=other_boxes,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    thresholds=self.thresholds,
                    keypoint_conf=self.keypoint_confidence,
                    require_pose=True,
                )
                person.visibility = vis
                pose_ok = vis.is_full_body

            complete_inside = overlap_ratio >= self.thresholds.outside_arrival_overlap_ratio and pose_ok

            if complete_inside:
                st.inside_frames += 1
                st.outside_frames = 0
                if st.armed:
                    if st.inside_frames >= self.thresholds.outside_min_frames:
                        cooldown = max(0.5, self.thresholds.duplicate_prevention_seconds)
                        if (now_m - st.last_trigger_mono) >= cooldown:
                            st.armed = False
                            st.last_trigger_mono = now_m
                            st.state = CrossingState.EVENT_REGISTERED
                            events.append(
                                CrossingResult(
                                    camera_id=self.camera_id,
                                    track_id=person.track_id,
                                    event_type=EventType.OUTSIDE_ARRIVAL,
                                    event_status=EventStatus.CONFIRMED,
                                    direction=CrossingDirection.TOWARDS_VAULT,
                                    confidence=person.confidence,
                                    full_body_validated=True,
                                    validation_reason=f"outside_polygon_overlap:{overlap_ratio:.2f}",
                                    state=CrossingState.EVENT_REGISTERED,
                                    timestamp=now_dt,
                                    bbox=person.bbox,
                                    keypoints=person.keypoints,
                                    frame_snapshot=raw_frame.copy() if raw_frame is not None else None,
                                )
                            )
                        else:
                            st.state = CrossingState.INSIDE_ZONE
                    else:
                        st.state = CrossingState.ENTERING_POLYGON
                else:
                    st.state = CrossingState.INSIDE_ZONE
            elif overlap_ratio > 0.05:
                # Partial overlap only — keep waiting, do not re-arm if already inside
                st.outside_frames = 0
                st.inside_frames = 0
                if st.armed:
                    st.state = CrossingState.ENTERING_POLYGON
                else:
                    st.state = CrossingState.INSIDE_ZONE
            else:
                # Completely outside polygon
                st.inside_frames = 0
                st.outside_frames += 1
                if st.outside_frames >= self.thresholds.outside_retrigger_exit_frames:
                    st.armed = True
                    st.state = CrossingState.IDLE
                elif st.armed:
                    st.state = CrossingState.IDLE

            person.crossing_state = st.state
            person.crossing_direction = CrossingDirection.TOWARDS_VAULT
            dist_out = max(0.0, signed_distance_to_polygon(person.foot_point, poly_pts))
            person.location_status = LocationStatus.OUTSIDE.value
            if st.state in (CrossingState.EVENT_REGISTERED, CrossingState.ENTERING_POLYGON, CrossingState.INSIDE_ZONE) or dist_out <= 32.0:
                person.activity_status = ActivityStatus.NEAR_ENTRANCE.value
            elif st.last_poly_dist is not None and dist_out < st.last_poly_dist - 1.5 and dist_out <= 140.0:
                person.activity_status = ActivityStatus.APPROACHING_VAULT.value
            elif st.frames_seen <= 2:
                person.activity_status = ActivityStatus.PERSON_DETECTED.value
            else:
                person.activity_status = ActivityStatus.OUTSIDE_VAULT.value
            st.last_poly_dist = dist_out

        return tracked_persons, events


@dataclass
class _DoorwayTrackState:
    witnessed_passage: bool = False
    passage_time: datetime | None = None
    passage_frame: np.ndarray | None = field(default=None, repr=False)
    passage_bbox: tuple[float, float, float, float] | None = None

    def snapshot(self, current):
        chosen = self.passage_frame
        self.passage_frame = None
        if chosen is not None:
            return chosen
        return current.copy() if current is not None else None

    state: CrossingState = CrossingState.OUTSIDE
    last_foot: tuple[float, float] | None = None
    last_outer_side: int | None = None  # -1 = Outside, +1 = Doorway/Inside
    last_inner_side: int | None = None  # -1 = Outside/Doorway, +1 = Inside
    crossed_outer_to_door: bool = False
    crossed_inner_to_inside: bool = False
    crossed_inner_to_door: bool = False
    crossed_outer_to_outside: bool = False
    confirm_frames: int = 0
    abort_frames: int = 0
    pending_since_mono: float | None = None
    last_entry_trigger_mono: float = -1e9
    last_exit_trigger_mono: float = -1e9
    last_seen_mono: float = field(default_factory=time.monotonic)
    had_doorway_origin_only: bool = False  # True if track spawned mid-doorway after occlusion
    prev_outer_abs_dist: float | None = None
    prev_inner_abs_dist: float | None = None
    dest_frames_seen: int = 0
    dest_last_dt: datetime | None = None
    dest_last_bbox: tuple[float, float, float, float] | None = None
    dest_last_conf: float = 0.0
    dest_last_kps: list[tuple[float, float, float]] | None = None
    dest_last_frame: np.ndarray | None = field(default=None, repr=False)
    mask_pending: bool = False
    last_uncertain_mono: float = -1e9
    frames_seen: int = 0
    just_entered: bool = False
    prev_door_dist: float | None = None


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    def orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _segment_intersection_point(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> tuple[float, float]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    t = min(1.0, max(0.0, t))
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _segment_cross_point_extended(
    p1: tuple[float, float],
    p2: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    ext: float = 0.08,
) -> tuple[float, float] | None:
    """Intersect stride p1->p2 with segment a->b extended slightly by ext at each end."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    ax, ay = a[0] - ext * dx, a[1] - ext * dy
    bx, by = b[0] + ext * dx, b[1] + ext * dy
    if not _segments_intersect(p1, p2, (ax, ay), (bx, by)):
        return None
    return _segment_intersection_point(p1, p2, (ax, ay), (bx, by))


def _poly_centroid(pts: list[tuple[float, float]]) -> tuple[float, float]:
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def _line_midpoint(line: VirtualLineSchema, fw: int, fh: int) -> tuple[float, float]:
    return ((line.x1 + line.x2) * 0.5 * fw, (line.y1 + line.y2) * 0.5 * fh)


def _point_line_signed_dist(
    pt: tuple[float, float],
    line: VirtualLineSchema,
    fw: int,
    fh: int,
) -> float:
    ax, ay = line.x1 * fw, line.y1 * fh
    bx, by = line.x2 * fw, line.y2 * fh
    vx, vy = bx - ax, by - ay
    seg_len = math.hypot(vx, vy)
    if seg_len < 2.0:
        return 0.0
    nx, ny = -vy / seg_len, vx / seg_len
    return abs((pt[0] - ax) * nx + (pt[1] - ay) * ny)


def _point_to_segment_dist_t(
    pt: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    """Return (Euclidean distance from pt to finite segment a..b, unclamped projection t)."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    seg_sq = vx * vx + vy * vy
    if seg_sq < 1e-6:
        return (math.hypot(pt[0] - a[0], pt[1] - a[1]), 0.0)
    t_unclamped = ((pt[0] - a[0]) * vx + (pt[1] - a[1]) * vy) / seg_sq
    t_clamped = min(1.0, max(0.0, t_unclamped))
    cx = a[0] + t_clamped * vx
    cy = a[1] + t_clamped * vy
    return (math.hypot(pt[0] - cx, pt[1] - cy), t_unclamped)


def _orient_line_normal(
    line: VirtualLineSchema,
    fw: int,
    fh: int,
    ref_point: tuple[float, float] | None,
    expect_positive_at_ref: bool,
) -> tuple[float, float, tuple[float, float], tuple[float, float]]:
    """Compute unit normal of line oriented consistently with doorway geometry."""
    ax, ay = line.x1 * fw, line.y1 * fh
    bx, by = line.x2 * fw, line.y2 * fh
    vx, vy = bx - ax, by - ay
    seg_len = math.hypot(vx, vy)
    if seg_len < 2.0:
        return (0.0, 1.0, (ax, ay), (bx, by))
    nx, ny = -vy / seg_len, vx / seg_len
    if ref_point is not None:
        dot = (ref_point[0] - ax) * nx + (ref_point[1] - ay) * ny
        if abs(dot) > 2.0:
            if (expect_positive_at_ref and dot < 0.0) or (not expect_positive_at_ref and dot > 0.0):
                nx, ny = -nx, -ny
            return (nx, ny, (ax, ay), (bx, by))
    ux, uy = normalize_direction(line.direction_dx, line.direction_dy)
    if (nx * ux + ny * uy) < 0.0:
        nx, ny = -nx, -ny
    return (nx, ny, (ax, ay), (bx, by))


class InsideLineCrossingEngine:
    """Doorway-based two-line sequential crossing state machine using bottom-center footpoint.

    ENTRY sequence: OUTSIDE -> APPROACHING_ENTRY -> Outer Line -> ENTERING_DOORWAY (Doorway Polygon)
                    -> Inner Line -> INSIDE (confirmed after consecutive frames).
    EXIT sequence:  INSIDE -> APPROACHING_EXIT -> Inner Line -> EXITING_DOORWAY (Doorway Polygon)
                    -> Outer Line -> EXIT_CONFIRMED (confirmed after consecutive frames).

    A single line crossing alone never generates a confirmed ENTRY or EXIT event.
    """

    def __init__(
        self,
        camera_id: int = 2,
        thresholds: CrossingThresholds | None = None,
        entry_event_type: EventType = EventType.VAULT_ENTRY,
        exit_event_type: EventType = EventType.VAULT_EXIT,
        segmentation_engine: SegmenterProtocol | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.thresholds = thresholds or CrossingThresholds()
        self.entry_event_type = entry_event_type
        self.exit_event_type = exit_event_type
        self.segmentation_engine = segmentation_engine
        self._tracks: dict[int, _DoorwayTrackState] = {}

    def update_settings(self, thresholds: CrossingThresholds) -> None:
        self.thresholds = thresholds

    def reset(self) -> None:
        self._tracks.clear()

    def get_track_states(self) -> dict[int, CrossingState]:
        return {tid: st.state for tid, st in self._tracks.items()}

    def _make_uncertain_event(
        self,
        track_id: int,
        direction: CrossingDirection,
        reason: str,
        st: _DoorwayTrackState,
        now_dt: datetime,
        bbox: tuple[float, float, float, float],
        confidence: float,
        keypoints: list[tuple[float, float, float]] | None,
        raw_frame: np.ndarray | None,
    ) -> CrossingResult:
        return CrossingResult(
            camera_id=self.camera_id,
            track_id=track_id,
            event_type=EventType.UNCERTAIN_CROSSING,
            event_status=EventStatus.UNCERTAIN,
            direction=direction,
            confidence=confidence,
            full_body_validated=False,
            validation_reason=reason,
            state=st.state,
            timestamp=now_dt,
            bbox=bbox,
            keypoints=keypoints,
            snapshot_time=st.passage_time or now_dt,
            frame_snapshot=raw_frame.copy() if raw_frame is not None else None,
            snapshot_bbox=st.passage_bbox or bbox,
        )

    def _populate_workflow_status(
        self,
        person: TrackedPerson,
        st: _DoorwayTrackState,
        dist_outer: float,
        dist_inner: float,
        deadband: float,
        events: list[CrossingResult],
    ) -> None:
        st.frames_seen += 1
        near_roi_dist = max(deadband * 2.5, 32.0)
        just_confirmed_entry = any(e.track_id == person.track_id and e.event_type == self.entry_event_type for e in events)
        just_confirmed_exit = any(e.track_id == person.track_id and e.event_type == self.exit_event_type for e in events)

        if st.mask_pending or st.had_doorway_origin_only:
            person.location_status = LocationStatus.UNKNOWN.value
            person.activity_status = ActivityStatus.PENDING_VERIFICATION.value
        elif just_confirmed_entry or st.just_entered:
            st.just_entered = False
            person.location_status = LocationStatus.INSIDE.value
            person.activity_status = ActivityStatus.ENTERED_VAULT.value
        elif just_confirmed_exit or st.state == CrossingState.EXIT_CONFIRMED:
            person.location_status = LocationStatus.OUTSIDE.value
            person.activity_status = ActivityStatus.EXITED_VAULT.value
        elif st.state == CrossingState.ENTERING_DOORWAY:
            person.location_status = LocationStatus.OUTSIDE.value
            person.activity_status = ActivityStatus.ENTERING_VAULT.value
        elif st.state == CrossingState.EXITING_DOORWAY:
            person.location_status = LocationStatus.INSIDE.value
            person.activity_status = ActivityStatus.EXITING_VAULT.value
        elif st.state == CrossingState.APPROACHING_ENTRY:
            person.location_status = LocationStatus.OUTSIDE.value
            person.activity_status = (
                ActivityStatus.NEAR_ENTRANCE.value if dist_outer <= near_roi_dist else ActivityStatus.APPROACHING_VAULT.value
            )
        elif st.state == CrossingState.APPROACHING_EXIT:
            person.location_status = LocationStatus.INSIDE.value
            person.activity_status = (
                ActivityStatus.NEAR_EXIT.value if dist_inner <= near_roi_dist else ActivityStatus.APPROACHING_EXIT.value
            )
        elif st.state == CrossingState.INSIDE:
            person.location_status = LocationStatus.INSIDE.value
            person.activity_status = (
                ActivityStatus.NEAR_EXIT.value if dist_inner <= near_roi_dist else ActivityStatus.INSIDE_VAULT.value
            )
        else:
            person.location_status = LocationStatus.OUTSIDE.value
            if dist_outer <= near_roi_dist:
                person.activity_status = ActivityStatus.NEAR_ENTRANCE.value
            elif st.frames_seen <= 2 and self.entry_event_type == EventType.OUTSIDE_ENTRY:
                person.activity_status = ActivityStatus.PERSON_DETECTED.value
            else:
                person.activity_status = ActivityStatus.OUTSIDE_VAULT.value

    def _check_line_cross(
        self,
        prev_foot: tuple[float, float] | None,
        curr_foot: tuple[float, float],
        prev_side: int | None,
        curr_side: int | None,
        prev_dist: float,
        curr_dist: float,
        a_px: tuple[float, float],
        b_px: tuple[float, float],
        nx: float,
        ny: float,
        doorway_pts: list[tuple[float, float]],
        margin_px: float,
    ) -> int:
        """Return +1 (- -> +), -1 (+ -> -), or 0 if not a valid doorway-restricted crossing."""
        vx, vy = b_px[0] - a_px[0], b_px[1] - a_px[1]
        seg_len_sq = vx * vx + vy * vy
        if seg_len_sq < 4.0:
            return 0

        cross_dir = 0
        # 1. Sticky deadband side transition (-1 <-> +1)
        if prev_side == -1 and curr_side == 1:
            cross_dir = 1
        elif prev_side == 1 and curr_side == -1:
            cross_dir = -1
        # 2. Fast movement intersecting the segment directly in 1 frame
        elif prev_foot is not None and _segments_intersect(prev_foot, curr_foot, a_px, b_px):
            if prev_dist < 0.0 and curr_dist > 0.0:
                cross_dir = 1
            elif prev_dist > 0.0 and curr_dist < 0.0:
                cross_dir = -1

        if cross_dir == 0:
            return 0

        # Check intersection lies along the finite segment A->B (never on infinite line extensions)
        t_curr = ((curr_foot[0] - a_px[0]) * vx + (curr_foot[1] - a_px[1]) * vy) / seg_len_sq
        if prev_foot is not None:
            inter = _segment_intersection_point(prev_foot, curr_foot, a_px, b_px)
            t_inter = ((inter[0] - a_px[0]) * vx + (inter[1] - a_px[1]) * vy) / seg_len_sq
            if not (-0.08 <= t_inter <= 1.08):
                return 0
        else:
            inter = curr_foot
            if not (-0.08 <= t_curr <= 1.08):
                return 0

        # Restrict crossing check strictly to the configured doorway polygon
        if len(doorway_pts) >= 3:
            inter_in_or_edge = (
                point_in_polygon(inter, doorway_pts)
                or signed_distance_to_polygon(inter, doorway_pts) <= margin_px
            )
            mid_pt = ((prev_foot[0] + curr_foot[0]) * 0.5, (prev_foot[1] + curr_foot[1]) * 0.5) if prev_foot else curr_foot
            path_touches_door = (
                point_in_polygon(curr_foot, doorway_pts)
                or (prev_foot is not None and point_in_polygon(prev_foot, doorway_pts))
                or point_in_polygon(mid_pt, doorway_pts)
                or signed_distance_to_polygon(curr_foot, doorway_pts) <= margin_px
                or (prev_foot is not None and signed_distance_to_polygon(prev_foot, doorway_pts) <= margin_px)
            )
            if not (inter_in_or_edge and path_touches_door):
                return 0

        return cross_dir

    def process_frame(
        self,
        tracked_persons: list[TrackedPerson],
        lines_cfg: Camera2LinesSchema,
        frame_width: int,
        frame_height: int,
        raw_frame: np.ndarray | None = None,
        now_dt: datetime | None = None,
        now_mono: float | None = None,
        roi: PolygonROISchema | None = None,
        roi_cfg: ROIConfigSchema | None = None,
        preserve_existing_state: bool = False,
    ) -> tuple[list[TrackedPerson], list[CrossingResult]]:
        now_dt = now_dt or datetime.utcnow()
        now_m = now_mono if now_mono is not None else time.monotonic()

        # Occlusion grace: keep track states through brief obstructions; prune truly gone tracks.
        # If a track completed BOTH boundary crossings into destination (>= 1 destination frame)
        # and then exited camera FOV cleanly without returning, finalize it instead of losing the event/snapshot.
        grace = max(3.0, float(self.thresholds.occlusion_grace_seconds))
        disappear_confirm = min(1.8, max(0.8, grace * 0.35))
        cooldown = max(0.5, float(self.thresholds.duplicate_prevention_seconds))
        visible = {p.track_id for p in tracked_persons}
        disappeared_events: list[CrossingResult] = []
        to_remove: list[int] = []
        for tid, st in list(self._tracks.items()):
            if tid in visible:
                continue
            absent_for = now_m - st.last_seen_mono
            if absent_for > grace:
                to_remove.append(tid)
                continue
            if (
                absent_for >= disappear_confirm
                and not st.had_doorway_origin_only
                and st.witnessed_passage
                and st.dest_frames_seen >= 1
            ):
                if st.mask_pending:
                    if (now_m - st.last_uncertain_mono) >= cooldown:
                        st.last_uncertain_mono = now_m
                        dir_uncertain = (
                            CrossingDirection.ENTRY
                            if st.state == CrossingState.ENTERING_DOORWAY
                            else CrossingDirection.EXIT
                        )
                        disappeared_events.append(
                            self._make_uncertain_event(
                                tid,
                                dir_uncertain,
                                "partial_mask_crossing_disappeared_pending",
                                st,
                                st.dest_last_dt or now_dt,
                                st.dest_last_bbox or (0.0, 0.0, 0.0, 0.0),
                                st.dest_last_conf or 0.85,
                                st.dest_last_kps,
                                st.dest_last_frame if st.dest_last_frame is not None else raw_frame,
                            )
                        )
                    to_remove.append(tid)
                elif (
                    st.state == CrossingState.EXITING_DOORWAY
                    and st.crossed_inner_to_door
                    and st.crossed_outer_to_outside
                    and (now_m - st.last_exit_trigger_mono) >= cooldown
                ):
                    st.last_exit_trigger_mono = now_m
                    st.last_entry_trigger_mono = -1e9
                    disappeared_events.append(
                        CrossingResult(
                            camera_id=self.camera_id,
                            track_id=tid,
                            event_type=self.exit_event_type,
                            event_status=EventStatus.CONFIRMED,
                            direction=CrossingDirection.EXIT,
                            confidence=st.dest_last_conf or 0.85,
                            full_body_validated=True,
                            validation_reason="doorway_inner_to_outer_disappear_confirmed",
                            state=CrossingState.EXIT_CONFIRMED,
                            timestamp=st.dest_last_dt or now_dt,
                            bbox=st.dest_last_bbox or (0.0, 0.0, 0.0, 0.0),
                            keypoints=st.dest_last_kps,
                            snapshot_time=st.passage_time or st.dest_last_dt,
                            frame_snapshot=st.snapshot(
                                st.dest_last_frame if st.dest_last_frame is not None else raw_frame
                            ),
                            snapshot_bbox=st.passage_bbox if st.passage_bbox is not None else st.dest_last_bbox,
                        )
                    )
                    to_remove.append(tid)
                elif (
                    st.state == CrossingState.ENTERING_DOORWAY
                    and st.crossed_outer_to_door
                    and st.crossed_inner_to_inside
                    and (now_m - st.last_entry_trigger_mono) >= cooldown
                ):
                    st.last_entry_trigger_mono = now_m
                    st.last_exit_trigger_mono = -1e9
                    disappeared_events.append(
                        CrossingResult(
                            camera_id=self.camera_id,
                            track_id=tid,
                            event_type=self.entry_event_type,
                            event_status=EventStatus.CONFIRMED,
                            direction=CrossingDirection.ENTRY,
                            confidence=st.dest_last_conf or 0.85,
                            full_body_validated=True,
                            validation_reason="doorway_outer_to_inner_disappear_confirmed",
                            state=CrossingState.INSIDE,
                            timestamp=st.dest_last_dt or now_dt,
                            bbox=st.dest_last_bbox or (0.0, 0.0, 0.0, 0.0),
                            keypoints=st.dest_last_kps,
                            snapshot_time=st.passage_time or st.dest_last_dt,
                            frame_snapshot=st.snapshot(
                                st.dest_last_frame if st.dest_last_frame is not None else raw_frame
                            ),
                            snapshot_bbox=st.passage_bbox if st.passage_bbox is not None else st.dest_last_bbox,
                        )
                    )
                    to_remove.append(tid)

        for tid in to_remove:
            expired = self._tracks.pop(tid)
            if expired.pending_since_mono is not None and not any(e.track_id == tid for e in disappeared_events):
                logging.getLogger(__name__).info(
                    "Camera %s track %s lost in %s at %s after %s destination frames",
                    self.camera_id, tid, expired.state.value, expired.last_foot, expired.dest_frames_seen)

        raw_doorway = roi_cfg.polygon_points if roi_cfg is not None else (roi.points if roi is not None else [])
        doorway_pts = [(p.x * frame_width, p.y * frame_height) for p in raw_doorway] if len(raw_doorway) >= 3 else []
        inside_pts = (
            [(p.x * frame_width, p.y * frame_height) for p in roi_cfg.inside_region]
            if (roi_cfg is not None and len(roi_cfg.inside_region) >= 3)
            else []
        )
        outside_pts = (
            [(p.x * frame_width, p.y * frame_height) for p in roi_cfg.outside_region]
            if (roi_cfg is not None and len(roi_cfg.outside_region) >= 3)
            else []
        )

        outer_ln = (
            lines_cfg.outer_line
            or (roi_cfg.outer_line if roi_cfg is not None else None)
            or lines_cfg.entry_line
        )
        inner_ln = (
            lines_cfg.inner_line
            or (roi_cfg.inner_line if roi_cfg is not None else None)
            or lines_cfg.exit_line
        )

        has_doorway = len(doorway_pts) >= 3
        has_both_lines = (
            outer_ln is not None
            and inner_ln is not None
            and outer_ln.enabled
            and inner_ln.enabled
        )
        has_both_regions = len(inside_pts) >= 3 and len(outside_pts) >= 3

        if not has_doorway or (not has_both_lines and not has_both_regions):
            # Geometry incomplete — update footpoint/polygon ratio cleanly, emit zero false crossings
            for person in tracked_persons:
                x1, y1, x2, y2 = person.bbox
                foot = ((x1 + x2) * 0.5, y2)
                person.foot_point = foot
                person.center_point = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
                if has_doorway:
                    person.inside_polygon_ratio = max(
                        person.inside_polygon_ratio,
                        bbox_polygon_overlap_ratio(person.bbox, doorway_pts),
                    )
                if not preserve_existing_state:
                    if inside_pts and point_in_polygon(foot, inside_pts):
                        person.crossing_state = CrossingState.INSIDE
                        person.location_status = LocationStatus.INSIDE.value
                        person.activity_status = ActivityStatus.INSIDE_VAULT.value
                    else:
                        person.crossing_state = CrossingState.OUTSIDE
                        person.location_status = LocationStatus.OUTSIDE.value
                        person.activity_status = (
                            ActivityStatus.PERSON_DETECTED.value
                            if self.entry_event_type == EventType.OUTSIDE_ENTRY
                            else ActivityStatus.OUTSIDE_VAULT.value
                        )
                elif person.crossing_state == CrossingState.INSIDE:
                    person.location_status = LocationStatus.INSIDE.value
                    person.activity_status = ActivityStatus.INSIDE_VAULT.value
                else:
                    person.location_status = LocationStatus.OUTSIDE.value
                    person.activity_status = (
                        ActivityStatus.PERSON_DETECTED.value
                        if self.entry_event_type == EventType.OUTSIDE_ENTRY
                        else ActivityStatus.OUTSIDE_VAULT.value
                    )
            return tracked_persons, []

        confirm_req = max(2, int(self.thresholds.doorway_confirm_frames))
        cancel_req = max(1, int(self.thresholds.doorway_cancel_frames))
        pending_timeout = max(2.0, float(self.thresholds.doorway_pending_timeout_sec))

        # Region-based doorway mode when Doorway + Inside + Outside regions are configured without Outer/Inner lines
        if not has_both_lines:
            reg_people, reg_events = self._process_region_doorway(
                tracked_persons=tracked_persons,
                doorway_pts=doorway_pts,
                inside_pts=inside_pts,
                outside_pts=outside_pts,
                raw_frame=raw_frame,
                now_dt=now_dt,
                now_m=now_m,
                confirm_req=confirm_req,
                cancel_req=cancel_req,
                pending_timeout=pending_timeout,
                cooldown=cooldown,
                preserve_existing_state=preserve_existing_state,
            )
            return reg_people, disappeared_events + reg_events

        assert outer_ln is not None and inner_ln is not None
        d_center = _poly_centroid(doorway_pts)
        inside_center = _poly_centroid(inside_pts) if inside_pts else None
        outside_center = _poly_centroid(outside_pts) if outside_pts else None
        outer_mid = _line_midpoint(outer_ln, frame_width, frame_height)
        inner_mid = _line_midpoint(inner_ln, frame_width, frame_height)

        # Orient Outer Line so negative = Outside and positive = Toward Inner Line / Vault.
        # Using inner_mid (falling back to inside_center / d_center) avoids inversion when a tall
        # doorway-frame polygon extends above outer_line or overlaps outside_region.
        outer_ref = inner_mid if _point_line_signed_dist(inner_mid, outer_ln, frame_width, frame_height) > 2.0 else (inside_center or d_center)
        inner_ref = outer_mid if _point_line_signed_dist(outer_mid, inner_ln, frame_width, frame_height) > 2.0 else (outside_center or d_center)
        onx, ony, oa, ob = _orient_line_normal(outer_ln, frame_width, frame_height, outer_ref, expect_positive_at_ref=True)
        inx, iny, ia, ib = _orient_line_normal(inner_ln, frame_width, frame_height, inner_ref, expect_positive_at_ref=False)

        deadband = max(2.0, float(self.thresholds.line_deadband_px))
        margin_px = max(float(self.thresholds.doorway_polygon_margin_px), 0.04 * max(frame_width, frame_height))
        contour = np.asarray(doorway_pts, dtype=np.float32)
        approach_dist = max(20.0, float(self.thresholds.approach_margin_px))

        events: list[CrossingResult] = list(disappeared_events)
        for person in tracked_persons:
            x1, y1, x2, y2 = person.bbox
            # Bottom-center footpoint strictly required for zone & line-crossing calculations
            foot = ((x1 + x2) * 0.5, y2)
            person.foot_point = foot
            person.center_point = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
            person.inside_polygon_ratio = max(
                person.inside_polygon_ratio,
                bbox_polygon_overlap_ratio(person.bbox, doorway_pts),
            )

            d_outer = (foot[0] - oa[0]) * onx + (foot[1] - oa[1]) * ony
            d_inner = (foot[0] - ia[0]) * inx + (foot[1] - ia[1]) * iny
            outer_side = -1 if d_outer < -deadband else (1 if d_outer > deadband else None)
            inner_side = -1 if d_inner < -deadband else (1 if d_inner > deadband else None)

            in_doorway = cv2.pointPolygonTest(contour, foot, True) >= -min(deadband, 8)
            in_mid_doorway = in_doorway and d_outer >= 0 and d_inner <= 0
            # ByteTrack can predict feet a few pixels beyond the frame.
            # Permit rounding at polygon borders while keeping doorway threshold gates strict.
            zone_foot = (min(frame_width-1,max(0,foot[0])), min(frame_height-1,max(0,foot[1])))
            tolerance = .005 * min(frame_width, frame_height)
            in_in_poly = bool(inside_pts) and signed_distance_to_polygon(zone_foot, inside_pts) <= tolerance
            in_out_poly = bool(outside_pts) and signed_distance_to_polygon(zone_foot, outside_pts) <= tolerance

            dist_ia, t_ia = _point_to_segment_dist_t(zone_foot, ia, ib)
            dist_oa, t_oa = _point_to_segment_dist_t(zone_foot, oa, ob)
            gate_band = max(deadband * 2.0, 20.0)
            near_inner_gate = in_doorway or (dist_ia <= gate_band and -0.10 <= t_ia <= 1.10)
            near_outer_gate = in_mid_doorway or (dist_oa <= gate_band and -0.10 <= t_oa <= 1.10)

            # Classify inside/outside using explicit room polygons away from the doorway gate so an
            # angled finite threshold line cannot misclassify people inside the room as OUTSIDE.
            in_inside = (d_inner > deadband and (not inside_pts or in_in_poly)) or (
                in_in_poly and not near_inner_gate and not in_out_poly
            )
            in_outside = (d_outer < -deadband and (not outside_pts or in_out_poly)) or (
                in_out_poly and not near_outer_gate and not in_in_poly
            )

            st = self._tracks.get(person.track_id)
            if st is None:
                if in_inside:
                    init_state = CrossingState.INSIDE
                    had_mid = False
                elif in_mid_doorway or (in_doorway and not in_outside):
                    # Spawned strictly inside doorway threshold (e.g. after obstruction): wait for clear side
                    init_state = CrossingState.OUTSIDE
                    had_mid = True
                else:
                    init_state = CrossingState.OUTSIDE
                    had_mid = False

                st = _DoorwayTrackState(
                    state=init_state,
                    last_foot=foot,
                    last_outer_side=outer_side,
                    last_inner_side=inner_side,
                    last_seen_mono=now_m,
                    had_doorway_origin_only=had_mid,
                    prev_outer_abs_dist=abs(d_outer),
                    prev_inner_abs_dist=abs(d_inner),
                )
                self._tracks[person.track_id] = st
                if not preserve_existing_state:
                    person.crossing_state = st.state
                self._populate_workflow_status(person, st, abs(d_outer), abs(d_inner), deadband, events)
                continue

            if st.pending_since_mono is None:
                st.passage_frame = None
            st.last_seen_mono = now_m
            prev_foot = st.last_foot
            prev_d_outer = ((prev_foot[0] - oa[0]) * onx + (prev_foot[1] - oa[1]) * ony) if prev_foot else d_outer
            prev_d_inner = ((prev_foot[0] - ia[0]) * inx + (prev_foot[1] - ia[1]) * iny) if prev_foot else d_inner

            outer_cross = self._check_line_cross(
                prev_foot, foot, st.last_outer_side, outer_side, prev_d_outer, d_outer, oa, ob, onx, ony, doorway_pts, margin_px
            )
            inner_cross = self._check_line_cross(
                prev_foot, foot, st.last_inner_side, inner_side, prev_d_inner, d_inner, ia, ib, inx, iny, doorway_pts, margin_px
            )

            # Settle mid-doorway spawn flag once person exits to a clear side
            if st.had_doorway_origin_only:
                if in_inside:
                    st.had_doorway_origin_only = False
                    st.state = CrossingState.INSIDE
                elif in_outside:
                    st.had_doorway_origin_only = False
                    st.state = CrossingState.OUTSIDE
                else:
                    if outer_side is not None:
                        st.last_outer_side = outer_side
                    if inner_side is not None:
                        st.last_inner_side = inner_side
                    st.last_foot = foot
                    if not preserve_existing_state:
                        person.crossing_state = st.state
                    self._populate_workflow_status(person, st, abs(d_outer), abs(d_inner), deadband, events)
                    continue

            # Once EXIT_CONFIRMED settles outside on following frame, re-arm to OUTSIDE for repeated traversals
            if st.state == CrossingState.EXIT_CONFIRMED:
                st.state = CrossingState.OUTSIDE

            if st.pending_since_mono is not None and now_m - st.pending_since_mono > pending_timeout:
                logging.getLogger(__name__).info("Camera %s track %s timed out in %s at %s",
                                                 self.camera_id, person.track_id, st.state.value, foot)
                if st.mask_pending and (now_m - st.last_uncertain_mono) >= cooldown:
                    st.last_uncertain_mono = now_m
                    dir_u = (
                        CrossingDirection.ENTRY
                        if st.state == CrossingState.ENTERING_DOORWAY
                        else CrossingDirection.EXIT
                    )
                    events.append(
                        self._make_uncertain_event(
                            person.track_id,
                            dir_u,
                            "partial_mask_crossing_timeout_pending",
                            st,
                            now_dt,
                            person.bbox,
                            person.confidence,
                            person.keypoints,
                            raw_frame,
                        )
                    )
                    person.location_status = LocationStatus.UNKNOWN.value
                    person.activity_status = ActivityStatus.PENDING_VERIFICATION.value
                del self._tracks[person.track_id]
                continue
            # Clip the observed stride to the strip between the lines. A
            # sampled foot may be beyond the polygon before the next frame.
            if prev_foot and (outer_cross or inner_cross) and not in_mid_doorway:
                lo, hi = 0., 1.
                for start, end in ((prev_d_outer, d_outer), (-prev_d_inner, -d_inner)):
                    if start < 0 and end < 0:
                        hi = -1.
                        break
                    if start < 0:
                        lo = max(lo, start / (start-end))
                    elif end < 0:
                        hi = min(hi, start / (start-end))
                if hi > lo:
                    for fraction in (.5, .25, .75):
                        t = lo + fraction * (hi-lo)
                        sample = tuple(a + t*(b-a) for a,b in zip(prev_foot,foot))
                        if cv2.pointPolygonTest(contour, sample, True) >= -margin_px:
                            in_mid_doorway = True
                            break
            if outer_cross and inner_cross:
                # A single stride must intersect both segments (matching the 8% endpoint tolerance) in order.
                a = _segment_cross_point_extended(prev_foot, foot, oa, ob, ext=0.08) if prev_foot else None
                b = _segment_cross_point_extended(prev_foot, foot, ia, ib, ext=0.08) if prev_foot else None
                if not (prev_foot and outer_cross == inner_cross and a is not None and b is not None):
                    in_mid_doorway = False
                else:
                    ordered = sum((b[i]-a[i])*(foot[i]-prev_foot[i]) for i in (0,1))
                    in_mid_doorway &= ordered * outer_cross > 0
            if st.state in (CrossingState.ENTERING_DOORWAY, CrossingState.EXITING_DOORWAY):
                st.witnessed_passage |= in_mid_doorway

            if outer_cross or inner_cross:
                logging.getLogger(__name__).info(
                    "Camera %s track %s %s foot=(%.3f,%.3f) outer=%d inner=%d passage=%s",
                    self.camera_id, person.track_id, st.state.value, foot[0]/frame_width,
                    foot[1]/frame_height, outer_cross, inner_cross, in_mid_doorway)
            # Evaluate directional sequence strictly from current state
            if st.state in (CrossingState.OUTSIDE, CrossingState.APPROACHING_ENTRY, CrossingState.ENTERING_DOORWAY):
                fresh_outer_entry = outer_cross == 1 and st.state != CrossingState.ENTERING_DOORWAY
                if fresh_outer_entry:
                    st.witnessed_passage = in_mid_doorway
                    st.state = CrossingState.ENTERING_DOORWAY
                    st.crossed_outer_to_door = True
                    st.crossed_inner_to_inside = False
                    st.confirm_frames = 0
                    st.abort_frames = 0
                    st.pending_since_mono = now_m
                    st.dest_frames_seen = 0
                    st.dest_last_frame = None
                    st.passage_time = now_dt if raw_frame is not None else None
                    st.passage_bbox = person.bbox if raw_frame is not None else None
                    st.passage_frame = raw_frame.copy() if raw_frame is not None else None

                if st.state == CrossingState.ENTERING_DOORWAY:
                    if (not fresh_outer_entry) and outer_cross == -1:
                        # Returned back out across Outer Line -> cancel pending entry!
                        st.mask_pending = False
                        st.crossed_outer_to_door = False
                        st.crossed_inner_to_inside = False
                        st.confirm_frames = 0
                        st.abort_frames = 0
                        st.pending_since_mono = None
                        st.dest_frames_seen = 0
                        st.dest_last_frame = None
                        st.state = CrossingState.OUTSIDE
                    elif (not st.crossed_inner_to_inside) and inner_cross == 1 and st.witnessed_passage and st.crossed_outer_to_door:
                        # Crossed 2nd boundary line (Inner Line) toward Inside (handles same-frame narrow threshold too)
                        st.crossed_inner_to_inside = True
                        st.confirm_frames = 1 if (in_inside) else 0
                        st.abort_frames = 0
                        if in_inside:
                            st.dest_frames_seen = max(st.dest_frames_seen, 1)
                            st.dest_last_dt = now_dt
                            st.dest_last_bbox = person.bbox
                            st.dest_last_conf = person.confidence
                            st.dest_last_kps = person.keypoints
                            if raw_frame is not None:
                                st.dest_last_frame = raw_frame.copy()
                    elif (not fresh_outer_entry) and st.crossed_inner_to_inside:
                        if (not in_inside) and (inner_cross == -1 or d_inner < -deadband):
                            # Stepped back out of inside region past deadband into doorway -> cancel 2nd crossing
                            st.crossed_inner_to_inside = False
                            st.confirm_frames = 0
                            st.dest_frames_seen = 0
                            st.dest_last_frame = None
                        elif in_inside:
                            st.confirm_frames += 1
                            st.dest_frames_seen += 1
                            st.dest_last_dt = now_dt
                            st.dest_last_bbox = person.bbox
                            st.dest_last_conf = person.confidence
                            st.dest_last_kps = person.keypoints
                            if raw_frame is not None:
                                st.dest_last_frame = raw_frame.copy()
                        else:
                            st.confirm_frames = 0
                    elif not fresh_outer_entry:
                        # Waiting between Outer Line and Inner Line
                        if in_outside:
                            st.abort_frames += 1
                        else:
                            st.abort_frames = 0
                        timed_out = st.pending_since_mono is not None and (now_m - st.pending_since_mono) > pending_timeout
                        if st.abort_frames >= cancel_req or timed_out:
                            if timed_out and st.mask_pending and (now_m - st.last_uncertain_mono) >= cooldown:
                                st.last_uncertain_mono = now_m
                                events.append(
                                    self._make_uncertain_event(
                                        person.track_id,
                                        CrossingDirection.ENTRY,
                                        "partial_mask_entry_timeout_pending",
                                        st,
                                        now_dt,
                                        person.bbox,
                                        person.confidence,
                                        person.keypoints,
                                        raw_frame,
                                    )
                                )
                            st.mask_pending = False
                            st.crossed_outer_to_door = False
                            st.crossed_inner_to_inside = False
                            st.confirm_frames = 0
                            st.abort_frames = 0
                            st.pending_since_mono = None
                            st.dest_frames_seen = 0
                            st.dest_last_frame = None
                            st.state = CrossingState.OUTSIDE

                    # Confirm complete ENTRY sequence after consecutive frames inside + segmentation mask check
                    if st.crossed_outer_to_door and st.crossed_inner_to_inside and st.confirm_frames >= confirm_req:
                        seg_res = None
                        mask_verified = True
                        if self.segmentation_engine is not None and raw_frame is not None and float(raw_frame.std()) >= 1.5:
                            seg_res = self.segmentation_engine.segment_person(raw_frame, person.bbox)
                            mask_verified, _frac, _mreason = verify_full_body_mask_crossed(
                                seg_res, ia, ib, (inx, iny), expect_positive=True
                            )
                        if not mask_verified:
                            # Partial / incomplete mask crossing: wait for complete body crossing or mark pending
                            st.mask_pending = True
                        else:
                            st.mask_pending = False
                            st.crossed_outer_to_door = False
                            st.crossed_inner_to_inside = False
                            st.confirm_frames = 0
                            st.abort_frames = 0
                            st.pending_since_mono = None
                            st.dest_frames_seen = 0
                            st.dest_last_frame = None
                            st.state = CrossingState.INSIDE
                            st.just_entered = True
                            if (now_m - st.last_entry_trigger_mono) >= cooldown:
                                st.last_entry_trigger_mono = now_m
                                st.last_exit_trigger_mono = -1e9
                                person.crossing_direction = CrossingDirection.ENTRY
                                p_bbox = st.passage_bbox
                                st.passage_bbox = None
                                events.append(
                                    CrossingResult(
                                        camera_id=self.camera_id,
                                        track_id=person.track_id,
                                        event_type=self.entry_event_type,
                                        event_status=EventStatus.CONFIRMED,
                                        direction=CrossingDirection.ENTRY,
                                        confidence=person.confidence,
                                        full_body_validated=True,
                                        validation_reason="doorway_outer_to_inner_confirmed",
                                        state=CrossingState.INSIDE,
                                        timestamp=now_dt,
                                        bbox=person.bbox,
                                        keypoints=person.keypoints,
                                        snapshot_time=st.passage_time,
                                        frame_snapshot=st.snapshot(raw_frame),
                                        snapshot_bbox=p_bbox or person.bbox,
                                        segmentation_result=seg_res,
                                    )
                                )
                else:
                    # OUTSIDE or APPROACHING_ENTRY without having entered doorway yet
                    moving_toward = (
                        st.prev_outer_abs_dist is not None
                        and abs(d_outer) < st.prev_outer_abs_dist - 1.5
                    )
                    near_door = abs(d_outer) <= approach_dist and (-0.15 <= ((foot[0] - oa[0]) * (ob[0] - oa[0]) + (foot[1] - oa[1]) * (ob[1] - oa[1])) / max(1.0, (ob[0] - oa[0]) ** 2 + (ob[1] - oa[1]) ** 2) <= 1.15)
                    if near_door and moving_toward:
                        st.state = CrossingState.APPROACHING_ENTRY
                    elif not near_door:
                        st.state = CrossingState.OUTSIDE

            elif st.state in (CrossingState.INSIDE, CrossingState.APPROACHING_EXIT, CrossingState.EXITING_DOORWAY):
                fresh_inner_exit = inner_cross == -1 and st.state != CrossingState.EXITING_DOORWAY
                if fresh_inner_exit:
                    st.witnessed_passage = in_mid_doorway
                    st.state = CrossingState.EXITING_DOORWAY
                    st.crossed_inner_to_door = True
                    st.crossed_outer_to_outside = False
                    st.confirm_frames = 0
                    st.abort_frames = 0
                    st.pending_since_mono = now_m
                    st.dest_frames_seen = 0
                    st.dest_last_frame = None
                    st.passage_time = now_dt if raw_frame is not None else None
                    st.passage_bbox = person.bbox if raw_frame is not None else None
                    st.passage_frame = raw_frame.copy() if raw_frame is not None else None

                if st.state == CrossingState.EXITING_DOORWAY:
                    if (not fresh_inner_exit) and inner_cross == 1:
                        # Stepped into doorway from Inside, then returned Inside -> cancel pending exit!
                        st.mask_pending = False
                        st.crossed_inner_to_door = False
                        st.crossed_outer_to_outside = False
                        st.confirm_frames = 0
                        st.abort_frames = 0
                        st.pending_since_mono = None
                        st.dest_frames_seen = 0
                        st.dest_last_frame = None
                        st.state = CrossingState.INSIDE
                    elif (not st.crossed_outer_to_outside) and outer_cross == -1 and st.witnessed_passage and st.crossed_inner_to_door:
                        # Crossed 2nd boundary line (Outer Line) toward Outside (handles same-frame narrow threshold too)
                        st.crossed_outer_to_outside = True
                        st.confirm_frames = 1 if (in_outside) else 0
                        st.abort_frames = 0
                        if in_outside:
                            st.dest_frames_seen = max(st.dest_frames_seen, 1)
                            st.dest_last_dt = now_dt
                            st.dest_last_bbox = person.bbox
                            st.dest_last_conf = person.confidence
                            st.dest_last_kps = person.keypoints
                            if raw_frame is not None:
                                st.dest_last_frame = raw_frame.copy()
                    elif (not fresh_inner_exit) and st.crossed_outer_to_outside:
                        if (not in_outside) and (outer_cross == 1 or d_outer > deadband):
                            # Stepped back out of outside region past deadband into doorway -> cancel
                            st.crossed_outer_to_outside = False
                            st.confirm_frames = 0
                            st.dest_frames_seen = 0
                            st.dest_last_frame = None
                        elif in_outside:
                            st.confirm_frames += 1
                            st.dest_frames_seen += 1
                            st.dest_last_dt = now_dt
                            st.dest_last_bbox = person.bbox
                            st.dest_last_conf = person.confidence
                            st.dest_last_kps = person.keypoints
                            if raw_frame is not None:
                                st.dest_last_frame = raw_frame.copy()
                        else:
                            st.confirm_frames = 0
                    elif not fresh_inner_exit:
                        if in_inside:
                            st.abort_frames += 1
                        else:
                            st.abort_frames = 0
                        timed_out = st.pending_since_mono is not None and (now_m - st.pending_since_mono) > pending_timeout
                        if st.abort_frames >= cancel_req or timed_out:
                            if timed_out and st.mask_pending and (now_m - st.last_uncertain_mono) >= cooldown:
                                st.last_uncertain_mono = now_m
                                events.append(
                                    self._make_uncertain_event(
                                        person.track_id,
                                        CrossingDirection.EXIT,
                                        "partial_mask_exit_timeout_pending",
                                        st,
                                        now_dt,
                                        person.bbox,
                                        person.confidence,
                                        person.keypoints,
                                        raw_frame,
                                    )
                                )
                            st.mask_pending = False
                            st.crossed_inner_to_door = False
                            st.crossed_outer_to_outside = False
                            st.confirm_frames = 0
                            st.abort_frames = 0
                            st.pending_since_mono = None
                            st.dest_frames_seen = 0
                            st.dest_last_frame = None
                            st.state = CrossingState.INSIDE

                    # Confirm complete EXIT sequence after consecutive frames outside + segmentation mask check
                    if st.crossed_inner_to_door and st.crossed_outer_to_outside and st.confirm_frames >= confirm_req:
                        seg_res = None
                        mask_verified = True
                        if self.segmentation_engine is not None and raw_frame is not None and float(raw_frame.std()) >= 1.5:
                            seg_res = self.segmentation_engine.segment_person(raw_frame, person.bbox)
                            mask_verified, _frac, _mreason = verify_full_body_mask_crossed(
                                seg_res, oa, ob, (onx, ony), expect_positive=False
                            )
                        if not mask_verified:
                            st.mask_pending = True
                        else:
                            st.mask_pending = False
                            st.crossed_inner_to_door = False
                            st.crossed_outer_to_outside = False
                            st.confirm_frames = 0
                            st.abort_frames = 0
                            st.pending_since_mono = None
                            st.dest_frames_seen = 0
                            st.dest_last_frame = None
                            st.state = CrossingState.EXIT_CONFIRMED
                            if (now_m - st.last_exit_trigger_mono) >= cooldown:
                                st.last_exit_trigger_mono = now_m
                                st.last_entry_trigger_mono = -1e9
                                person.crossing_direction = CrossingDirection.EXIT
                                p_bbox = st.passage_bbox
                                st.passage_bbox = None
                                events.append(
                                    CrossingResult(
                                        camera_id=self.camera_id,
                                        track_id=person.track_id,
                                        event_type=self.exit_event_type,
                                        event_status=EventStatus.CONFIRMED,
                                        direction=CrossingDirection.EXIT,
                                        confidence=person.confidence,
                                        full_body_validated=True,
                                        validation_reason="doorway_inner_to_outer_confirmed",
                                        state=CrossingState.EXIT_CONFIRMED,
                                        timestamp=now_dt,
                                        bbox=person.bbox,
                                        keypoints=person.keypoints,
                                        snapshot_time=st.passage_time,
                                        frame_snapshot=st.snapshot(raw_frame),
                                        snapshot_bbox=p_bbox or person.bbox,
                                        segmentation_result=seg_res,
                                    )
                                )
                else:
                    # INSIDE or APPROACHING_EXIT without having crossed Inner Line into doorway
                    moving_toward = (
                        st.prev_inner_abs_dist is not None
                        and abs(d_inner) < st.prev_inner_abs_dist - 1.5
                    )
                    near_door = abs(d_inner) <= approach_dist and (-0.15 <= ((foot[0] - ia[0]) * (ib[0] - ia[0]) + (foot[1] - ia[1]) * (ib[1] - ia[1])) / max(1.0, (ib[0] - ia[0]) ** 2 + (ib[1] - ia[1]) ** 2) <= 1.15)
                    if near_door and moving_toward:
                        st.state = CrossingState.APPROACHING_EXIT
                    elif not near_door:
                        st.state = CrossingState.INSIDE

            if outer_side is not None:
                st.last_outer_side = outer_side
            if inner_side is not None:
                st.last_inner_side = inner_side
            st.last_foot = foot
            st.prev_outer_abs_dist = abs(d_outer)
            st.prev_inner_abs_dist = abs(d_inner)

            if not preserve_existing_state or events:
                person.crossing_state = st.state

            self._populate_workflow_status(person, st, abs(d_outer), abs(d_inner), deadband, events)

        return tracked_persons, events

    def _process_region_doorway(
        self,
        tracked_persons: list[TrackedPerson],
        doorway_pts: list[tuple[float, float]],
        inside_pts: list[tuple[float, float]],
        outside_pts: list[tuple[float, float]],
        raw_frame: np.ndarray | None,
        now_dt: datetime,
        now_m: float,
        confirm_req: int,
        cancel_req: int,
        pending_timeout: float,
        cooldown: float,
        preserve_existing_state: bool,
    ) -> tuple[list[TrackedPerson], list[CrossingResult]]:
        """Sequential Doorway + Outside Region + Inside Region crossing when Outer/Inner lines are omitted."""
        outside_center = _poly_centroid(outside_pts)
        inside_center = _poly_centroid(inside_pts)
        outside_inside_door = point_in_polygon(outside_center, doorway_pts)
        inside_inside_door = point_in_polygon(inside_center, doorway_pts)
        deadband = max(2.0, float(self.thresholds.line_deadband_px))
        approach_dist = max(20.0, float(self.thresholds.approach_margin_px))
        events: list[CrossingResult] = []

        for person in tracked_persons:
            x1, y1, x2, y2 = person.bbox
            foot = ((x1 + x2) * 0.5, y2)
            person.foot_point = foot
            person.center_point = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
            person.inside_polygon_ratio = max(
                person.inside_polygon_ratio,
                bbox_polygon_overlap_ratio(person.bbox, doorway_pts),
            )

            in_door_poly = point_in_polygon(foot, doorway_pts)
            in_in_poly = point_in_polygon(foot, inside_pts)
            in_out_poly = point_in_polygon(foot, outside_pts)
            d_door = max(0.0, signed_distance_to_polygon(foot, doorway_pts))

            in_inside = in_in_poly and (not in_door_poly or inside_inside_door)
            in_outside = in_out_poly and (not in_door_poly or outside_inside_door) and not in_inside
            in_doorway = in_door_poly and not in_inside and not in_outside

            st = self._tracks.get(person.track_id)
            if st is None:
                st = _DoorwayTrackState(
                    state=CrossingState.INSIDE if in_inside else CrossingState.OUTSIDE,
                    last_foot=foot,
                    last_seen_mono=now_m,
                    had_doorway_origin_only=not (in_inside or in_outside),
                    prev_door_dist=d_door,
                )
                self._tracks[person.track_id] = st
                if not preserve_existing_state:
                    person.crossing_state = st.state
                self._populate_workflow_status(
                    person,
                    st,
                    d_door if not in_inside else 1e6,
                    d_door if in_inside else 1e6,
                    deadband,
                    events,
                )
                continue

            if st.pending_since_mono is None:
                st.passage_frame = None
            st.last_seen_mono = now_m
            if st.had_doorway_origin_only:
                if in_inside:
                    st.had_doorway_origin_only = False
                    st.state = CrossingState.INSIDE
                elif in_outside:
                    st.had_doorway_origin_only = False
                    st.state = CrossingState.OUTSIDE
                st.last_foot = foot
                st.prev_door_dist = d_door
                if not preserve_existing_state:
                    person.crossing_state = st.state
                self._populate_workflow_status(
                    person,
                    st,
                    d_door if not in_inside else 1e6,
                    d_door if in_inside else 1e6,
                    deadband,
                    events,
                )
                continue

            if st.state == CrossingState.EXIT_CONFIRMED:
                st.state = CrossingState.OUTSIDE

            moving_toward_door = st.prev_door_dist is not None and d_door < st.prev_door_dist - 1.5

            if st.state in (CrossingState.OUTSIDE, CrossingState.APPROACHING_ENTRY):
                if in_doorway:
                    st.witnessed_passage = True
                    st.state = CrossingState.ENTERING_DOORWAY
                    st.crossed_outer_to_door = True
                    st.crossed_inner_to_inside = False
                    st.confirm_frames = 0
                    st.abort_frames = 0
                    st.mask_pending = False
                    st.pending_since_mono = now_m
                    st.dest_frames_seen = 0
                    st.dest_last_frame = None
                    st.passage_time = now_dt if raw_frame is not None else None
                    st.passage_bbox = person.bbox if raw_frame is not None else None
                    st.passage_frame = raw_frame.copy() if raw_frame is not None else None
                elif moving_toward_door and d_door <= approach_dist:
                    st.state = CrossingState.APPROACHING_ENTRY
                elif d_door > approach_dist:
                    st.state = CrossingState.OUTSIDE
            elif st.state == CrossingState.ENTERING_DOORWAY:
                if in_inside:
                    st.crossed_inner_to_inside = True
                    st.confirm_frames += 1
                    st.abort_frames = 0
                    st.dest_frames_seen += 1
                    st.dest_last_dt = now_dt
                    st.dest_last_bbox = person.bbox
                    st.dest_last_conf = person.confidence
                    st.dest_last_kps = person.keypoints
                    if raw_frame is not None:
                        st.dest_last_frame = raw_frame.copy()
                elif in_outside:
                    st.mask_pending = False
                    st.crossed_inner_to_inside = False
                    st.confirm_frames = 0
                    st.dest_frames_seen = 0
                    st.dest_last_frame = None
                    st.abort_frames += 1
                else:
                    st.abort_frames = 0
                    st.crossed_inner_to_inside = False
                    st.confirm_frames = 0

                timed_out = st.pending_since_mono is not None and (now_m - st.pending_since_mono) > pending_timeout
                if st.abort_frames >= cancel_req or timed_out:
                    if timed_out and st.mask_pending and (now_m - st.last_uncertain_mono) >= cooldown:
                        st.last_uncertain_mono = now_m
                        events.append(
                            self._make_uncertain_event(
                                person.track_id,
                                CrossingDirection.ENTRY,
                                "partial_mask_entry_timeout_pending",
                                st,
                                now_dt,
                                person.bbox,
                                person.confidence,
                                person.keypoints,
                                raw_frame,
                            )
                        )
                    st.mask_pending = False
                    st.crossed_outer_to_door = False
                    st.crossed_inner_to_inside = False
                    st.confirm_frames = 0
                    st.abort_frames = 0
                    st.pending_since_mono = None
                    st.dest_frames_seen = 0
                    st.dest_last_frame = None
                    st.state = CrossingState.OUTSIDE
                elif st.crossed_outer_to_door and st.crossed_inner_to_inside and st.confirm_frames >= confirm_req:
                    seg_res = None
                    mask_verified = True
                    if self.segmentation_engine is not None and raw_frame is not None and float(raw_frame.std()) >= 1.5:
                        seg_res = self.segmentation_engine.segment_person(raw_frame, person.bbox)
                        mask_verified, _frac, _mreason = verify_full_body_mask_in_polygon(seg_res, inside_pts)
                    if not mask_verified:
                        st.mask_pending = True
                    else:
                        st.mask_pending = False
                        st.crossed_outer_to_door = False
                        st.crossed_inner_to_inside = False
                        st.confirm_frames = 0
                        st.abort_frames = 0
                        st.pending_since_mono = None
                        st.dest_frames_seen = 0
                        st.dest_last_frame = None
                        st.state = CrossingState.INSIDE
                        st.just_entered = True
                        if (now_m - st.last_entry_trigger_mono) >= cooldown:
                            st.last_entry_trigger_mono = now_m
                            st.last_exit_trigger_mono = -1e9
                            person.crossing_direction = CrossingDirection.ENTRY
                            p_bbox = st.passage_bbox
                            st.passage_bbox = None
                            events.append(
                                CrossingResult(
                                    camera_id=self.camera_id,
                                    track_id=person.track_id,
                                    event_type=self.entry_event_type,
                                    event_status=EventStatus.CONFIRMED,
                                    direction=CrossingDirection.ENTRY,
                                    confidence=person.confidence,
                                    full_body_validated=True,
                                    validation_reason="doorway_outside_to_inside_region_confirmed",
                                    state=CrossingState.INSIDE,
                                    timestamp=now_dt,
                                    bbox=person.bbox,
                                    keypoints=person.keypoints,
                                    snapshot_time=st.passage_time,
                                    frame_snapshot=st.snapshot(raw_frame),
                                    snapshot_bbox=p_bbox or person.bbox,
                                    segmentation_result=seg_res,
                                )
                            )
            elif st.state in (CrossingState.INSIDE, CrossingState.APPROACHING_EXIT):
                if in_doorway:
                    st.witnessed_passage = True
                    st.state = CrossingState.EXITING_DOORWAY
                    st.crossed_inner_to_door = True
                    st.crossed_outer_to_outside = False
                    st.confirm_frames = 0
                    st.abort_frames = 0
                    st.mask_pending = False
                    st.pending_since_mono = now_m
                    st.dest_frames_seen = 0
                    st.dest_last_frame = None
                    st.passage_time = now_dt if raw_frame is not None else None
                    st.passage_bbox = person.bbox if raw_frame is not None else None
                    st.passage_frame = raw_frame.copy() if raw_frame is not None else None
                elif moving_toward_door and d_door <= approach_dist:
                    st.state = CrossingState.APPROACHING_EXIT
                elif d_door > approach_dist:
                    st.state = CrossingState.INSIDE
            elif st.state == CrossingState.EXITING_DOORWAY:
                if in_outside:
                    st.crossed_outer_to_outside = True
                    st.confirm_frames += 1
                    st.abort_frames = 0
                    st.dest_frames_seen += 1
                    st.dest_last_dt = now_dt
                    st.dest_last_bbox = person.bbox
                    st.dest_last_conf = person.confidence
                    st.dest_last_kps = person.keypoints
                    if raw_frame is not None:
                        st.dest_last_frame = raw_frame.copy()
                elif in_inside:
                    st.mask_pending = False
                    st.crossed_outer_to_outside = False
                    st.confirm_frames = 0
                    st.dest_frames_seen = 0
                    st.dest_last_frame = None
                    st.abort_frames += 1
                else:
                    st.abort_frames = 0
                    st.crossed_outer_to_outside = False
                    st.confirm_frames = 0

                timed_out = st.pending_since_mono is not None and (now_m - st.pending_since_mono) > pending_timeout
                if st.abort_frames >= cancel_req or timed_out:
                    if timed_out and st.mask_pending and (now_m - st.last_uncertain_mono) >= cooldown:
                        st.last_uncertain_mono = now_m
                        events.append(
                            self._make_uncertain_event(
                                person.track_id,
                                CrossingDirection.EXIT,
                                "partial_mask_exit_timeout_pending",
                                st,
                                now_dt,
                                person.bbox,
                                person.confidence,
                                person.keypoints,
                                raw_frame,
                            )
                        )
                    st.mask_pending = False
                    st.crossed_inner_to_door = False
                    st.crossed_outer_to_outside = False
                    st.confirm_frames = 0
                    st.abort_frames = 0
                    st.pending_since_mono = None
                    st.dest_frames_seen = 0
                    st.dest_last_frame = None
                    st.state = CrossingState.INSIDE
                elif st.crossed_inner_to_door and st.crossed_outer_to_outside and st.confirm_frames >= confirm_req:
                    seg_res = None
                    mask_verified = True
                    if self.segmentation_engine is not None and raw_frame is not None and float(raw_frame.std()) >= 1.5:
                        seg_res = self.segmentation_engine.segment_person(raw_frame, person.bbox)
                        mask_verified, _frac, _mreason = verify_full_body_mask_in_polygon(seg_res, outside_pts)
                    if not mask_verified:
                        st.mask_pending = True
                    else:
                        st.mask_pending = False
                        st.crossed_inner_to_door = False
                        st.crossed_outer_to_outside = False
                        st.confirm_frames = 0
                        st.abort_frames = 0
                        st.pending_since_mono = None
                        st.dest_frames_seen = 0
                        st.dest_last_frame = None
                        st.state = CrossingState.EXIT_CONFIRMED
                        if (now_m - st.last_exit_trigger_mono) >= cooldown:
                            st.last_exit_trigger_mono = now_m
                            st.last_entry_trigger_mono = -1e9
                            person.crossing_direction = CrossingDirection.EXIT
                            p_bbox = st.passage_bbox
                            st.passage_bbox = None
                            events.append(
                                CrossingResult(
                                    camera_id=self.camera_id,
                                    track_id=person.track_id,
                                    event_type=self.exit_event_type,
                                    event_status=EventStatus.CONFIRMED,
                                    direction=CrossingDirection.EXIT,
                                    confidence=person.confidence,
                                    full_body_validated=True,
                                    validation_reason="doorway_inside_to_outside_region_confirmed",
                                    state=CrossingState.EXIT_CONFIRMED,
                                    timestamp=now_dt,
                                    bbox=person.bbox,
                                    keypoints=person.keypoints,
                                    snapshot_time=st.passage_time,
                                    frame_snapshot=st.snapshot(raw_frame),
                                    snapshot_bbox=p_bbox or person.bbox,
                                    segmentation_result=seg_res,
                                )
                            )

            st.last_foot = foot
            st.prev_door_dist = d_door
            if not preserve_existing_state or events:
                person.crossing_state = st.state

            is_in_side = in_inside or st.state in (
                CrossingState.INSIDE,
                CrossingState.APPROACHING_EXIT,
                CrossingState.EXITING_DOORWAY,
            )
            self._populate_workflow_status(
                person,
                st,
                d_door if not is_in_side else 1e6,
                d_door if is_in_side else 1e6,
                deadband,
                events,
            )

        return tracked_persons, events
