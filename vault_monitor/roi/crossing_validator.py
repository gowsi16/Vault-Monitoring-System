"""Module 6: Full-Body Crossing Validator — pose + bbox visibility & temporal state machine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np

from vault_monitor.config import CrossingThresholds
from vault_monitor.models.schemas import (
    BodyVisibilityResult,
    CameraRole,
    CrossingDirection,
    CrossingResult,
    CrossingState,
    EventStatus,
    EventType,
    PolygonROISchema,
    TrackedPerson,
)
from .polygon_manager import (
    bbox_polygon_overlap_ratio,
    normalize_direction,
    point_in_polygon,
    signed_distance_to_polygon,
)

# COCO 17 keypoint indices
_HEAD_KPS = (0, 1, 2, 3, 4)
_SHOULDER_KPS = (5, 6)
_HIP_KPS = (11, 12)
_KNEE_KPS = (13, 14)
_ANKLE_KPS = (15, 16)


def _visible_kps(
    keypoints: list[tuple[float, float, float]] | None,
    indices: tuple[int, ...],
    min_conf: float,
) -> list[tuple[float, float, float]]:
    if not keypoints:
        return []
    out: list[tuple[float, float, float]] = []
    for i in indices:
        if 0 <= i < len(keypoints):
            x, y, c = keypoints[i]
            if c >= min_conf and (x > 0 or y > 0):
                out.append((x, y, c))
    return out


def _intersection_over_self(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    return inter / area_a


def validate_body_visibility(
    bbox: tuple[float, float, float, float],
    keypoints: list[tuple[float, float, float]] | None,
    other_bboxes: list[tuple[float, float, float, float]],
    frame_width: int,
    frame_height: int,
    thresholds: CrossingThresholds,
    keypoint_conf: float = 0.30,
    require_pose: bool = True,
) -> BodyVisibilityResult:
    """Verify full head-to-feet body visibility using bbox geometry, border clipping, occlusion, and pose keypoints."""
    x1, y1, x2, y2 = bbox
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)

    if bh < frame_height * thresholds.min_person_height_ratio or bw < 10.0:
        return BodyVisibilityResult(
            is_full_body=False,
            has_head=False,
            has_torso=False,
            has_legs_feet=False,
            reason="person_too_small_or_fragment",
        )

    # Edge-clipping guard (head or feet cut off at top/bottom edge of camera view)
    margin_x = frame_width * thresholds.edge_clip_margin_ratio
    margin_y = frame_height * thresholds.edge_clip_margin_ratio
    clipped: list[str] = []
    if y1 <= margin_y:
        clipped.append("top")
    if y2 >= frame_height - margin_y:
        clipped.append("bottom")
    if x1 <= margin_x:
        clipped.append("left")
    if x2 >= frame_width - margin_x:
        clipped.append("right")

    # Check crowd/object occlusion against other person bounding boxes
    max_overlap = 0.0
    for ob in other_bboxes:
        max_overlap = max(max_overlap, _intersection_over_self(bbox, ob))

    if keypoints:
        head_pts = _visible_kps(keypoints, _HEAD_KPS, keypoint_conf)
        shoulder_pts = _visible_kps(keypoints, _SHOULDER_KPS, keypoint_conf)
        hip_pts = _visible_kps(keypoints, _HIP_KPS, keypoint_conf)
        knee_pts = _visible_kps(keypoints, _KNEE_KPS, keypoint_conf)
        ankle_pts = _visible_kps(keypoints, _ANKLE_KPS, keypoint_conf)

        has_head = len(head_pts) >= 1
        has_torso = len(shoulder_pts) >= 1 and len(hip_pts) >= 1
        has_legs_feet = len(knee_pts) >= 1 and len(ankle_pts) >= 1

        span_ratio = 0.0
        if has_head and has_legs_feet:
            top_y = min(p[1] for p in head_pts)
            bot_y = max(p[1] for p in ankle_pts)
            span_ratio = max(0.0, (bot_y - top_y) / max(1.0, bh))

        occluded = max_overlap >= thresholds.occlusion_iou_threshold and not (
            has_head and has_torso and has_legs_feet
        )
        if max_overlap >= 0.72:
            occluded = True

        if "top" in clipped or "bottom" in clipped:
            return BodyVisibilityResult(
                is_full_body=False,
                has_head=has_head,
                has_torso=has_torso,
                has_legs_feet=has_legs_feet,
                clipped_edges=clipped,
                occluded=occluded,
                body_span_ratio=span_ratio,
                reason=f"frame_edge_clipped:{','.join(clipped)}",
            )

        if occluded:
            return BodyVisibilityResult(
                is_full_body=False,
                has_head=has_head,
                has_torso=has_torso,
                has_legs_feet=has_legs_feet,
                clipped_edges=clipped,
                occluded=True,
                body_span_ratio=span_ratio,
                reason="occluded_by_overlap",
            )

        if not (has_head and has_torso and has_legs_feet):
            missing = []
            if not has_head:
                missing.append("head")
            if not has_torso:
                missing.append("torso")
            if not has_legs_feet:
                missing.append("legs_feet")
            return BodyVisibilityResult(
                is_full_body=False,
                has_head=has_head,
                has_torso=has_torso,
                has_legs_feet=has_legs_feet,
                clipped_edges=clipped,
                occluded=False,
                body_span_ratio=span_ratio,
                reason=f"partial_body_missing:{','.join(missing)}",
            )

        if span_ratio < thresholds.min_body_span_ratio:
            return BodyVisibilityResult(
                is_full_body=False,
                has_head=has_head,
                has_torso=has_torso,
                has_legs_feet=has_legs_feet,
                clipped_edges=clipped,
                occluded=False,
                body_span_ratio=span_ratio,
                reason=f"insufficient_body_span:{span_ratio:.2f}",
            )

        return BodyVisibilityResult(
            is_full_body=True,
            has_head=True,
            has_torso=True,
            has_legs_feet=True,
            clipped_edges=clipped,
            occluded=False,
            body_span_ratio=span_ratio,
            reason="full_body_pose_verified",
        )

    # No pose keypoints present
    if require_pose:
        return BodyVisibilityResult(
            is_full_body=False,
            has_head=False,
            has_torso=False,
            has_legs_feet=False,
            clipped_edges=clipped,
            occluded=max_overlap >= thresholds.occlusion_iou_threshold,
            body_span_ratio=0.0,
            reason="missing_pose_keypoints",
        )

    # Geometric fallback only when pose validation explicitly disabled
    aspect = bh / max(1.0, bw)
    geom_ok = ("top" not in clipped and "bottom" not in clipped) and aspect >= 1.35 and max_overlap < 0.6
    return BodyVisibilityResult(
        is_full_body=geom_ok,
        has_head=geom_ok,
        has_torso=geom_ok,
        has_legs_feet=geom_ok,
        clipped_edges=clipped,
        occluded=max_overlap >= 0.6,
        body_span_ratio=1.0 if geom_ok else 0.0,
        reason="bbox_aspect_verified" if geom_ok else "bbox_partial_or_clipped",
    )


def _body_anchors(
    bbox: tuple[float, float, float, float],
    keypoints: list[tuple[float, float, float]] | None,
    kp_conf: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (head_pt, hip_pt, foot_pt) using keypoints where available, falling back to bbox anchors."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) * 0.5
    bh = y2 - y1

    head_kps = _visible_kps(keypoints, _HEAD_KPS, kp_conf)
    if head_kps:
        head_pt = (
            sum(p[0] for p in head_kps) / len(head_kps),
            sum(p[1] for p in head_kps) / len(head_kps),
        )
    else:
        head_pt = (cx, y1 + 0.10 * bh)

    hip_kps = _visible_kps(keypoints, _HIP_KPS, kp_conf)
    if hip_kps:
        hip_pt = (
            sum(p[0] for p in hip_kps) / len(hip_kps),
            sum(p[1] for p in hip_kps) / len(hip_kps),
        )
    else:
        hip_pt = (cx, y1 + 0.52 * bh)

    ankle_kps = _visible_kps(keypoints, _ANKLE_KPS, kp_conf)
    if ankle_kps:
        foot_pt = (
            sum(p[0] for p in ankle_kps) / len(ankle_kps),
            sum(p[1] for p in ankle_kps) / len(ankle_kps),
        )
    else:
        foot_pt = (cx, y2)

    return head_pt, hip_pt, foot_pt


@dataclass
class _TrackCrossingContext:
    track_id: int
    state: CrossingState = CrossingState.IDLE
    intended_direction: CrossingDirection = CrossingDirection.UNKNOWN
    last_outside_s: float | None = None
    entry_origin_s: float | None = None
    last_s: float | None = None
    consecutive_full_inside: int = 0
    consecutive_outside_clear: int = 0
    full_body_verified: bool = False
    last_partial_reason: str = ""
    best_confidence: float = 0.0
    last_seen_mono: float = field(default_factory=time.monotonic)
    cooldown_until: float = 0.0
    inside_frames_count: int = 0


class FullBodyCrossingValidator:
    """State-machine crossing validator enforcing full head-to-feet traversal across a fixed polygon."""

    def __init__(
        self,
        camera_id: int,
        camera_role: CameraRole,
        thresholds: CrossingThresholds | None = None,
        keypoint_confidence: float = 0.30,
        require_pose: bool = True,
    ) -> None:
        self.camera_id = camera_id
        self.camera_role = camera_role
        self.thresholds = thresholds or CrossingThresholds()
        self.keypoint_confidence = keypoint_confidence
        self.require_pose = require_pose
        self._contexts: dict[int, _TrackCrossingContext] = {}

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
        self._contexts.clear()

    def get_active_track_states(self) -> dict[int, CrossingState]:
        return {tid: ctx.state for tid, ctx in self._contexts.items()}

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
        """Evaluate all tracked persons against the fixed polygon and return confirmed/uncertain crossings."""
        now_dt = now_dt or datetime.utcnow()
        now_m = now_mono if now_mono is not None else time.monotonic()

        # Cleanup stale tracks not seen for 15 seconds
        stale_ids = [tid for tid, ctx in self._contexts.items() if now_m - ctx.last_seen_mono > 15.0]
        for tid in stale_ids:
            del self._contexts[tid]

        has_polygon = len(roi.points) >= 3
        poly_pts = [(p.x * frame_width, p.y * frame_height) for p in roi.points] if has_polygon else []
        poly_np = (
            np.array([[[int(round(x)), int(round(y))]] for x, y in poly_pts], dtype=np.int32)
            if has_polygon
            else np.zeros((0, 1, 2), dtype=np.int32)
        )

        if has_polygon:
            cx_poly = sum(p[0] for p in poly_pts) / len(poly_pts)
            cy_poly = sum(p[1] for p in poly_pts) / len(poly_pts)
            ux, uy = normalize_direction(roi.entry_direction_dx, roi.entry_direction_dy)
            projs = [(px - cx_poly) * ux + (py - cy_poly) * uy for px, py in poly_pts]
            poly_span = max(20.0, max(projs) - min(projs))
            approach_margin_px = max(25.0, max(frame_width, frame_height) * self.thresholds.approach_margin_ratio)
        else:
            cx_poly, cy_poly, ux, uy, poly_span, approach_margin_px = 0.0, 0.0, 0.0, 1.0, 50.0, 40.0

        all_bboxes = [p.bbox for p in tracked_persons]
        events: list[CrossingResult] = []

        for idx, person in enumerate(tracked_persons):
            other_bboxes = [b for j, b in enumerate(all_bboxes) if j != idx]
            vis = validate_body_visibility(
                bbox=person.bbox,
                keypoints=person.keypoints,
                other_bboxes=other_bboxes,
                frame_width=frame_width,
                frame_height=frame_height,
                thresholds=self.thresholds,
                keypoint_conf=self.keypoint_confidence,
                require_pose=self.require_pose,
            )
            person.visibility = vis
            head_pt, hip_pt, foot_pt = _body_anchors(person.bbox, person.keypoints, self.keypoint_confidence)
            person.head_point = head_pt
            person.foot_point = foot_pt
            person.center_point = ((person.bbox[0] + person.bbox[2]) * 0.5, (person.bbox[1] + person.bbox[3]) * 0.5)

            ctx = self._contexts.get(person.track_id)
            if ctx is None:
                ctx = _TrackCrossingContext(track_id=person.track_id)
                self._contexts[person.track_id] = ctx
            ctx.last_seen_mono = now_m

            if not has_polygon:
                person.crossing_state = CrossingState.IDLE
                continue

            overlap_ratio = bbox_polygon_overlap_ratio(person.bbox, poly_pts)
            person.inside_polygon_ratio = overlap_ratio

            head_in = point_in_polygon(head_pt, poly_np)
            hip_in = point_in_polygon(hip_pt, poly_np)
            foot_in = point_in_polygon(foot_pt, poly_np)
            center_in = point_in_polygon(person.center_point, poly_np)

            # Check if ANY portion of person overlaps polygon
            any_part_inside = overlap_ratio > 0.02 or head_in or hip_in or foot_in or center_in

            # Strict FULL BODY inside check: full body visible + head, torso/hip, feet all inside + bbox overlap threshold
            full_body_inside = (
                vis.is_full_body
                and head_in
                and hip_in
                and foot_in
                and overlap_ratio >= self.thresholds.min_inside_area_ratio
            )

            # Signed projection along entry direction vector u from polygon centroid
            s_val = (person.center_point[0] - cx_poly) * ux + (person.center_point[1] - cy_poly) * uy
            dist_px = signed_distance_to_polygon(person.center_point, poly_np)

            # Cooldown after an event to avoid duplicate triggering on boundary jitter
            if now_m < ctx.cooldown_until:
                if not any_part_inside:
                    ctx.last_outside_s = s_val
                ctx.last_s = s_val
                person.crossing_state = ctx.state
                person.crossing_direction = ctx.intended_direction
                continue

            if ctx.state in (CrossingState.EVENT_REGISTERED, CrossingState.EXIT_EVENT_REGISTERED, CrossingState.UNCERTAIN):
                if not any_part_inside:
                    ctx.state = CrossingState.IDLE
                    ctx.intended_direction = CrossingDirection.UNKNOWN

            # --- STATE MACHINE ---
            if ctx.state in (CrossingState.IDLE, CrossingState.APPROACHING, CrossingState.EXIT_APPROACHING):
                if any_part_inside:
                    # Transition to ENTERING_POLYGON
                    origin_s = ctx.last_outside_s if ctx.last_outside_s is not None else s_val
                    ctx.entry_origin_s = origin_s
                    if origin_s <= 0.0:
                        ctx.intended_direction = CrossingDirection.TOWARDS_VAULT
                        ctx.state = CrossingState.ENTERING_POLYGON
                    else:
                        ctx.intended_direction = CrossingDirection.AWAY_FROM_VAULT
                        ctx.state = CrossingState.EXIT_ENTERING_POLYGON
                    ctx.consecutive_full_inside = 0
                    ctx.consecutive_outside_clear = 0
                    ctx.full_body_verified = False
                    ctx.inside_frames_count = 1
                    ctx.best_confidence = person.confidence
                    ctx.last_partial_reason = "" if vis.is_full_body else vis.reason

                    if full_body_inside:
                        ctx.consecutive_full_inside = 1
                        if ctx.consecutive_full_inside >= self.thresholds.min_inside_frames:
                            ctx.full_body_verified = True
                            ctx.state = (
                                CrossingState.FULL_BODY_INSIDE
                                if ctx.intended_direction == CrossingDirection.TOWARDS_VAULT
                                else CrossingState.EXIT_FULL_BODY_INSIDE
                            )
                else:
                    ctx.last_outside_s = s_val
                    # Detect approaching movement towards polygon
                    if dist_px <= approach_margin_px:
                        moving_towards_poly = (
                            ctx.last_s is not None
                            and (
                                (s_val < 0 and s_val > ctx.last_s + 0.5)
                                or (s_val > 0 and s_val < ctx.last_s - 0.5)
                            )
                        )
                        if s_val <= 0 and (moving_towards_poly or ctx.state == CrossingState.APPROACHING):
                            ctx.state = CrossingState.APPROACHING
                            ctx.intended_direction = CrossingDirection.TOWARDS_VAULT
                        elif s_val > 0 and (moving_towards_poly or ctx.state == CrossingState.EXIT_APPROACHING):
                            ctx.state = CrossingState.EXIT_APPROACHING
                            ctx.intended_direction = CrossingDirection.AWAY_FROM_VAULT
                        elif dist_px > approach_margin_px * 0.9:
                            ctx.state = CrossingState.IDLE
                            ctx.intended_direction = CrossingDirection.UNKNOWN
                    else:
                        ctx.state = CrossingState.IDLE
                        ctx.intended_direction = CrossingDirection.UNKNOWN

            elif ctx.state in (
                CrossingState.ENTERING_POLYGON,
                CrossingState.EXIT_ENTERING_POLYGON,
                CrossingState.FULL_BODY_INSIDE,
                CrossingState.EXIT_FULL_BODY_INSIDE,
            ):
                if any_part_inside:
                    ctx.inside_frames_count += 1
                    ctx.consecutive_outside_clear = 0
                    ctx.best_confidence = max(ctx.best_confidence, person.confidence)
                    if not vis.is_full_body:
                        ctx.last_partial_reason = vis.reason
                    if full_body_inside:
                        ctx.consecutive_full_inside += 1
                        if ctx.consecutive_full_inside >= self.thresholds.min_inside_frames:
                            ctx.full_body_verified = True
                            ctx.state = (
                                CrossingState.FULL_BODY_INSIDE
                                if ctx.intended_direction == CrossingDirection.TOWARDS_VAULT
                                else CrossingState.EXIT_FULL_BODY_INSIDE
                            )
                    else:
                        # Reset consecutive count if partial/occluded while inside
                        ctx.consecutive_full_inside = 0
                else:
                    # Person has stepped outside the polygon — verify clearance over consecutive frames
                    ctx.consecutive_outside_clear += 1
                    origin_s = ctx.entry_origin_s if ctx.entry_origin_s is not None else 0.0
                    min_travel = max(15.0, poly_span * 0.30)

                    crossed_to_dest = (
                        (ctx.intended_direction == CrossingDirection.TOWARDS_VAULT and s_val > 0.0 and (s_val - origin_s) >= min_travel)
                        or (ctx.intended_direction == CrossingDirection.AWAY_FROM_VAULT and s_val < 0.0 and (origin_s - s_val) >= min_travel)
                    )
                    returned_to_same_side = (
                        (ctx.intended_direction == CrossingDirection.TOWARDS_VAULT and s_val <= 0.0)
                        or (ctx.intended_direction == CrossingDirection.AWAY_FROM_VAULT and s_val >= 0.0)
                    )

                    if returned_to_same_side and ctx.consecutive_outside_clear >= self.thresholds.min_exit_frames:
                        # Temporary overlap / turned back on same side -> NO event
                        ctx.state = CrossingState.IDLE
                        ctx.intended_direction = CrossingDirection.UNKNOWN
                        ctx.last_outside_s = s_val
                    elif crossed_to_dest and ctx.consecutive_outside_clear >= self.thresholds.min_exit_frames:
                        if ctx.full_body_verified:
                            # Confirmed Full-Body Crossing!
                            completed_state = (
                                CrossingState.CROSSING_COMPLETED
                                if ctx.intended_direction == CrossingDirection.TOWARDS_VAULT
                                else CrossingState.EXIT_CROSSING_COMPLETED
                            )
                            registered_state = (
                                CrossingState.EVENT_REGISTERED
                                if ctx.intended_direction == CrossingDirection.TOWARDS_VAULT
                                else CrossingState.EXIT_EVENT_REGISTERED
                            )
                            ev_type = self._map_event_type(ctx.intended_direction)
                            ctx.state = registered_state
                            ctx.cooldown_until = now_m + self.thresholds.crossing_cooldown_sec
                            ctx.last_outside_s = s_val
                            events.append(
                                CrossingResult(
                                    camera_id=self.camera_id,
                                    track_id=person.track_id,
                                    event_type=ev_type,
                                    event_status=EventStatus.CONFIRMED,
                                    direction=ctx.intended_direction,
                                    confidence=ctx.best_confidence,
                                    full_body_validated=True,
                                    validation_reason=f"{completed_state.value}:full_body_verified",
                                    state=registered_state,
                                    timestamp=now_dt,
                                    bbox=person.bbox,
                                    keypoints=person.keypoints,
                                    frame_snapshot=raw_frame.copy() if raw_frame is not None else None,
                                )
                            )
                        else:
                            # Crossed across polygon WITHOUT full-body verification -> UNCERTAIN event (no snapshot, no confirmed occupancy change)
                            ctx.state = CrossingState.UNCERTAIN
                            ctx.cooldown_until = now_m + self.thresholds.crossing_cooldown_sec
                            ctx.last_outside_s = s_val
                            reason = ctx.last_partial_reason or "incomplete_body_crossing"
                            events.append(
                                CrossingResult(
                                    camera_id=self.camera_id,
                                    track_id=person.track_id,
                                    event_type=EventType.UNCERTAIN_CROSSING,
                                    event_status=EventStatus.UNCERTAIN,
                                    direction=ctx.intended_direction,
                                    confidence=ctx.best_confidence,
                                    full_body_validated=False,
                                    validation_reason=reason,
                                    state=CrossingState.UNCERTAIN,
                                    timestamp=now_dt,
                                    bbox=person.bbox,
                                    keypoints=person.keypoints,
                                    frame_snapshot=None,
                                )
                            )

            ctx.last_s = s_val
            person.crossing_state = ctx.state
            person.crossing_direction = ctx.intended_direction

        return tracked_persons, events

    def _map_event_type(self, direction: CrossingDirection) -> EventType:
        if self.camera_role == CameraRole.OUTSIDE_ROOM:
            return EventType.ENTRY_ATTEMPT if direction == CrossingDirection.TOWARDS_VAULT else EventType.OUTSIDE_EXIT
        return EventType.VAULT_ENTRY if direction == CrossingDirection.TOWARDS_VAULT else EventType.VAULT_EXIT
