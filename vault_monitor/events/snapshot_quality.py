"""Snapshot Quality Control — sharpness, full-body framing, and best-frame selection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import cv2
import numpy as np


@dataclass
class FrameCandidate:
    frame: np.ndarray
    bbox: tuple[float, float, float, float]
    confidence: float
    timestamp: datetime
    keypoints: list[tuple[float, float, float]] | None = None


@dataclass
class SnapshotQualityAssessment:
    sharpness: float
    is_blurry: bool
    is_synthetic_flat: bool
    is_full_body: bool
    quality_score: float
    warning: str


def evaluate_snapshot_quality(
    frame_bgr: np.ndarray | None,
    bbox: tuple[float, float, float, float],
    confidence: float = 1.0,
    min_blur_variance: float = 25.0,
    keypoints: list[tuple[float, float, float]] | None = None,
) -> SnapshotQualityAssessment:
    """Assess blur, clipping, and full-body suitability for a person crop."""
    if frame_bgr is None or frame_bgr.size == 0:
        return SnapshotQualityAssessment(0.0, True, False, False, 0.0, "Empty camera frame")

    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0]))))
    y1 = max(0, min(h - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox[3]))))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return SnapshotQualityAssessment(0.0, True, False, False, 0.0, "Empty person crop")

    crop_std = float(crop.std())
    is_flat = crop_std < 1.5
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if not is_flat else 0.0
    is_blurry = (not is_flat) and (sharpness < float(min_blur_variance))

    height_ratio = (y2 - y1) / float(max(1, h))
    width_ratio = (x2 - x1) / float(max(1, w))
    edge_margin_y = max(4.0, 0.015 * h)
    edge_margin_x = max(4.0, 0.015 * w)
    clipped = (
        bbox[1] <= edge_margin_y and bbox[3] >= h - edge_margin_y
    ) or (height_ratio < 0.14)
    has_pose_span = True
    if keypoints and len(keypoints) >= 17:
        head_ok = any(keypoints[i][2] >= 0.25 for i in (0, 1, 2, 3, 4))
        ankles_ok = any(keypoints[i][2] >= 0.25 for i in (15, 16))
        has_pose_span = head_ok and ankles_ok

    is_full_body = (not clipped) and height_ratio >= 0.14 and has_pose_span

    sharp_norm = min(1.0, sharpness / max(1.0, min_blur_variance * 4.0)) if not is_flat else 0.35
    size_norm = min(1.0, height_ratio / 0.45)
    body_bonus = 1.0 if is_full_body else 0.45
    edge_pen = 0.85 if (bbox[0] <= edge_margin_x or bbox[2] >= w - edge_margin_x) else 1.0

    quality = (0.45 * sharp_norm + 0.30 * size_norm + 0.15 * float(confidence) + 0.10 * body_bonus) * edge_pen
    if is_blurry:
        quality *= 0.55

    warnings: list[str] = []
    if is_blurry:
        warnings.append(f"Motion blur (sharpness {sharpness:.1f} < {min_blur_variance:.1f})")
    if not is_full_body:
        warnings.append("Partial/clipped body framing")

    return SnapshotQualityAssessment(
        sharpness=round(sharpness, 2),
        is_blurry=is_blurry,
        is_synthetic_flat=is_flat,
        is_full_body=is_full_body,
        quality_score=round(min(1.0, max(0.0, quality)), 4),
        warning="; ".join(warnings),
    )


def select_best_frame_candidate(
    candidates: list[FrameCandidate],
    min_blur_variance: float = 25.0,
) -> tuple[FrameCandidate | None, SnapshotQualityAssessment | None]:
    """Return the sharpest, best-framed non-blurry candidate frame available."""
    best_cand: FrameCandidate | None = None
    best_eval: SnapshotQualityAssessment | None = None
    for cand in candidates:
        q = evaluate_snapshot_quality(
            cand.frame,
            cand.bbox,
            confidence=cand.confidence,
            min_blur_variance=min_blur_variance,
            keypoints=cand.keypoints,
        )
        if best_eval is None or q.quality_score > best_eval.quality_score:
            best_cand = cand
            best_eval = q
    return best_cand, best_eval
