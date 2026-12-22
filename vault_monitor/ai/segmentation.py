"""Pre-trained YOLO person segmentation for isolating body crops cleanly for Re-ID & appearance extraction."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from vault_monitor.config import detect_compute_device

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:
    """Output of isolating a detected person from a full camera frame."""

    segmented: bool
    status: str  # "SEGMENTED" | "BBOX_FALLBACK"
    bbox: tuple[float, float, float, float]
    mask_full: np.ndarray | None  # HxW uint8 (0 / 255)
    mask_crop: np.ndarray | None  # ch x cw uint8 (0 / 255)
    isolated_crop_bgr: np.ndarray  # ch x cw x 3 BGR (background masked out when segmented)
    isolated_rgba: np.ndarray | None  # ch x cw x 4 BGRA with alpha mask
    raw_crop_bgr: np.ndarray  # ch x cw x 3 unmasked person crop
    foreground_ratio: float = 0.0


class SegmenterProtocol(Protocol):
    def segment_person(
        self,
        frame_bgr: np.ndarray,
        target_bbox: tuple[float, float, float, float],
    ) -> SegmentationResult: ...


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, ua + ub - inter)


def build_isolated_from_mask(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    mask_full: np.ndarray | None,
) -> SegmentationResult:
    """Slice raw crop and apply optional binary foreground mask to isolate the person cleanly."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0]))))
    y1 = max(0, min(h - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox[3]))))
    raw_crop = frame_bgr[y1:y2, x1:x2].copy()

    if mask_full is None or mask_full.shape[:2] != (h, w):
        return SegmentationResult(
            segmented=False,
            status="BBOX_FALLBACK",
            bbox=(float(x1), float(y1), float(x2), float(y2)),
            mask_full=None,
            mask_crop=None,
            isolated_crop_bgr=raw_crop,
            isolated_rgba=None,
            raw_crop_bgr=raw_crop,
            foreground_ratio=1.0,
        )

    mask_crop = ((mask_full[y1:y2, x1:x2] > 127).astype(np.uint8) * 255)
    fg_pixels = int(np.count_nonzero(mask_crop))
    total_pixels = max(1, mask_crop.size)
    fg_ratio = fg_pixels / float(total_pixels)
    if fg_ratio < 0.05:
        return SegmentationResult(
            segmented=False,
            status="BBOX_FALLBACK",
            bbox=(float(x1), float(y1), float(x2), float(y2)),
            mask_full=None,
            mask_crop=None,
            isolated_crop_bgr=raw_crop,
            isolated_rgba=None,
            raw_crop_bgr=raw_crop,
            foreground_ratio=fg_ratio,
        )

    fg_bool = mask_crop > 0
    isolated_bgr = np.zeros_like(raw_crop)
    isolated_bgr[fg_bool] = raw_crop[fg_bool]
    isolated_rgba = np.dstack([isolated_bgr, mask_crop])
    return SegmentationResult(
        segmented=True,
        status="SEGMENTED",
        bbox=(float(x1), float(y1), float(x2), float(y2)),
        mask_full=(mask_full > 127).astype(np.uint8) * 255,
        mask_crop=mask_crop,
        isolated_crop_bgr=isolated_bgr,
        isolated_rgba=isolated_rgba,
        raw_crop_bgr=raw_crop,
        foreground_ratio=round(fg_ratio, 3),
    )


class PersonSegmentationEngine:
    """Lazy-loaded local YOLO segmentation engine used on confirmed entry/exit frames."""

    def __init__(self, seg_model: str = "yolo11n-seg.pt", models_dir: Path | None = None, device: str = "auto") -> None:
        self.seg_model_name = seg_model
        self.models_dir = models_dir
        self.device_pref = device
        self._lock = threading.Lock()
        self._model: Any = None
        self._attempted_load = False
        self._active_device = detect_compute_device(device)

    def _resolve_model_path(self) -> str:
        p = Path(self.seg_model_name)
        if p.is_file():
            return str(p)
        if self.models_dir is not None:
            candidate = self.models_dir / p.name
            if candidate.is_file():
                return str(candidate)
        return self.seg_model_name

    def _ensure_loaded(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
            if self._attempted_load:
                return False
            self._attempted_load = True
            model_path = self._resolve_model_path()
            if not Path(model_path).is_file():
                logger.warning("YOLO segmentation weights not found at %s; using bbox fallback.", model_path)
                return False
            try:
                from ultralytics import YOLO

                self._active_device = detect_compute_device(self.device_pref)
                self._model = YOLO(model_path)
                logger.info("Loaded YOLO segmentation model %s on %s", model_path, self._active_device)
                return True
            except Exception as exc:
                logger.warning("Failed to load YOLO segmentation model %s: %s", model_path, exc)
                return False

    def segment_person(
        self,
        frame_bgr: np.ndarray,
        target_bbox: tuple[float, float, float, float],
        conf: float = 0.25,
        *,
        native_masks: bool = False,
    ) -> SegmentationResult:
        """Segment the target person matching target_bbox; falls back safely to bbox crop if unavailable."""
        if frame_bgr is None or frame_bgr.size == 0:
            empty = np.zeros((1, 1, 3), dtype=np.uint8)
            return SegmentationResult(False, "BBOX_FALLBACK", target_bbox, None, None, empty, None, empty, 0.0)

        h, w = frame_bgr.shape[:2]
        if not self._ensure_loaded():
            return build_isolated_from_mask(frame_bgr, target_bbox, None)

        try:
            # The shared Ultralytics predictor changes its mask and input settings per call.
            with self._lock:
                model = self._model
                dev = self._active_device
                if model is None:
                    return build_isolated_from_mask(frame_bgr, target_bbox, None)
                results = model.predict(
                    source=frame_bgr,
                    classes=[0],
                    conf=conf,
                    imgsz=640,
                    device=dev,
                    retina_masks=native_masks,
                    verbose=False,
                )
        except Exception as exc:
            logger.warning("YOLO segmentation inference failed: %s", exc)
            return build_isolated_from_mask(frame_bgr, target_bbox, None)

        if not results:
            return build_isolated_from_mask(frame_bgr, target_bbox, None)

        r0 = results[0]
        if r0.boxes is None or r0.masks is None or len(r0.boxes) == 0:
            return build_isolated_from_mask(frame_bgr, target_bbox, None)

        xyxy_arr = r0.boxes.xyxy.cpu().numpy()
        masks_data = r0.masks.data.cpu().numpy()  # (N, mh, mw)
        best_idx = -1
        best_iou = 0.20
        for idx, box in enumerate(xyxy_arr):
            iou = _box_iou(target_bbox, (float(box[0]), float(box[1]), float(box[2]), float(box[3])))
            if iou > best_iou and idx < len(masks_data):
                best_iou = iou
                best_idx = idx

        if best_idx < 0:
            return build_isolated_from_mask(frame_bgr, target_bbox, None)

        raw_mask = masks_data[best_idx]
        if raw_mask.shape[:2] != (h, w):
            resized = cv2.resize(raw_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            resized = raw_mask
        mask_full = (resized >= 0.5).astype(np.uint8) * 255
        return build_isolated_from_mask(frame_bgr, target_bbox, mask_full)


def verify_full_body_mask_crossed(
    seg: SegmentationResult | None,
    line_pt_a: tuple[float, float],
    line_pt_b: tuple[float, float],
    normal_xy: tuple[float, float],
    expect_positive: bool = True,
    min_fraction: float = 0.78,
) -> tuple[bool, float, str]:
    """Verify full visible human segmentation mask (head-to-feet) has crossed the boundary line.

    Returns (verified, crossed_fraction, reason). Falls back gracefully to True when segmentation
    weights are absent or unavailable so bbox/footpoint tracking remains operational.
    """
    if seg is None or not seg.segmented or seg.mask_crop is None or seg.mask_crop.size == 0:
        return True, 1.0, "mask_unavailable_fallback"

    mask = seg.mask_crop
    ch, cw = mask.shape[:2]
    ys, xs = np.nonzero(mask > 127)
    total = int(ys.size)
    if total < 25 or ch < 10 or cw < 6:
        return False, 0.0, "mask_too_small"

    # Require vertical upper + lower body presence to reject truncated partial-body blobs
    top_has = bool(np.any(mask[: max(2, int(0.35 * ch)), :] > 127))
    bot_has = bool(np.any(mask[int(0.65 * ch) :, :] > 127))
    if not (top_has and bot_has):
        return False, 0.0, "partial_vertical_mask"

    y_min = int(ys.min())
    y_max = int(ys.max())
    if (y_max - y_min + 1) < max(6, int(0.55 * ch)):
        return False, 0.0, "partial_vertical_span"

    ax, ay = line_pt_a
    nx, ny = normal_xy
    x1 = float(seg.bbox[0])
    y1 = float(seg.bbox[1])
    px = x1 + xs.astype(np.float32)
    py = y1 + ys.astype(np.float32)
    signed = (px - ax) * nx + (py - ay) * ny
    crossed_mask = (signed > 0.0) if expect_positive else (signed < 0.0)
    frac = int(np.count_nonzero(crossed_mask)) / float(total)

    foot_cut_y = y_min + 0.80 * float(max(1, y_max - y_min))
    foot_sel = ys >= foot_cut_y
    if int(np.count_nonzero(foot_sel)) >= 5:
        foot_frac = int(np.count_nonzero(crossed_mask & foot_sel)) / float(np.count_nonzero(foot_sel))
    else:
        foot_frac = frac

    dest_dy = ny if expect_positive else -ny
    if dest_dy > 0.35:
        if foot_frac >= float(min_fraction):
            return True, round(max(frac, foot_frac), 3), f"mask_feet_crossed:{foot_frac:.2f}"
        return False, round(foot_frac, 3), f"partial_mask_crossing:{foot_frac:.2f}"

    if frac >= float(min_fraction) and foot_frac >= 0.70:
        return True, round(frac, 3), f"mask_crossed:{frac:.2f}"
    return False, round(frac, 3), f"partial_mask_crossing:{frac:.2f}"


def verify_full_body_mask_in_polygon(
    seg: SegmentationResult | None,
    poly_pts: list[tuple[float, float]],
    min_fraction: float = 0.78,
) -> tuple[bool, float, str]:
    """Verify full visible human segmentation mask lies inside the target destination polygon."""
    if seg is None or not seg.segmented or seg.mask_crop is None or seg.mask_crop.size == 0:
        return True, 1.0, "mask_unavailable_fallback"
    if len(poly_pts) < 3:
        return True, 1.0, "polygon_unavailable_fallback"

    mask = seg.mask_crop
    ch, cw = mask.shape[:2]
    ys, xs = np.nonzero(mask > 127)
    total = int(ys.size)
    if total < 25 or ch < 10 or cw < 6:
        return False, 0.0, "mask_too_small"

    top_has = bool(np.any(mask[: max(2, int(0.35 * ch)), :] > 127))
    bot_has = bool(np.any(mask[int(0.65 * ch) :, :] > 127))
    if not (top_has and bot_has):
        return False, 0.0, "partial_vertical_mask"

    x1 = float(seg.bbox[0])
    y1 = float(seg.bbox[1])
    local_poly = np.asarray([(px - x1, py - y1) for px, py in poly_pts], dtype=np.int32)
    poly_mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [local_poly], 255)
    inside = int(np.count_nonzero((mask > 127) & (poly_mask > 0)))
    frac = inside / float(total)
    if frac >= float(min_fraction):
        return True, round(frac, 3), f"mask_in_polygon:{frac:.2f}"
    return False, round(frac, 3), f"partial_mask_in_polygon:{frac:.2f}"
