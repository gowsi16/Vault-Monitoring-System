"""Module 3: Human Detection Engine — pre-trained YOLO human detection + YOLO-Pose keypoints."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from vault_monitor.config import AIConfig, detect_compute_device
from vault_monitor.models.schemas import PersonDetection

logger = logging.getLogger(__name__)


class DetectorProtocol(Protocol):
    def detect(self, frame: np.ndarray) -> list[PersonDetection]: ...


def _bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class HumanDetectionEngine:
    """RF-DETR person detector with the legacy YOLO path retained as a safe fallback."""

    def __init__(self, ai_config: AIConfig, models_dir: Path) -> None:
        self.config = ai_config
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self.inference = threading.local()
        self._det_model: Any = None
        self._backend: str = ""
        self._pose_model: Any = None
        self._active_device: str = detect_compute_device(ai_config.device)
        self._loaded: bool = False
        self._load_error: str = ""
        self._same_pose_model: bool = False

    @property
    def active_model(self) -> str:
        if not self._loaded:
            return "Waiting for model"
        if self._backend == "rf_detr":
            return type(self._det_model).__name__
        return self.config.detection_model

    @property
    def active_device(self) -> str:
        return self._active_device

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def load_error(self) -> str:
        return self._load_error

    def _resolve_model_path(self, model_name: str) -> str:
        p = Path(model_name)
        if p.is_file():
            return str(p)
        local_candidate = self.models_dir / p.name
        if local_candidate.is_file():
            return str(local_candidate)
        return model_name

    def load_models(self, force: bool = False) -> bool:
        with self._lock:
            if self._loaded and not force:
                return True
            try:
                self._active_device = detect_compute_device(self.config.device)
                if self._active_device == "cpu":
                    try:
                        import torch

                        torch.set_num_threads(max(2, min(6, (os.cpu_count() or 4) // 2)))
                    except Exception:
                        pass
                # RF-DETR's COCO checkpoints are downloaded/cached by the package.
                # Keep construction lazy so installations without rfdetr still start.
                if str(getattr(self.config, "detector_backend", "rf_detr")).lower() in {"rf_detr", "rfdetr"}:
                    try:
                        # The default ~/.cache location is not writable in some
                        # managed Windows deployments. Keep pretrained weights
                        # inside the application's existing models directory.
                        os.environ.setdefault("RF_HOME", str(self.models_dir / "rf_detr"))
                        import rfdetr
                        constructors = {
                                "nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
                                "large": "RFDETRLarge", "2xlarge": "RFDETR2XLarge",
                        }
                        size = str(getattr(self.config, "rf_detr_model_size", "nano")).lower()
                        ctor = getattr(rfdetr, constructors[size])
                        self._det_model = ctor(device=self._active_device)
                        self._backend = "rf_detr"
                        self._pose_model = None
                        self._same_pose_model = False
                        self._loaded = True
                        self._load_error = ""
                        logger.info("Loaded RF-DETR %s on device=%s", size, self._active_device)
                        return True
                    except Exception as exc:
                        logger.warning("RF-DETR unavailable; falling back to YOLO: %s", exc)
                        self._load_error = f"RF-DETR: {exc}"

                from ultralytics import YOLO
                det_path = self._resolve_model_path(self.config.detection_model)
                pose_path = self._resolve_model_path(self.config.pose_model)

                # If configured detection model is already a pose model, use single-pass inference
                self._same_pose_model = (
                    "-pose" in Path(det_path).name.lower()
                    or det_path == pose_path
                )

                self._det_model = YOLO(det_path)
                self._backend = "yolo"
                if self.config.use_pose_for_full_body:
                    if self._same_pose_model:
                        self._pose_model = self._det_model
                    else:
                        self._pose_model = YOLO(pose_path)
                else:
                    self._pose_model = None

                self._loaded = True
                self._load_error = ""
                logger.info(
                    "Loaded YOLO models det=%s pose=%s on device=%s",
                    det_path,
                    pose_path if self._pose_model else "disabled",
                    self._active_device,
                )
                return True
            except Exception as exc:
                self._loaded = False
                self._det_model = None
                self._pose_model = None
                self._load_error = str(exc)
                logger.warning("Failed to load YOLO models: %s", exc)
                return False

    def reload_config(self, new_config: AIConfig) -> bool:
        with self._lock:
            changed = (
                new_config.detection_model != self.config.detection_model
                or new_config.pose_model != self.config.pose_model
                or new_config.device != self.config.device
                or new_config.use_pose_for_full_body != self.config.use_pose_for_full_body
                or getattr(new_config, "detector_backend", "rf_detr") != getattr(self.config, "detector_backend", "rf_detr")
                or getattr(new_config, "rf_detr_model_size", "nano") != getattr(self.config, "rf_detr_model_size", "nano")
            )
            self.config = new_config
            if changed:
                self._loaded = False
        if changed:
            return self.load_models(force=True)
        return self._loaded

    def detect(self, frame: np.ndarray, *, tracking: bool = False) -> list[PersonDetection]:
        """Detect humans (COCO class 0 only) and optionally attach 17 pose keypoints."""
        if frame is None or frame.size == 0:
            return []
        self.inference.error = None
        if not self._loaded and not self.load_models():
            self.inference.error = self._load_error or "Model unavailable"
            return []

        with self._lock:
            det_model = self._det_model
            pose_model = self._pose_model
            same_model = self._same_pose_model
            device = self._active_device
            conf = float(self.config.detection_confidence)
            if tracking:
                # ByteTrack uses weak boxes only to continue an established track.
                conf = min(conf, .15)
            imgsz = int(self.config.imgsz)

        if det_model is None:
            return []

        if self._backend == "rf_detr":
            try:
                with self._predict_lock:
                    # OpenCV supplies BGR frames; RF-DETR's public API expects RGB.
                    result = det_model.predict(frame[:, :, ::-1].copy(), threshold=conf)
                boxes = np.asarray(getattr(result, "xyxy", []))
                scores = np.asarray(getattr(result, "confidence", []))
                classes = np.asarray(getattr(result, "class_id", []))
                detections = []
                for box, score, cls_id in zip(boxes, scores, classes):
                    # Pretrained RF-DETR uses COCO category 1. ByteTrack expects 0.
                    if int(cls_id) != 1 or float(score) < conf or len(box) < 4:
                        continue
                    detections.append(PersonDetection(
                        bbox=tuple(float(v) for v in box[:4]), confidence=float(score), class_id=0
                    ))
                return detections
            except Exception as exc:
                self.inference.error = str(exc)
                logger.exception("RF-DETR inference failed: %s", exc)
                return []

        try:
            with self._predict_lock:
                det_results = det_model.predict(
                    source=frame,
                    classes=[0],  # Humans only
                    conf=conf,
                    imgsz=imgsz,
                    device=device,
                    verbose=False,
                )
        except Exception as exc:
            # Fallback to CPU automatically if CUDA runtime fails
            if device != "cpu":
                logger.warning("Inference on %s failed (%s); falling back to CPU", device, exc)
                with self._lock:
                    self._active_device = "cpu"
                with self._predict_lock:
                    det_results = det_model.predict(
                        source=frame,
                        classes=[0],
                        conf=conf,
                        imgsz=imgsz,
                        device="cpu",
                        verbose=False,
                    )
            else:
                self.inference.error = str(exc)
                logger.exception("Detection inference failed")
                return []

        if not det_results:
            return []

        r0 = det_results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return []

        xyxy_arr = r0.boxes.xyxy.cpu().numpy()
        conf_arr = r0.boxes.conf.cpu().numpy()
        cls_arr = r0.boxes.cls.cpu().numpy() if r0.boxes.cls is not None else np.zeros(len(xyxy_arr))

        # Single-pass pose output available directly on r0.keypoints
        if same_model and getattr(r0, "keypoints", None) is not None and r0.keypoints is not None:
            kp_data = r0.keypoints.data.cpu().numpy()  # (N, 17, 3)
            detections: list[PersonDetection] = []
            for idx, (box, score, cls_id) in enumerate(zip(xyxy_arr, conf_arr, cls_arr)):
                if int(cls_id) != 0:
                    continue
                kps = [(float(k[0]), float(k[1]), float(k[2])) for k in kp_data[idx]] if idx < len(kp_data) else None
                detections.append(
                    PersonDetection(
                        bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        confidence=float(score),
                        class_id=0,
                        keypoints=kps,
                    )
                )
            return detections

        # Separate detection + pose model: match pose skeletons to person detections by IoU
        pose_candidates: list[tuple[tuple[float, float, float, float], list[tuple[float, float, float]]]] = []
        if pose_model is not None:
            try:
                with self._predict_lock:
                    pose_res = pose_model.predict(
                        source=frame,
                        classes=[0],
                        conf=max(0.20, conf * 0.8),
                        imgsz=imgsz,
                        device=self._active_device,
                        verbose=False,
                    )
                if pose_res and pose_res[0].boxes is not None and pose_res[0].keypoints is not None:
                    p_boxes = pose_res[0].boxes.xyxy.cpu().numpy()
                    p_kps = pose_res[0].keypoints.data.cpu().numpy()
                    for pb, pk in zip(p_boxes, p_kps):
                        pose_candidates.append(
                            (
                                (float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3])),
                                [(float(k[0]), float(k[1]), float(k[2])) for k in pk],
                            )
                        )
            except Exception:
                logger.exception("Pose estimation pass failed")

        detections = []
        for box, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            if int(cls_id) != 0:
                continue
            b_tuple = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            best_kps = None
            best_iou = 0.35
            for p_box, p_kps in pose_candidates:
                iou = _bbox_iou(b_tuple, p_box)
                if iou > best_iou:
                    best_iou = iou
                    best_kps = p_kps
            detections.append(
                PersonDetection(
                    bbox=b_tuple,
                    confidence=float(score),
                    class_id=0,
                    keypoints=best_kps,
                )
            )
        return detections
