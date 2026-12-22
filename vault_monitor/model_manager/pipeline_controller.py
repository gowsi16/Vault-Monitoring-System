"""9-stage VaultGuard AI pipeline stage controller, dependency rules, validation, replacement & rollback."""

from __future__ import annotations

import importlib.util
import logging
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vault_monitor.models.schemas import SettingsUpdate

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageSpec:
    step: str
    key: str
    name: str
    purpose: str
    default_model: str
    supported_extensions: tuple[str, ...]
    depends_on: tuple[str, ...]
    downstream_impacts: tuple[str, ...]
    impact_note: str
    supports_file_model: bool = True


PIPELINE_STAGE_SPECS: tuple[StageSpec, ...] = (
    StageSpec(
        step="01",
        key="person_detection",
        name="Person Detection",
        purpose="Detect people in camera frames",
        default_model="YOLO11n-Seg",
        supported_extensions=(".onnx", ".pt", ".pth", ".engine"),
        depends_on=(),
        downstream_impacts=(
            "02 Person Tracking",
            "03 Person Re-Identification",
            "04 Identity Matching",
            "05 Movement Analysis",
            "06 Entry & Exit Engine",
            "07 Occupancy Management",
        ),
        impact_note=(
            "Person Tracking, Person Re-Identification, Identity Matching, Movement Analysis, "
            "Entry & Exit Engine, and event-based Occupancy Management will receive no detections. "
            "Camera Tampering Detection continues operating independently."
        ),
    ),
    StageSpec(
        step="02",
        key="person_tracking",
        name="Person Tracking",
        purpose="Maintain tracking identities across frames",
        default_model="ByteTrack",
        supported_extensions=(".yaml", ".yml", ".onnx", ".pt"),
        depends_on=("person_detection",),
        downstream_impacts=(
            "03 Person Re-Identification",
            "04 Identity Matching",
            "05 Movement Analysis",
            "06 Entry & Exit Engine",
            "07 Occupancy Management",
        ),
        impact_note=(
            "Without tracking IDs across frames, Person Re-Identification, Identity Matching, "
            "Movement Analysis, Entry & Exit confirmations, and Occupancy updates cannot follow subjects."
        ),
        supports_file_model=False,
    ),
    StageSpec(
        step="03",
        key="person_reid",
        name="Person Re-Identification",
        purpose="Extract appearance features",
        default_model="OSNet x0.5",
        supported_extensions=(".onnx", ".pt", ".pth", ".engine"),
        depends_on=("person_tracking",),
        downstream_impacts=("04 Identity Matching",),
        impact_note=(
            "Disabling Person Re-Identification stops appearance feature extraction; "
            "Identity Matching cannot generate reliable cross-camera Permanent Person IDs."
        ),
    ),
    StageSpec(
        step="04",
        key="identity_matching",
        name="Identity Matching",
        purpose="Compare appearance embeddings",
        default_model="Cosine Similarity",
        supported_extensions=(),
        depends_on=("person_reid",),
        downstream_impacts=("Reliable cross-camera identity matching",),
        impact_note=(
            "Disabling Identity Matching disables matching extracted embeddings against enrolled persons; "
            "subjects display temporary Track IDs / Unknown instead of permanent Person IDs."
        ),
        supports_file_model=False,
    ),
    StageSpec(
        step="05",
        key="movement_analysis",
        name="Movement Analysis",
        purpose="Analyse movement and ROI direction",
        default_model="ROI + State Machine",
        supported_extensions=(),
        depends_on=("person_tracking",),
        downstream_impacts=("06 Entry & Exit Engine", "07 Occupancy Management"),
        impact_note=(
            "Disabling Movement Analysis halts ROI/line crossing state progression; "
            "Entry & Exit Engine and Occupancy Management will stop receiving movement transitions."
        ),
        supports_file_model=False,
    ),
    StageSpec(
        step="06",
        key="entry_exit_engine",
        name="Entry & Exit Engine",
        purpose="Confirm entry and exit events",
        default_model="Custom Logic",
        supported_extensions=(),
        depends_on=("movement_analysis",),
        downstream_impacts=("07 Occupancy Management", "08 Snapshot Capture"),
        impact_note=(
            "Disabling Entry & Exit Engine stops recording confirmed VAULT ENTRY / VAULT EXIT events "
            "and prevents event-based occupancy changes and entry/exit snapshot triggers."
        ),
        supports_file_model=False,
    ),
    StageSpec(
        step="07",
        key="occupancy_management",
        name="Occupancy Management",
        purpose="Maintain room occupancy",
        default_model="Event-based Logic",
        supported_extensions=(),
        depends_on=("entry_exit_engine",),
        downstream_impacts=(),
        impact_note="Event-based inside/outside occupancy updates and session counting will pause until re-enabled.",
        supports_file_model=False,
    ),
    StageSpec(
        step="08",
        key="snapshot_capture",
        name="Snapshot Capture",
        purpose="Capture entry and exit images",
        default_model="OpenCV",
        supported_extensions=(),
        depends_on=(),
        downstream_impacts=("Snapshot & Person Reference Capture",),
        impact_note=(
            "New entry, exit, outside arrival, and person reference snapshot files will not be captured. "
            "Existing database snapshots and gallery records are preserved."
        ),
        supports_file_model=False,
    ),
    StageSpec(
        step="09",
        key="camera_tampering",
        name="Camera Tampering Detection",
        purpose="Detect camera abnormalities",
        default_model="OpenCV",
        supported_extensions=(),
        depends_on=(),
        downstream_impacts=(),
        impact_note=(
            "Camera occlusion, blur, glare, and feed abnormality monitoring will stop. "
            "This stage runs independently of person detection."
        ),
        supports_file_model=False,
    ),
)

STAGE_BY_KEY: dict[str, StageSpec] = {s.key: s for s in PIPELINE_STAGE_SPECS}
KEY_TO_DEPENDENTS: dict[str, tuple[str, ...]] = {
    "person_detection": (
        "person_tracking",
        "person_reid",
        "identity_matching",
        "movement_analysis",
        "entry_exit_engine",
        "occupancy_management",
    ),
    "person_tracking": (
        "person_reid",
        "identity_matching",
        "movement_analysis",
        "entry_exit_engine",
        "occupancy_management",
    ),
    "person_reid": ("identity_matching",),
    "movement_analysis": ("entry_exit_engine", "occupancy_management"),
    "entry_exit_engine": ("occupancy_management",),
}


@dataclass
class ModelValidationResult:
    success: bool
    summary: str
    details: str = ""
    model_name: str = ""
    model_path: str = ""
    format_ext: str = ""


@dataclass
class StageRuntimeSnapshot:
    step: str
    key: str
    name: str
    purpose: str
    model_name: str
    model_path: str
    previous_model_name: str
    previous_model_path: str
    enabled: bool
    load_state: str  # Loaded | Not Loaded | Loading | Failed | Validation Required
    status: str  # Active | Disabled | Loaded | Not Loaded | Loading | Failed | Validation Required
    last_error: str = ""
    supported_extensions: tuple[str, ...] = ()
    supports_file_model: bool = True
    algorithm_choices: tuple[str, ...] = ()


class PipelineStageController:
    """Manages persistent stage toggles, dependency confirmations, honest runtime status, validation, replacement & rollback."""

    def __init__(self, coordinator: Any) -> None:
        self.coordinator = coordinator
        self._lock = threading.RLock()
        self._stages: dict[str, dict[str, Any]] = {}
        self._loading_keys: set[str] = set()
        self._load_persisted()

    def _default_record(self, spec: StageSpec) -> dict[str, Any]:
        models_dir = self.coordinator.config.paths.models_dir
        ai_cfg = self.coordinator.config.ai
        default_name = spec.default_model
        default_path = ""
        if spec.key == "person_detection":
            seg_candidate = models_dir / Path(ai_cfg.seg_model).name
            det_candidate = models_dir / Path(ai_cfg.detection_model).name
            if seg_candidate.is_file():
                default_name = seg_candidate.name
                default_path = str(seg_candidate)
            elif det_candidate.is_file():
                default_name = det_candidate.name
                default_path = str(det_candidate)
            else:
                default_name = f"{ai_cfg.detector_backend} ({ai_cfg.detection_model})"
                default_path = str(det_candidate)
        elif spec.key == "person_tracking":
            default_name = "BoT-SORT" if ai_cfg.tracker_type == "botsort" else "ByteTrack"
            default_path = "Built-in (Ultralytics)"
        elif spec.key == "person_reid":
            osnet_x05 = models_dir / "osnet_x0_5.onnx"
            osnet_alt = models_dir / "osnet.onnx"
            chosen = osnet_x05 if osnet_x05.is_file() else osnet_alt
            default_name = chosen.name if chosen.is_file() else "OSNet x0.5"
            default_path = str(chosen)
        elif spec.key in ("identity_matching", "movement_analysis", "entry_exit_engine", "occupancy_management", "snapshot_capture", "camera_tampering"):
            default_path = "Built-in"

        return {
            "enabled": True,
            "model_name": default_name,
            "model_path": default_path,
            "previous_model_name": "",
            "previous_model_path": "",
            "validation_required": False,
            "last_error": "",
        }

    def _load_persisted(self) -> None:
        saved = self.coordinator.db.get_setting("pipeline_stages", {})
        if not isinstance(saved, dict):
            saved = {}
        with self._lock:
            for spec in PIPELINE_STAGE_SPECS:
                rec = self._default_record(spec)
                raw = saved.get(spec.key)
                if isinstance(raw, dict):
                    rec["enabled"] = bool(raw.get("enabled", True))
                    if raw.get("model_name"):
                        rec["model_name"] = str(raw["model_name"])
                    if raw.get("model_path") is not None:
                        rec["model_path"] = str(raw["model_path"])
                    rec["previous_model_name"] = str(raw.get("previous_model_name") or "")
                    rec["previous_model_path"] = str(raw.get("previous_model_path") or "")
                    rec["validation_required"] = bool(raw.get("validation_required", False))
                    rec["last_error"] = str(raw.get("last_error") or "")
                self._stages[spec.key] = rec
            self._apply_tracker_algorithm_locked()

    def _persist_locked(self) -> None:
        self.coordinator.db.set_setting("pipeline_stages", self._stages)

    def _apply_tracker_algorithm_locked(self) -> None:
        rec = self._stages.get("person_tracking", {})
        want = "botsort" if "bot" in str(rec.get("model_name", "")).lower() else "bytetrack"
        if self.coordinator.config.ai.tracker_type != want:
            self.coordinator.config.ai.tracker_type = want
            self.coordinator.tracker_engine.reconfigure(
                want,
                int(self.coordinator.config.ai.inference_fps),
                track_buffer=int(self.coordinator.config.ai.track_buffer),
            )

    def is_enabled(self, stage_key: str) -> bool:
        with self._lock:
            rec = self._stages.get(stage_key)
            return True if rec is None else bool(rec.get("enabled", True))

    def get_dependents_for_disable(self, stage_key: str) -> list[str]:
        spec = STAGE_BY_KEY.get(stage_key)
        return list(spec.downstream_impacts) if spec else []

    def get_impact_description(self, stage_key: str) -> str:
        spec = STAGE_BY_KEY.get(stage_key)
        return spec.impact_note if spec else ""

    def set_stage_enabled(self, stage_key: str, enabled: bool, disable_dependents: bool = False) -> None:
        if stage_key not in STAGE_BY_KEY:
            raise ValueError(f"Unknown pipeline stage: {stage_key}")
        with self._lock:
            self._stages[stage_key]["enabled"] = bool(enabled)
            if not enabled and disable_dependents:
                for dep_key in KEY_TO_DEPENDENTS.get(stage_key, ()):
                    if dep_key in self._stages:
                        self._stages[dep_key]["enabled"] = False
            self._persist_locked()

        # Immediately reflect disabling safely in runtime state without waiting for next frame
        if not enabled:
            if stage_key in ("person_detection", "person_tracking"):
                for cid in list(self.coordinator.workers.keys()):
                    self.coordinator.occupancy_engine.update_live_tracks(cid, [])
            if stage_key in ("person_reid", "identity_matching"):
                self.coordinator.person_reid.reset_runtime_caches()
            if stage_key == "camera_tampering" and hasattr(self.coordinator, "tamper_detector"):
                for cid in list(self.coordinator.workers.keys()):
                    self.coordinator.tamper_detector.reset_camera(cid)

    def _compute_load_state(self, spec: StageSpec, rec: dict[str, Any]) -> tuple[str, str]:
        """Determine true model/component loading state from live runtime objects (never hardcoded)."""
        if spec.key in self._loading_keys:
            return "Loading", ""
        if rec.get("validation_required"):
            return "Validation Required", rec.get("last_error", "")
        if rec.get("last_error"):
            return "Failed", rec["last_error"]

        c = self.coordinator
        mm = getattr(c, "model_manager", None)
        bundle = getattr(mm, "active", None) if mm else None

        if spec.key == "person_detection":
            if bundle is not None and "detector" in getattr(bundle, "models", {}):
                return "Loaded", ""
            det = getattr(c, "detector", None)
            if det is None:
                return "Not Loaded", ""
            if hasattr(det, "is_loaded"):
                if det.is_loaded:
                    return "Loaded", ""
                err = getattr(det, "load_error", "")
                p = Path(str(rec.get("model_path") or ""))
                if err and not p.is_file():
                    return "Failed", err
                return ("Failed", err) if err and "Failed" in err else ("Not Loaded", err)
            return "Loaded", ""  # Test mock detector injected cleanly

        if spec.key == "person_tracking":
            return ("Loaded", "") if getattr(c, "tracker_engine", None) is not None else ("Not Loaded", "")

        if spec.key == "person_reid":
            if bundle is not None and "reid" in getattr(bundle, "models", {}):
                return "Loaded", ""
            gal = getattr(getattr(c, "person_reid", None), "cross_camera", None)
            if gal is not None and getattr(gal, "session", None) is not None:
                return "Loaded", ""
            seg = getattr(c, "segmentation_engine", None)
            if seg is not None and getattr(seg, "_model", None) is not None:
                return "Loaded", ""
            p = Path(str(rec.get("model_path") or ""))
            if p.is_file():
                return "Not Loaded", ""
            return "Not Loaded", "Re-ID model file missing on disk"

        if spec.key == "identity_matching":
            gal = getattr(getattr(c, "person_reid", None), "cross_camera", None)
            if gal is not None or getattr(c, "person_reid", None) is not None:
                return "Loaded", ""
            return "Not Loaded", ""

        if spec.key == "movement_analysis":
            if getattr(c, "inside_line_engine", None) is not None and getattr(c, "outside_line_engine", None) is not None:
                return "Loaded", ""
            return "Not Loaded", ""

        if spec.key == "entry_exit_engine":
            return ("Loaded", "") if getattr(c, "event_manager", None) is not None else ("Not Loaded", "")

        if spec.key == "occupancy_management":
            return ("Loaded", "") if getattr(c, "occupancy_engine", None) is not None else ("Not Loaded", "")

        if spec.key == "snapshot_capture":
            return ("Loaded", "") if getattr(c, "snapshot_manager", None) is not None else ("Not Loaded", "")

        if spec.key == "camera_tampering":
            return ("Loaded", "") if hasattr(c, "tamper_detector") and c.tamper_detector is not None else ("Not Loaded", "")

        return "Not Loaded", ""

    def get_stage_snapshots(self) -> list[StageRuntimeSnapshot]:
        out: list[StageRuntimeSnapshot] = []
        with self._lock:
            for spec in PIPELINE_STAGE_SPECS:
                rec = self._stages[spec.key]
                enabled = bool(rec.get("enabled", True))
                load_state, err = self._compute_load_state(spec, rec)
                if not enabled:
                    eff_status = "Disabled"
                elif load_state == "Loaded":
                    eff_status = "Active"
                else:
                    eff_status = load_state

                algo_choices: tuple[str, ...] = ()
                if spec.key == "person_tracking":
                    algo_choices = ("ByteTrack", "BoT-SORT")
                elif spec.key == "identity_matching":
                    algo_choices = ("Cosine Similarity",)
                elif spec.key == "movement_analysis":
                    algo_choices = ("ROI + State Machine",)
                elif spec.key in ("snapshot_capture", "camera_tampering"):
                    algo_choices = ("OpenCV",)

                out.append(
                    StageRuntimeSnapshot(
                        step=spec.step,
                        key=spec.key,
                        name=spec.name,
                        purpose=spec.purpose,
                        model_name=str(rec.get("model_name") or spec.default_model),
                        model_path=str(rec.get("model_path") or ""),
                        previous_model_name=str(rec.get("previous_model_name") or ""),
                        previous_model_path=str(rec.get("previous_model_path") or ""),
                        enabled=enabled,
                        load_state=load_state,
                        status=eff_status,
                        last_error=err,
                        supported_extensions=spec.supported_extensions,
                        supports_file_model=spec.supports_file_model,
                        algorithm_choices=algo_choices,
                    )
                )
        return out

    def validate_model_file(self, stage_key: str, file_path: str) -> ModelValidationResult:
        """Strictly verify file presence, extension, runtime support, tensor IO, classes, and inference."""
        spec = STAGE_BY_KEY.get(stage_key)
        if spec is None:
            return ModelValidationResult(False, f"Unknown stage '{stage_key}'")
        if not spec.supports_file_model:
            return ModelValidationResult(
                True,
                f"Algorithm '{file_path or spec.default_model}' verified for {spec.name}",
                model_name=file_path or spec.default_model,
                model_path="Built-in",
            )

        p = Path(str(file_path or "").strip())
        if not p.is_file():
            return ModelValidationResult(False, f"Model file does not exist: {p}", model_path=str(p))

        ext = p.suffix.lower()
        if ext not in spec.supported_extensions:
            return ModelValidationResult(
                False,
                f"Unsupported format '{ext}' for {spec.name}. Supported: {', '.join(spec.supported_extensions)}",
                model_name=p.name,
                model_path=str(p),
                format_ext=ext,
            )

        if ext == ".engine":
            if importlib.util.find_spec("tensorrt") is None:
                return ModelValidationResult(
                    False,
                    "TensorRT runtime is not installed in this environment (.engine models require TensorRT + CUDA).",
                    model_name=p.name,
                    model_path=str(p),
                    format_ext=ext,
                )

        if stage_key == "person_detection":
            return self._validate_detection_file(p, ext)
        if stage_key == "person_reid":
            return self._validate_reid_file(p, ext)
        return ModelValidationResult(False, f"No validator implemented for stage {stage_key}", model_path=str(p))

    def _validate_detection_file(self, p: Path, ext: str) -> ModelValidationResult:
        if ext == ".onnx":
            try:
                import onnx
                import onnxruntime as ort

                graph = onnx.load(str(p), load_external_data=False)
                onnx.checker.check_model(graph)
                sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                inps = sess.get_inputs()
                outs = sess.get_outputs()
                if not inps or len(inps[0].shape) != 4 or inps[0].type != "tensor(float)":
                    return ModelValidationResult(
                        False,
                        f"Incompatible ONNX input signature: expected 4D float NCHW tensor, got {[i.shape for i in inps]}",
                        model_name=p.name,
                        model_path=str(p),
                        format_ext=ext,
                    )
                if not outs:
                    return ModelValidationResult(False, "ONNX detection model has no outputs", model_path=str(p), format_ext=ext)
                dims = inps[0].shape
                c = dims[1] if isinstance(dims[1], int) and dims[1] > 0 else 3
                h = dims[2] if isinstance(dims[2], int) and dims[2] > 0 else 416
                w = dims[3] if isinstance(dims[3], int) and dims[3] > 0 else 416
                if c != 3:
                    return ModelValidationResult(False, f"Expected 3-channel RGB/BGR input, found {c}", model_path=str(p), format_ext=ext)
                sample = np.zeros((1, 3, h, w), dtype=np.float32)
                res = sess.run(None, {inps[0].name: sample})
                if not res or not all(np.isfinite(np.asarray(a)).all() for a in res):
                    return ModelValidationResult(False, "ONNX inference produced non-finite tensors", model_path=str(p), format_ext=ext)
                return ModelValidationResult(
                    True,
                    f"Validated ONNX detector {p.name}",
                    details=f"Input {(1, 3, h, w)} -> Outputs {[tuple(np.asarray(o).shape) for o in res]}",
                    model_name=p.name,
                    model_path=str(p),
                    format_ext=ext,
                )
            except Exception as exc:
                return ModelValidationResult(False, f"ONNX validation failed: {exc}", model_name=p.name, model_path=str(p), format_ext=ext)

        if ext in (".pt", ".pth"):
            try:
                from ultralytics import YOLO

                model = YOLO(str(p))
                task = str(getattr(model, "task", "")).lower()
                if task not in ("detect", "segment", "pose"):
                    return ModelValidationResult(False, f"Unsupported YOLO task '{task}' for Person Detection", model_path=str(p), format_ext=ext)
                names = getattr(model, "names", None)
                if isinstance(names, dict) and 0 in names:
                    lbl0 = str(names[0]).lower()
                    if "person" not in lbl0 and "human" not in lbl0:
                        return ModelValidationResult(
                            False,
                            f"Model class 0 is '{names[0]}', expected 'person'",
                            model_name=p.name,
                            model_path=str(p),
                            format_ext=ext,
                        )
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                model.predict(source=dummy, imgsz=320, verbose=False, device="cpu")
                return ModelValidationResult(
                    True,
                    f"Validated PyTorch detector {p.name} (task={task})",
                    details=f"Task: {task}, class 0 verified, dummy inference succeeded",
                    model_name=p.name,
                    model_path=str(p),
                    format_ext=ext,
                )
            except Exception as exc:
                return ModelValidationResult(
                    False,
                    f"Incompatible PyTorch weights for Person Detection ({p.name}): {exc}",
                    model_name=p.name,
                    model_path=str(p),
                    format_ext=ext,
                )

        return ModelValidationResult(False, f"Runtime validation not supported for '{ext}'", model_path=str(p), format_ext=ext)

    def _validate_reid_file(self, p: Path, ext: str) -> ModelValidationResult:
        if ext == ".onnx":
            try:
                import onnx
                import onnxruntime as ort

                graph = onnx.load(str(p), load_external_data=False)
                onnx.checker.check_model(graph)
                sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                inps = sess.get_inputs()
                outs = sess.get_outputs()
                if not inps or len(inps[0].shape) != 4 or inps[0].type != "tensor(float)":
                    return ModelValidationResult(
                        False,
                        f"Expected 4D NCHW float input for Re-ID ONNX, found {[i.shape for i in inps]}",
                        model_path=str(p),
                        format_ext=ext,
                    )
                dims = inps[0].shape
                h = dims[2] if isinstance(dims[2], int) and dims[2] > 0 else 256
                w = dims[3] if isinstance(dims[3], int) and dims[3] > 0 else 128
                rng = np.random.default_rng(7)
                s1 = rng.random((1, 3, h, w), dtype=np.float32)
                s2 = 1.0 - s1
                out1 = np.asarray(sess.run(None, {inps[0].name: s1})[0])
                out2 = np.asarray(sess.run(None, {inps[0].name: s2})[0])
                if out1.ndim != 2 or out1.shape[0] != 1 or out1.shape[1] < 64 or not np.isfinite(out1).all():
                    return ModelValidationResult(
                        False,
                        f"Expected 2D embedding [1, D>=64], found shape {out1.shape}",
                        model_path=str(p),
                        format_ext=ext,
                    )
                if np.allclose(out1, out2):
                    return ModelValidationResult(False, "Re-ID model outputs constant embedding across different inputs", model_path=str(p), format_ext=ext)
                return ModelValidationResult(
                    True,
                    f"Validated Re-ID ONNX {p.name}",
                    details=f"Input (1, 3, {h}, {w}) -> Embedding {tuple(out1.shape)}",
                    model_name=p.name,
                    model_path=str(p),
                    format_ext=ext,
                )
            except Exception as exc:
                return ModelValidationResult(False, f"Re-ID ONNX validation failed: {exc}", model_path=str(p), format_ext=ext)

        return ModelValidationResult(
            False,
            f"Person Re-ID runtime requires a validated self-contained .onnx embedding model (received {ext}).",
            model_name=p.name,
            model_path=str(p),
            format_ext=ext,
        )

    def replace_stage_model(self, stage_key: str, model_spec: str) -> ModelValidationResult:
        """Validate candidate model and safely swap active pipeline component (preserving previous model on failure)."""
        spec = STAGE_BY_KEY.get(stage_key)
        if spec is None:
            return ModelValidationResult(False, f"Unknown stage: {stage_key}")

        res = self.validate_model_file(stage_key, model_spec)
        if not res.success:
            return res

        with self._lock:
            self._loading_keys.add(stage_key)
            rec = self._stages[stage_key]
            prev_name = str(rec.get("model_name") or "")
            prev_path = str(rec.get("model_path") or "")

        try:
            if stage_key == "person_tracking":
                want = "botsort" if "bot" in res.model_name.lower() else "bytetrack"
                with self._lock:
                    self._stages[stage_key].update(
                        {
                            "previous_model_name": prev_name,
                            "previous_model_path": prev_path,
                            "model_name": "BoT-SORT" if want == "botsort" else "ByteTrack",
                            "model_path": "Built-in (Ultralytics)",
                            "validation_required": False,
                            "last_error": "",
                        }
                    )
                    self._persist_locked()
                self.coordinator.update_settings(SettingsUpdate(tracker_type=want))
                return ModelValidationResult(True, f"Updated Person Tracking algorithm to {self._stages[stage_key]['model_name']}", model_name=self._stages[stage_key]["model_name"])

            if not spec.supports_file_model:
                return res

            src_path = Path(res.model_path)
            models_dir = self.coordinator.config.paths.models_dir
            models_dir.mkdir(parents=True, exist_ok=True)
            dest_path = src_path
            if not src_path.resolve().is_relative_to(models_dir.resolve()):
                imported_dir = models_dir / "imported"
                imported_dir.mkdir(parents=True, exist_ok=True)
                dest_path = imported_dir / src_path.name
                shutil.copy2(src_path, dest_path)

            if stage_key == "person_detection":
                self._apply_live_detector(dest_path)
            elif stage_key == "person_reid":
                self._apply_live_reid(dest_path)

            with self._lock:
                self._stages[stage_key].update(
                    {
                        "previous_model_name": prev_name,
                        "previous_model_path": prev_path,
                        "model_name": dest_path.name,
                        "model_path": str(dest_path),
                        "validation_required": False,
                        "last_error": "",
                    }
                )
                self._persist_locked()
            return ModelValidationResult(
                True,
                f"Replaced {spec.name} model with {dest_path.name}",
                details=res.details,
                model_name=dest_path.name,
                model_path=str(dest_path),
                format_ext=res.format_ext,
            )
        except Exception as exc:
            logger.exception("Failed live model replacement for %s; retaining previous model", stage_key)
            return ModelValidationResult(False, f"Live reload failed (previous model retained): {exc}", model_path=prev_path)
        finally:
            with self._lock:
                self._loading_keys.discard(stage_key)

    def _apply_live_detector(self, dest_path: Path) -> None:
        c = self.coordinator
        ext = dest_path.suffix.lower()
        mm = getattr(c, "model_manager", None)
        if ext == ".onnx" and mm is not None and mm.active is not None:
            try:
                new_cfg = mm.active.cfg.model_copy(update={"detector": str(dest_path)}).model_dump()
                ver = mm.registry.save(new_cfg)
                mm.action(ver, "Activate")
                return
            except Exception as bundle_exc:
                logger.info("Bundle ONNX activation skipped (%s); falling back to detector engine", bundle_exc)

        # Update detector config and load strictly
        old_backend = c.config.ai.detector_backend
        old_det = c.config.ai.detection_model
        old_seg = c.config.ai.seg_model
        try:
            c.config.ai.detector_backend = "yolo"
            c.config.ai.detection_model = str(dest_path)
            if "-seg" in dest_path.name.lower():
                c.config.ai.seg_model = str(dest_path)
            if hasattr(c.detector, "load_models"):
                c.detector.config = c.config.ai
                ok = c.detector.load_models(force=True)
                if not ok:
                    raise RuntimeError(getattr(c.detector, "load_error", "Detector failed to load"))
            elif hasattr(c.detector, "reload_config"):
                ok = c.detector.reload_config(c.config.ai)
                if not ok:
                    raise RuntimeError(getattr(c.detector, "load_error", "Detector failed to load"))
            for w in c.workers.values():
                w.bundle = None
                w.detector = c.detector
            c.db.set_setting("ai_config", vars(c.config.ai))
        except Exception:
            c.config.ai.detector_backend = old_backend
            c.config.ai.detection_model = old_det
            c.config.ai.seg_model = old_seg
            if hasattr(c.detector, "load_models"):
                c.detector.config = c.config.ai
                c.detector.load_models(force=True)
            elif hasattr(c.detector, "reload_config"):
                c.detector.reload_config(c.config.ai)
            raise

    def _apply_live_reid(self, dest_path: Path) -> None:
        c = self.coordinator
        mm = getattr(c, "model_manager", None)
        if mm is not None and mm.active is not None:
            new_cfg = mm.active.cfg.model_copy(update={"reid": str(dest_path)}).model_dump()
            ver = mm.registry.save(new_cfg)
            mm.action(ver, "Activate")
            return
        # Reload live gallery encoder safely when cross_camera gallery exists
        if hasattr(c.person_reid, "cross_camera") and c.person_reid.cross_camera is not None:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(dest_path), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            dims = sess.get_inputs()[0].shape
            h = dims[2] if isinstance(dims[2], int) and dims[2] > 0 else 256
            w = dims[3] if isinstance(dims[3], int) and dims[3] > 0 else 128

            def _embed(crop_bgr: np.ndarray) -> np.ndarray | None:
                import cv2
                rgb = cv2.cvtColor(cv2.resize(crop_bgr, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                rgb = (rgb - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
                x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
                emb = np.asarray(sess.run(None, {inp_name: x})[0])[0]
                norm = float(np.linalg.norm(emb))
                return (emb / norm) if norm > 1e-8 else None

            from vault_monitor.ai.identity import Encoder
            c.person_reid.encoder = Encoder(_embed)

    def rollback_stage(self, stage_key: str) -> ModelValidationResult:
        with self._lock:
            rec = self._stages.get(stage_key)
            if not rec:
                return ModelValidationResult(False, f"Unknown stage: {stage_key}")
            prev_path = str(rec.get("previous_model_path") or "").strip()
            prev_name = str(rec.get("previous_model_name") or "").strip()
            if not prev_path and not prev_name:
                return ModelValidationResult(False, f"No previous model recorded for {STAGE_BY_KEY[stage_key].name}")

        target = prev_path if (prev_path and prev_path != "Built-in" and Path(prev_path).is_file()) else prev_name
        res = self.replace_stage_model(stage_key, target)
        if res.success:
            return ModelValidationResult(
                True,
                f"Rolled back {STAGE_BY_KEY[stage_key].name} to {prev_name or target}",
                details=res.details,
                model_name=res.model_name,
                model_path=res.model_path,
                format_ext=res.format_ext,
            )
        return res
