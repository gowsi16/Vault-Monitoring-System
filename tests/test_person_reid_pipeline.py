"""Comprehensive tests for Entry/Exit Segmentation, Appearance Extraction, OSNet Re-ID, Quality Control, DB, API & UI."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import cv2
import numpy as np
from fastapi.testclient import TestClient

from vault_monitor.ai.appearance import compute_attribute_similarity, extract_appearance_features
from vault_monitor.ai.segmentation import PersonSegmentationEngine, SegmentationResult, build_isolated_from_mask
from vault_monitor.api.app import create_app
from vault_monitor.config import RuntimeConfig
from vault_monitor.database.manager import DatabaseManager
from vault_monitor.database.person_db import PersonIdentityDB
from vault_monitor.events.alert_manager import AlertManager
from vault_monitor.events.person_reid import PermanentPersonReIDService
from vault_monitor.events.snapshot_manager import SnapshotCaptureManager
from vault_monitor.events.snapshot_quality import FrameCandidate, evaluate_snapshot_quality, select_best_frame_candidate
from vault_monitor.models.schemas import (
    AlertCategory,
    EventStatus,
    EventType,
    PersonDetection,
    ROIConfigSchema,
    TrackedPerson,
)
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.security import CredentialCipher


def _make_person_frame(
    shirt_bgr: tuple[int, int, int],
    pant_bgr: tuple[int, int, int],
    hair_bgr: tuple[int, int, int] = (30, 30, 45),
    bbox: tuple[int, int, int, int] = (240, 60, 400, 420),
    blur_ksize: int = 0,
    stripe_pattern: bool = False,
) -> np.ndarray:
    """Build a crisp synthetic person scene with texture suitable for Laplacian sharpness and OSNet."""
    frame = np.full((480, 640, 3), 210, dtype=np.uint8)
    # Add subtle room grid background
    frame[::24, :] = 185
    frame[:, ::24] = 185

    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    cx = (x1 + x2) // 2

    # Head / hair region (top ~18%)
    head_y2 = y1 + int(0.18 * h)
    cv2.rectangle(frame, (cx - w // 5, y1 + 4), (cx + w // 5, head_y2), hair_bgr, -1)
    # Upper body / shirt (~18% to ~52%)
    shirt_y2 = y1 + int(0.52 * h)
    cv2.rectangle(frame, (x1 + 8, head_y2), (x2 - 8, shirt_y2), shirt_bgr, -1)
    if stripe_pattern:
        for sy in range(head_y2 + 6, shirt_y2, 10):
            cv2.line(frame, (x1 + 8, sy), (x2 - 8, sy), (240, 240, 240), 2)
    else:
        cv2.rectangle(frame, (x1 + 14, head_y2 + 12), (x2 - 14, shirt_y2 - 12), (245, 245, 245), 1)
    # Lower body / pants (~52% to ~90%)
    pant_y2 = y1 + int(0.90 * h)
    cv2.rectangle(frame, (x1 + 18, shirt_y2), (cx - 4, pant_y2), pant_bgr, -1)
    cv2.rectangle(frame, (cx + 4, shirt_y2), (x2 - 18, pant_y2), pant_bgr, -1)
    # Shoes (~90% to 100%)
    cv2.rectangle(frame, (x1 + 14, pant_y2), (cx - 2, y2 - 2), (25, 25, 25), -1)
    cv2.rectangle(frame, (cx + 2, pant_y2), (x2 - 14, y2 - 2), (25, 25, 25), -1)

    if blur_ksize >= 3:
        frame = cv2.GaussianBlur(frame, (blur_ksize, blur_ksize), 12.0)
    return frame


class _MockSegmenter:
    """Produces an accurate person foreground mask covering the central body silhouette."""

    def segment_person(
        self,
        frame_bgr: np.ndarray,
        target_bbox: tuple[float, float, float, float],
    ) -> SegmentationResult:
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = [int(v) for v in target_bbox]
        cv2.rectangle(mask, (x1 + 8, y1 + 4), (x2 - 8, y2 - 2), 255, -1)
        return build_isolated_from_mask(frame_bgr, target_bbox, mask)


def _norm_vec(values: list[float]) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    for i, val in enumerate(values):
        v[i] = val
    v /= max(1e-8, float(np.linalg.norm(v)))
    return v


class _DeterministicEncoder:
    """Maps person clothing palette or injected vectors to deterministic 512-D unit OSNet-like embeddings."""

    def __init__(self, override_vec: np.ndarray | None = None) -> None:
        self.override_vec = override_vec

    def __call__(self, crop: np.ndarray):
        if self.override_vec is not None:
            return self.override_vec, np.zeros(16, dtype=np.float32), "Override"
        # Distinguish distinct outfits reliably by median upper-body hue/BGR
        h = crop.shape[0]
        shirt = crop[int(0.22 * h) : int(0.48 * h), :]
        b, g, r = [float(x) for x in np.median(shirt.reshape(-1, 3), axis=0)]
        vec = _norm_vec([b / 255.0, g / 255.0, r / 255.0, 0.25 if r > b else -0.25])
        return vec, np.zeros(16, dtype=np.float32), "Deterministic"


def _build_test_reid_stack(tmp_path, encoder=None):
    db_path = tmp_path / "vault.db"
    person_db_path = tmp_path / "vault_persons.db"
    snap_root = tmp_path / "snapshots"
    cipher = CredentialCipher(key_path=tmp_path / ".key")
    db = DatabaseManager(db_path=db_path, cipher=cipher)
    alert_mgr = AlertManager(db=db)
    snap_mgr = SnapshotCaptureManager(snapshots_root=snap_root)
    person_db = PersonIdentityDB(db_path=person_db_path)
    cfg = RuntimeConfig()
    cfg.ai.reid_match_threshold = 0.78
    cfg.ai.reid_uncertain_threshold = 0.60
    cfg.ai.reid_margin_threshold = 0.06
    cfg.snapshots.min_blur_variance = 25.0
    cfg.snapshots.retry_window_seconds = 1.0
    reid = PermanentPersonReIDService(
        person_db=person_db,
        segmentation_engine=_MockSegmenter(),
        snapshot_manager=snap_mgr,
        ai_config=cfg.ai,
        snapshot_config=cfg.snapshots,
        alert_manager=alert_mgr,
        encoder=encoder or _DeterministicEncoder(),
    )
    return db, alert_mgr, snap_mgr, person_db, reid


def test_segmentation_and_appearance_feature_extraction() -> None:
    bbox = (240.0, 60.0, 400.0, 420.0)
    frame_a = _make_person_frame(shirt_bgr=(210, 40, 30), pant_bgr=(20, 20, 20), stripe_pattern=True)
    frame_b = _make_person_frame(shirt_bgr=(35, 195, 45), pant_bgr=(220, 220, 220))

    seg_a = _MockSegmenter().segment_person(frame_a, bbox)
    assert seg_a.segmented is True
    assert seg_a.status == "SEGMENTED"
    assert seg_a.isolated_rgba is not None and seg_a.isolated_rgba.shape[2] == 4
    # Exterior margin outside person mask is cleanly background-zeroed
    assert np.all(seg_a.isolated_crop_bgr[:, 0] == 0)

    feat_a = extract_appearance_features(seg_a.raw_crop_bgr, mask_crop=seg_a.mask_crop)
    assert feat_a["upper_body"]["shirt_colour"] in ("Blue", "Navy", "Blue-Grey", "Cyan")
    assert feat_a["lower_body"]["pant_colour"] in ("Black", "Charcoal")
    assert feat_a["other"]["shoes"] != ""
    assert feat_a["other"]["hair_appearance"] != ""
    assert feat_a["other"]["body_proportions"] != ""
    assert compute_attribute_similarity(feat_a, feat_a) >= 0.99

    seg_b = _MockSegmenter().segment_person(frame_b, bbox)
    feat_b = extract_appearance_features(seg_b.raw_crop_bgr, mask_crop=seg_b.mask_crop)
    assert feat_b["upper_body"]["shirt_colour"] in ("Green", "Olive", "Lime")
    assert compute_attribute_similarity(feat_a, feat_b) < 0.65


def test_local_osnet_and_segmentation_models_run_offline() -> None:
    """Smoke-test real local weights models/yolo11n-seg.pt and models/osnet.onnx without network."""
    cfg = RuntimeConfig()
    seg_engine = PersonSegmentationEngine(seg_model=cfg.ai.seg_model, models_dir=cfg.paths.models_dir, device="cpu")
    bbox = (240.0, 60.0, 400.0, 420.0)
    frame = _make_person_frame(shirt_bgr=(190, 50, 40), pant_bgr=(30, 30, 35))
    res = seg_engine.segment_person(frame, bbox)
    assert res.status in ("SEGMENTED", "BBOX_FALLBACK")
    assert res.raw_crop_bgr.shape[0] > 0

    from vault_monitor.ai.identity import Encoder

    enc = Encoder()
    out = enc(res.isolated_crop_bgr if res.segmented else res.raw_crop_bgr)
    assert out is not None
    deep, _visual, desc = out
    assert deep.shape[0] >= 256
    assert abs(float(np.linalg.norm(deep)) - 1.0) < 1e-3
    assert "Shirt " in desc and "Pant " in desc


def test_entry_exit_reentry_new_person_and_uncertain_identity(tmp_path) -> None:
    db, _alerts, snap_mgr, person_db, reid = _build_test_reid_stack(tmp_path)
    bbox = (240.0, 60.0, 400.0, 420.0)
    t0 = datetime(2026, 12, 19, 10, 0, 0)

    # Person 1: Blue shirt, black pants
    f_p1 = _make_person_frame(shirt_bgr=(205, 45, 30), pant_bgr=(25, 25, 25))
    # 1. VAULT_ENTRY registers Person 1 -> INSIDE
    ev1 = db.create_event(camera_id=2, camera_name="Vault Room", track_id=10, event_type=EventType.VAULT_ENTRY, event_status=EventStatus.CONFIRMED, detection_confidence=0.95, timestamp=t0)
    out1 = reid.process_confirmed_event(ev1, f_p1, bbox)
    assert out1 is not None
    assert out1.person_label == "Person 1"
    assert out1.verification_status == "NEW_PERSON_REGISTERED"
    assert out1.updated_vault_status == "INSIDE"
    assert out1.mask_path and os.path.isfile(out1.mask_path)
    assert out1.isolated_image_path and os.path.isfile(out1.isolated_image_path)
    assert snap_mgr.list_snapshot_files() == []  # identity assets never pollute snapshot gallery

    # 2. VAULT_EXIT with a NEW track_id=88 still recognizes Person 1 -> OUTSIDE
    ev2 = db.create_event(camera_id=2, camera_name="Vault Room", track_id=88, event_type=EventType.VAULT_EXIT, event_status=EventStatus.CONFIRMED, detection_confidence=0.94, timestamp=t0 + timedelta(seconds=30))
    out2 = reid.process_confirmed_event(ev2, f_p1, bbox)
    assert out2 is not None
    assert out2.person_label == "Person 1"
    assert out2.verification_status == "MATCHED_EXISTING"
    assert out2.previous_vault_status == "INSIDE"
    assert out2.updated_vault_status == "OUTSIDE"
    assert len(person_db.list_persons()) == 1

    # 3. Re-entry recognizes Person 1 again -> INSIDE (never duplicates Person ID)
    ev3 = db.create_event(camera_id=2, camera_name="Vault Room", track_id=105, event_type=EventType.VAULT_ENTRY, event_status=EventStatus.CONFIRMED, detection_confidence=0.96, timestamp=t0 + timedelta(minutes=2))
    out3 = reid.process_confirmed_event(ev3, f_p1, bbox)
    assert out3 is not None
    assert out3.person_label == "Person 1"
    assert out3.verification_status == "MATCHED_EXISTING"
    assert out3.updated_vault_status == "INSIDE"
    p1 = person_db.get_person(1)
    assert p1 is not None and p1["entry_count"] == 2 and p1["exit_count"] == 1
    assert len(person_db.list_persons()) == 1

    # 4. Different person (Bright Green shirt, Grey pants) + orthogonal embedding -> Person 2
    f_p2 = _make_person_frame(shirt_bgr=(30, 215, 35), pant_bgr=(140, 140, 145))
    ev4 = db.create_event(camera_id=2, camera_name="Vault Room", track_id=201, event_type=EventType.VAULT_ENTRY, event_status=EventStatus.CONFIRMED, detection_confidence=0.95, timestamp=t0 + timedelta(minutes=3))
    out4 = reid.process_confirmed_event(ev4, f_p2, bbox)
    assert out4 is not None
    assert out4.person_label == "Person 2"
    assert out4.verification_status == "NEW_PERSON_REGISTERED"
    assert out4.updated_vault_status == "INSIDE"
    assert len(person_db.list_persons()) == 2

    # 5. Ambiguous similarity (~0.68 in [0.60, 0.78)) -> UNKNOWN / PENDING VERIFICATION
    reid_ambig = _DeterministicEncoder(override_vec=_norm_vec([0.0, 0.0, 0.0, 0.0, 1.0]))
    reid.encoder = reid_ambig
    # Craft an embedding blended at cos ~ 0.67 with Person 1's stored vector
    p1_emb = np.asarray(person_db.get_person(1)["osnet_embeddings"][0], dtype=np.float32)
    ortho = _norm_vec([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    blend = 0.62 * p1_emb + 0.78 * ortho
    blend /= np.linalg.norm(blend)
    reid_ambig.override_vec = blend
    ev5 = db.create_event(camera_id=2, camera_name="Vault Room", track_id=303, event_type=EventType.VAULT_EXIT, event_status=EventStatus.CONFIRMED, detection_confidence=0.91, timestamp=t0 + timedelta(minutes=4))
    out5 = reid.process_confirmed_event(ev5, f_p1, bbox)
    assert out5 is not None
    assert out5.permanent_person_id is None
    assert out5.verification_status == "UNCERTAIN"
    assert len(person_db.list_persons()) == 2  # Never falsely adds Person 3 or assigns wrong Person

    # Admin resolves pending report manually to Person 2
    reports = person_db.list_identity_reports()
    pending_rep = next(r for r in reports if r["event_id"] == ev5.id)
    resolved = person_db.resolve_pending_report(pending_rep["id"], target_person_id=2)
    assert resolved is not None and resolved["person_label"] == "Person 2"
    assert resolved["identity_verification_status"] == "MANUALLY_VERIFIED"
    assert person_db.get_person(2)["vault_status"] == "OUTSIDE"


def test_snapshot_quality_control_best_frame_retry_and_warning(tmp_path) -> None:
    db, alerts, _snap_mgr, person_db, reid = _build_test_reid_stack(tmp_path)
    bbox = (240.0, 60.0, 400.0, 420.0)
    t0 = datetime(2026, 12, 19, 11, 0, 0)

    sharp_frame = _make_person_frame(shirt_bgr=(195, 50, 35), pant_bgr=(30, 30, 30))
    blurry_frame = _make_person_frame(shirt_bgr=(195, 50, 35), pant_bgr=(30, 30, 30), blur_ksize=31)

    q_sharp = evaluate_snapshot_quality(sharp_frame, bbox, min_blur_variance=25.0)
    q_blur = evaluate_snapshot_quality(blurry_frame, bbox, min_blur_variance=25.0)
    assert q_sharp.is_blurry is False
    assert q_blur.is_blurry is True
    assert q_sharp.quality_score > q_blur.quality_score

    best_c, best_q = select_best_frame_candidate(
        [FrameCandidate(blurry_frame, bbox, 0.9, t0), FrameCandidate(sharp_frame, bbox, 0.9, t0)],
        min_blur_variance=25.0,
    )
    assert best_c is not None and best_q is not None and best_q.is_blurry is False

    # Case A: Confirmed event starts blurry -> retries when sharp frame appears via observe_frame -> upgrades cleanly!
    ev1 = db.create_event(camera_id=2, camera_name="Vault Room", track_id=41, event_type=EventType.VAULT_ENTRY, event_status=EventStatus.CONFIRMED, detection_confidence=0.92, timestamp=t0)
    out1 = reid.process_confirmed_event(ev1, blurry_frame, bbox)
    assert out1 is not None and out1.quality_warning != ""

    tracked_ok = [TrackedPerson(camera_id=2, track_id=41, bbox=bbox, confidence=0.95)]
    reid.observe_frame(2, tracked_ok, sharp_frame, t0 + timedelta(milliseconds=300), camera_name="Vault Room")
    upgraded = next(r for r in person_db.list_identity_reports() if r["event_id"] == ev1.id)
    assert upgraded["quality_warning"] == ""
    assert upgraded["quality_score"] > out1.quality_score

    # Case B: Blurry throughout retry window -> emits Snapshot Quality Warning alert
    ev2 = db.create_event(camera_id=2, camera_name="Vault Room", track_id=42, event_type=EventType.VAULT_EXIT, event_status=EventStatus.CONFIRMED, detection_confidence=0.90, timestamp=t0 + timedelta(seconds=10))
    reid.process_confirmed_event(ev2, blurry_frame, bbox)
    # Expire the pending retry by backdating its expiry in test
    with reid._lock:
        if (2, 42) in reid._pending_retries:
            reid._pending_retries[(2, 42)].expires_at = 0.0
    reid.observe_frame(2, [TrackedPerson(camera_id=2, track_id=42, bbox=bbox, confidence=0.90)], blurry_frame, t0 + timedelta(seconds=12), camera_name="Vault Room")
    qc_alerts = [a for a in alerts.list_alerts() if a.category == AlertCategory.PROCESSING_FAILURE and "Snapshot Quality Warning" in a.title]
    assert len(qc_alerts) == 1


class _MockSequenceDetector:
    def __init__(self, boxes: list[tuple[float, float, float, float]]) -> None:
        self.boxes = boxes
        self.i = 0

    def detect(self, _frame: np.ndarray) -> list[PersonDetection]:
        if self.i >= len(self.boxes):
            return []
        b = self.boxes[self.i]
        self.i += 1
        return [PersonDetection(bbox=b, confidence=0.95)]


def test_coordinator_api_and_ui_integration(tmp_path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.main_window import VaultMainWindow

    app_qt = QApplication.instance() or QApplication([])

    cfg = RuntimeConfig()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.crossing.outside_min_frames = 2
    cfg.crossing.duplicate_prevention_seconds = 1.0

    # Walk down through Doorway ROI (y=120..390) on camera 2 for VAULT_ENTRY
    ys = [120, 140, 185, 240, 300, 365, 385, 390]
    boxes = [(260.0, max(40.0, y - 300.0), 380.0, float(y)) for y in ys]
    coord = VaultSystemCoordinator(config=cfg, detector_override=_MockSequenceDetector(boxes))
    # Inject fast deterministic segmenter & encoder so headless CI test stays fast and predictable
    coord.person_reid.segmentation_engine = _MockSegmenter()
    coord.person_reid.encoder = _DeterministicEncoder()

    roi2 = ROIConfigSchema(
        camera_id=2,
        roi_type="COMBINED",
        polygon_points=[
            {"x": 0.25, "y": 0.30},
            {"x": 0.75, "y": 0.30},
            {"x": 0.75, "y": 0.75},
            {"x": 0.25, "y": 0.75},
        ],
        outer_line={"name": "OUTER_LINE", "x1": 0.2, "y1": 0.35, "x2": 0.8, "y2": 0.35, "direction_dx": 0.0, "direction_dy": 1.0},
        inner_line={"name": "INNER_LINE", "x1": 0.2, "y1": 0.70, "x2": 0.8, "y2": 0.70, "direction_dx": 0.0, "direction_dy": 1.0},
    )
    coord.polygon_manager.save_full_roi_config(roi2)

    person_frame = _make_person_frame(shirt_bgr=(205, 45, 30), pant_bgr=(25, 25, 25), bbox=(260, 80, 380, 390))
    for i in range(len(ys)):
        coord.workers[2].process_single_frame(person_frame, "Inside Vault", datetime.utcnow(), now_mono=float(i) * 0.25)

    api = create_app(coordinator=coord, auto_start_workers=False)
    with TestClient(api) as client:
        persons = client.get("/api/persons").json()
        assert len(persons) == 1
        assert persons[0]["person_label"] == "Person 1"
        assert persons[0]["vault_status"] == "INSIDE"

        p1 = client.get("/api/persons/1").json()
        assert p1["person_label"] == "Person 1"
        assert len(p1["history"]) >= 1

        reports = client.get("/api/identity-reports").json()
        vault_reports = [r for r in reports if r["event_type"] == "VAULT ENTRY"]
        assert len(vault_reports) == 1
        assert vault_reports[0]["person_label"] == "Person 1"
        assert vault_reports[0]["updated_vault_status"] == "INSIDE"
        assert vault_reports[0]["segmentation_status"] == "SEGMENTED"

    win = VaultMainWindow(coordinator=coord)
    try:
        from vault_monitor.ui.views.snapshots_view import SnapshotsView
        from vault_monitor.ui.views.reports_view import ReportsView

        assert win.stack.count() == 6
        assert win.stack.currentWidget() is win.dashboard_view
        win.dashboard_view.refresh_data()
        snap_view = SnapshotsView(coord)
        rep_view = ReportsView(coord)
        snap_view.refresh_gallery()
        rep_view.refresh_data()
        assert win.dashboard_view.person_cards.isHidden() is True
        assert win.dashboard_view.tracking_table.parentWidget().isHidden() is True
        assert snap_view.tabs.count() == 2
        assert snap_view.tabs.tabText(0) == "All Snapshots"
        assert snap_view.tabs.tabText(1) == "Persons"
        assert len(snap_view._person_cards) == 1
        snap_view.open_person_profile(1)
        assert snap_view.persons_stack.currentIndex() == 1
        assert "Person 1" in snap_view.detail_title_lbl.text()
        assert snap_view.obs_history_table.rowCount() >= 1
        assert snap_view.person_history_table.rowCount() >= 1
        assert rep_view.tabs.count() == 9
        assert hasattr(rep_view, "person_summary_table")
        assert hasattr(rep_view, "runs_table")
        assert rep_view.identity_report_table.rowCount() == len(
            [r for r in reports if r["event_type"] in {"VAULT ENTRY", "VAULT EXIT", "OUTSIDE ENTRY", "OUTSIDE EXIT"}]
        )
        assert rep_view.identity_report_table.columnCount() == 12
        snap_view.close()
        rep_view.close()
    finally:
        win.close()
        app_qt.processEvents()


def test_real_world_entry_jamb_stride_and_exit_behind_door_capture_auto_snapshots(tmp_path) -> None:
    """Reproduces live Camera 2 geometry: single-stride endpoint entry & exit behind door capture Entry + Exit auto snaps."""
    from datetime import timedelta

    cfg = RuntimeConfig(require_manual_session=True)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"

    coord = VaultSystemCoordinator(config=cfg)
    coord.person_reid.segmentation_engine = _MockSegmenter()
    coord.person_reid.encoder = _DeterministicEncoder()

    roi2 = ROIConfigSchema(
        camera_id=2,
        roi_type="COMBINED",
        polygon_points=[
            {"x": 0.287, "y": 0.0},
            {"x": 0.315, "y": 0.736},
            {"x": 0.427, "y": 0.848},
            {"x": 0.408, "y": 0.0},
        ],
        inside_region=[
            {"x": 0.272, "y": 0.0},
            {"x": 0.004, "y": 0.0},
            {"x": 0.001, "y": 0.996},
            {"x": 0.996, "y": 0.996},
            {"x": 0.997, "y": 0.0},
            {"x": 0.416, "y": 0.001},
            {"x": 0.428, "y": 0.89},
            {"x": 0.308, "y": 0.745},
        ],
        outside_region=[
            {"x": 0.319, "y": 0.719},
            {"x": 0.422, "y": 0.809},
            {"x": 0.408, "y": 0.001},
            {"x": 0.290, "y": 0.0},
        ],
        outer_line={"name": "OUTER_LINE", "x1": 0.3173, "y1": 0.7148, "x2": 0.4185, "y2": 0.8040, "direction_dx": 0.66, "direction_dy": -0.75},
        inner_line={"name": "INNER_LINE", "x1": 0.3012, "y1": 0.7526, "x2": 0.4253, "y2": 0.8841, "direction_dx": -0.73, "direction_dy": 0.69},
    )
    coord.polygon_manager.save_full_roi_config(roi2)
    coord.start_monitoring_session(name="Live Snap Check")

    # Bypass detector + tracker to inject exact live normalized trajectories (640x480 scaled)
    steps: list[tuple[float, list[tuple[int, float, float]]]] = [
        (0.0, [(9, 0.350, 0.650)]),
        (0.2, [(9, 0.312, 0.705)]),
        (0.5, [(9, 0.290, 0.871)]),  # Single-stride grazing left end of inner_line into inside_region!
        (0.8, [(9, 0.285, 0.880)]),  # Confirms VAULT ENTRY + auto snapshot + Person 1 INSIDE!
        (6.2, [(9, 0.331, 0.758)]),  # Starts exiting after cooldown
        (6.5, [(9, 0.356, 0.736)]),  # Crosses outer_line into outside_region
        (6.7, [(9, 0.365, 0.752)]),  # Deadband jitter near outer_line
        (6.9, [(9, 0.375, 0.722)]),  # Back in outside_region (1 visible destination frame), then vanishes behind door!
        (8.9, []),                   # Occluded behind doorway wall -> VAULT EXIT + exit auto snap + Person 1 OUTSIDE!
    ]
    t_base = datetime.utcnow()
    coord.workers[2].detector = type("D", (), {"detect": lambda self, _f: []})()
    for dt_s, items in steps:
        ppl = [
            TrackedPerson(camera_id=2, track_id=tid, bbox=(fx * 640 - 40, max(10, fy * 480 - 200), fx * 640 + 40, fy * 480), confidence=0.95)
            for tid, fx, fy in items
        ]
        coord.workers[2].tracker_engine.update = lambda _c, _d, _f, _p=ppl: _p
        frm = _make_person_frame(
            shirt_bgr=(205, 45, 30),
            pant_bgr=(25, 25, 25),
            bbox=(int((items[0][1] if items else 0.35) * 640) - 40, 120, int((items[0][1] if items else 0.35) * 640) + 40, 420),
        )
        coord.workers[2].process_single_frame(frm, "Vault Room", t_base + timedelta(seconds=dt_s), now_mono=dt_s)

    snaps = coord.db.list_snapshots()
    ev_types = {s.event_type for s in snaps}
    assert ev_types == {EventType.VAULT_ENTRY, EventType.VAULT_EXIT}
    assert all(os.path.isfile(s.file_path) for s in snaps)

    summary = coord.occupancy_engine.get_summary()
    assert summary["vault_entries_today"] == 1
    assert summary["vault_exits_today"] == 1
    assert summary["people_currently_inside"] == 0

    persons = coord.person_db.list_persons()
    assert len(persons) == 1
    assert persons[0]["person_label"] == "Person 1"
    assert persons[0]["vault_status"] == "OUTSIDE"
    assert persons[0]["entry_count"] == 1
    assert persons[0]["exit_count"] == 1


def test_detection_auto_snap_person_db_storage_and_periodic_recheck(tmp_path) -> None:
    """Verifies: detect person -> snap -> store in vault_persons.db -> recheck (including track ID change & UI)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from datetime import timedelta
    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.views.snapshots_view import SnapshotsView

    app_qt = QApplication.instance() or QApplication([])

    cfg = RuntimeConfig(require_manual_session=True)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.ai.detect_snap_min_frames = 3
    cfg.ai.recheck_interval_seconds = 1.0

    coord = VaultSystemCoordinator(config=cfg)
    coord.person_reid.segmentation_engine = _MockSegmenter()
    coord.person_reid.encoder = _DeterministicEncoder()

    roi2 = ROIConfigSchema(
        camera_id=2,
        roi_type="COMBINED",
        polygon_points=[{"x": 0.30, "y": 0.30}, {"x": 0.45, "y": 0.30}, {"x": 0.45, "y": 0.70}, {"x": 0.30, "y": 0.70}],
        inside_region=[{"x": 0.05, "y": 0.70}, {"x": 0.95, "y": 0.70}, {"x": 0.95, "y": 0.98}, {"x": 0.05, "y": 0.98}],
        outside_region=[{"x": 0.05, "y": 0.02}, {"x": 0.95, "y": 0.02}, {"x": 0.95, "y": 0.30}, {"x": 0.05, "y": 0.30}],
        outer_line={"name": "OUTER_LINE", "x1": 0.30, "y1": 0.35, "x2": 0.45, "y2": 0.35, "direction_dx": 0.0, "direction_dy": 1.0},
        inner_line={"name": "INNER_LINE", "x1": 0.30, "y1": 0.68, "x2": 0.45, "y2": 0.68, "direction_dx": 0.0, "direction_dy": 1.0},
    )
    coord.polygon_manager.save_full_roi_config(roi2)
    coord.start_monitoring_session(name="Detection Recheck Run")

    bbox = (420.0, 220.0, 520.0, 440.0)
    frm_sharp = _make_person_frame(shirt_bgr=(205, 45, 30), pant_bgr=(25, 25, 25), bbox=(420, 220, 520, 440))
    t0 = datetime(2026, 12, 19, 12, 0, 0)

    coord.workers[2].detector = type("D", (), {"detect": lambda self, _f: []})()

    # Feed 4 frames with person detected inside (Track 11) -> initial_inside + detection snap & store Person 1
    for i in range(4):
        ppl = [TrackedPerson(camera_id=2, track_id=11, bbox=bbox, confidence=0.95)]
        coord.workers[2].tracker_engine.update = lambda _c, _d, _f, _p=ppl: _p
        coord.workers[2].process_single_frame(frm_sharp, "Vault Room", t0 + timedelta(seconds=i * 0.25), now_mono=float(i) * 0.25)

    persons = coord.person_db.list_persons()
    assert len(persons) == 1
    assert persons[0]["person_label"] == "Person 1"
    assert persons[0]["vault_status"] == "INSIDE"
    assert persons[0]["best_snapshot_path"] and os.path.isfile(persons[0]["best_snapshot_path"])
    assert persons[0]["isolated_image_path"] and os.path.isfile(persons[0]["isolated_image_path"])
    first_seen_last = persons[0]["last_detected_at"]

    # Simulate periodic recheck when Track ID switches from 11 -> 55 for the same person
    with coord.person_reid._lock:
        for d in coord.person_reid._detect_states.values():
            d.last_recheck_mono = 0.0
    for i in range(4):
        ppl = [TrackedPerson(camera_id=2, track_id=55, bbox=bbox, confidence=0.94)]
        coord.workers[2].tracker_engine.update = lambda _c, _d, _f, _p=ppl: _p
        coord.workers[2].process_single_frame(frm_sharp, "Vault Room", t0 + timedelta(seconds=5.0 + i * 0.35), now_mono=5.0 + float(i) * 0.35)

    # Recheck must recognize Track 55 as Person 1 without creating a duplicate Person 2
    persons_after = coord.person_db.list_persons()
    assert len(persons_after) == 1
    assert persons_after[0]["last_detected_at"] > first_seen_last
    track_info = coord.person_reid.get_person_for_track(2, 55)
    assert track_info is not None and track_info["person_label"] == "Person 1"

    # Snapshot Gallery shows detection snapshots in Tab 1 (All Snapshots) & Person Cards + Detail in Tab 2 (Persons)
    gallery = SnapshotsView(coord)
    gallery.refresh_gallery()
    assert gallery.tabs.count() == 2
    assert gallery.gallery_list.count() >= 1
    assert "PERSON DETECTED" in gallery.gallery_list.item(0).text()
    assert len(gallery._person_cards) == 1
    gallery.open_person_profile(1)
    assert "Person 1" in gallery.detail_title_lbl.text()
    assert gallery.obs_history_table.rowCount() >= 2
    assert gallery.cmp_verdict_lbl.text() == "MATCH"
    gallery.close()
    app_qt.processEvents()


def test_cross_camera_observations_and_side_by_side_image_comparison(tmp_path) -> None:
    """Verifies persistent `persons`, `person_observations`, `person_events`, cross-cam matching, and MATCH/NO MATCH compare."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import sqlite3
    from datetime import timedelta
    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.views.snapshots_view import SnapshotsView

    app_qt = QApplication.instance() or QApplication([])

    cfg = RuntimeConfig(require_manual_session=True)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"
    cfg.ai.detect_snap_min_frames = 2

    coord = VaultSystemCoordinator(config=cfg)
    coord.person_reid.segmentation_engine = _MockSegmenter()
    coord.person_reid.encoder = _DeterministicEncoder()
    coord.start_monitoring_session(name="Cross Cam & Compare")

    t0 = datetime(2026, 12, 19, 13, 0, 0)
    bbox = (240.0, 80.0, 380.0, 420.0)
    f_p1 = _make_person_frame(shirt_bgr=(205, 45, 30), pant_bgr=(25, 25, 25), bbox=(240, 80, 380, 420))
    f_p2 = _make_person_frame(shirt_bgr=(35, 200, 40), pant_bgr=(160, 160, 165), bbox=(240, 80, 380, 420))

    # 1. Person 1 spotted on Outside Room Camera (Cam 1)
    out_cam1 = coord.person_reid.register_detected_person(
        camera_id=1, camera_name="Outside Room", track_id=10, bbox=bbox, frame_bgr=f_p1, timestamp=t0,
        confidence=0.95, run_id=1,
    )
    assert out_cam1 is not None and out_cam1.person_label == "Person 1"

    # 2. Same Person 1 spotted on Inside Vault Camera (Cam 2) with different Track ID -> cross-camera MATCH!
    out_cam2 = coord.person_reid.register_detected_person(
        camera_id=2, camera_name="Inside Vault", track_id=44, bbox=bbox, frame_bgr=f_p1,
        timestamp=t0 + timedelta(seconds=5), confidence=0.96, run_id=1,
    )
    assert out_cam2 is not None and out_cam2.person_label == "Person 1"
    assert out_cam2.verification_status == "MATCHED_EXISTING"

    # 3. Different Person 2 spotted on Inside Vault Camera -> creates Person 2
    out_p2 = coord.person_reid.register_detected_person(
        camera_id=2, camera_name="Inside Vault", track_id=77, bbox=bbox, frame_bgr=f_p2,
        timestamp=t0 + timedelta(seconds=10), confidence=0.95, run_id=1,
    )
    assert out_p2 is not None and out_p2.person_label == "Person 2"

    # Verify DB schema has `persons`, `person_observations`, `person_events` with linked metadata & bbox
    conn = sqlite3.connect(cfg.paths.resolve_person_db_path())
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"persons", "person_observations", "person_events"}.issubset(tables)
    conn.close()

    p1_obs = coord.person_db.list_person_observations(person_id=1, include_embedding=True)
    p2_obs = coord.person_db.list_person_observations(person_id=2, include_embedding=True)
    assert len(p1_obs) == 2 and {o["camera_id"] for o in p1_obs} == {1, 2}
    assert all(len(o["bbox"]) == 4 and o["segmented_image"] and o["segmentation_mask"] for o in p1_obs)
    assert len(p2_obs) == 1

    # API /compare & /observations
    api = create_app(coordinator=coord, auto_start_workers=False)
    with TestClient(api) as client:
        all_obs = client.get("/api/observations").json()
        assert len(all_obs) == 3

        cmp_match = client.get(
            f"/api/compare?left_obs_id={p1_obs[0]['observation_id']}&right_obs_id={p1_obs[1]['observation_id']}"
        ).json()
        assert cmp_match["verdict"] == "MATCH"
        assert cmp_match["osnet_similarity"] >= 0.78
        assert cmp_match["upper_match"] is True and cmp_match["lower_match"] is True

        cmp_nomatch = client.get(
            f"/api/compare?left_obs_id={p1_obs[0]['observation_id']}&right_obs_id={p2_obs[0]['observation_id']}"
        ).json()
        assert cmp_nomatch["verdict"] == "NO MATCH"

    # UI: Snapshot Gallery -> Persons Tab -> Profile -> Presets & Manual Side-by-Side Compare
    view = SnapshotsView(coord)
    view.refresh_gallery()
    assert len(view._person_cards) == 2
    view.open_person_profile(1)
    assert view.prev_snaps_list.count() == 2

    view._apply_cmp_preset("in_out")
    assert view.cmp_verdict_lbl.text() == "MATCH"

    # Manually select Person 2 observation on right combo -> flips verdict to NO MATCH
    r_p2_idx = view.cmp_right_combo.findData(p2_obs[0]["observation_id"])
    assert r_p2_idx >= 0
    view.cmp_right_combo.setCurrentIndex(r_p2_idx)
    assert view.cmp_verdict_lbl.text() == "NO MATCH"
    view.close()
    app_qt.processEvents()
