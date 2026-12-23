"""Comprehensive validation of Section 10 Cross-Camera OSNet Re-ID requirements."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from vault_monitor.ai.live_gallery import Gallery, Sample, describe
from vault_monitor.ai.segmentation import build_isolated_from_mask
from vault_monitor.config import RuntimeConfig
from vault_monitor.model_manager.manager import ModelManager
from vault_monitor.models.schemas import CrossingState, PersonDetection, TrackedPerson
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator


def _textured_person_frame(
    shirt_bgr: tuple[int, int, int],
    pant_bgr: tuple[int, int, int],
    *,
    bbox: tuple[int, int, int, int] = (240, 60, 400, 420),
    bg_brightness: int = 195,
    stripes: bool = False,
    seed: int = 1,
) -> np.ndarray:
    """Create a realistic crisp person frame suitable for real OSNet feature extraction."""
    rng = np.random.default_rng(seed)
    frame = np.full((480, 640, 3), bg_brightness, dtype=np.uint8)
    frame[::20, :] = max(0, bg_brightness - 20)
    frame[:, ::20] = max(0, bg_brightness - 20)

    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) // 2

    # Head
    hy2 = y1 + int(0.18 * h)
    cv2.rectangle(frame, (cx - w // 5, y1 + 4), (cx + w // 5, hy2), (35, 35, 50), -1)
    # Torso / shirt with texture
    sy2 = y1 + int(0.55 * h)
    cv2.rectangle(frame, (x1 + 6, hy2), (x2 - 6, sy2), shirt_bgr, -1)
    patch = frame[hy2 + 4 : sy2 - 4, x1 + 10 : x2 - 10]
    noise = rng.integers(-18, 19, size=patch.shape, dtype=np.int16)
    frame[hy2 + 4 : sy2 - 4, x1 + 10 : x2 - 10] = np.clip(patch.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if stripes:
        for sy in range(hy2 + 6, sy2 - 4, 12):
            cv2.line(frame, (x1 + 8, sy), (x2 - 8, sy), (240, 240, 240), 2)
    # Pants & legs
    py2 = y1 + int(0.92 * h)
    cv2.rectangle(frame, (x1 + 14, sy2), (cx - 4, py2), pant_bgr, -1)
    cv2.rectangle(frame, (cx + 4, sy2), (x2 - 14, py2), pant_bgr, -1)
    # Shoes
    cv2.rectangle(frame, (x1 + 12, py2), (cx - 2, y2 - 2), (25, 25, 25), -1)
    cv2.rectangle(frame, (cx + 2, py2), (x2 - 12, y2 - 2), (25, 25, 25), -1)
    return frame


class _SceneDetectorSegmenter:
    """Deterministic multi-box detector + tight foreground segmenter for scenario tests."""

    def __init__(self) -> None:
        self.boxes: dict[int, list[tuple[int, int, int, int]]] = {1: [], 2: []}
        self.cfg = None

    def set_boxes(self, cam: int, boxes: list[tuple[int, int, int, int]]) -> None:
        self.boxes[cam] = list(boxes)

    def detect(self, frame: np.ndarray) -> list[PersonDetection]:
        return []

    def segment_person(self, frame_bgr: np.ndarray, target_bbox, **_kwargs):
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = [int(round(v)) for v in target_bbox]
        x1c, y1c = max(0, x1 + 4), max(0, y1 + 4)
        x2c, y2c = min(w, x2 - 4), min(h, y2 - 2)
        if x2c > x1c and y2c > y1c:
            mask[y1c:y2c, x1c:x2c] = 255
        return build_isolated_from_mask(frame_bgr, tuple(float(v) for v in target_bbox), mask)


def _make_osnet_system(tmp_path: Path):
    cfg = RuntimeConfig(require_manual_session=True)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"

    coord = VaultSystemCoordinator(config=cfg)
    coord.enable_cross_camera_identity()
    mm = ModelManager(coord)
    coord.model_manager = mm
    seg_stub = _SceneDetectorSegmenter()
    coord.person_reid.segmentation_engine = seg_stub
    # Keep real OSNet encoder from ModelManager while allowing deterministic tracked boxes per test frame
    bundle = mm.active
    assert bundle is not None and "reid" in bundle.models
    return coord, mm, bundle


def _feed_direct(coord: VaultSystemCoordinator, mm: ModelManager, cam: int, frame: np.ndarray,
                 tracks: list[tuple[int, tuple[int, int, int, int]]], ts: datetime,
                 *, run_id: int | None):
    tracked = [
        TrackedPerson(camera_id=cam, track_id=tid, bbox=tuple(float(v) for v in box), confidence=0.96)
        for tid, box in tracks
    ]
    # Drive Gallery.process + observe_frame with real OSNet backend + mask segmenter
    orig_seg = coord.person_reid.segmentation_engine
    assert coord.person_reid.cross_camera is not None
    mm.active.local.skip = False
    coord.person_reid.cross_camera.runtime = type(
        "_RT", (), {"cfg": mm.active.cfg, "local": mm.active.local, "segment_person": orig_seg.segment_person, "measure": mm.active.measure}
    )()
    coord.person_reid.observe_frame(cam, tracked, frame, ts, camera_name=f"Camera {cam}",
                                    allow_detection_capture=True, run_id=run_id)
    coord.person_reid.apply_live_identities(cam, tracked, run_id=run_id)
    return tracked


def _cleanup_system(coord: VaultSystemCoordinator, mm: ModelManager) -> None:
    if coord._active_run is not None:
        coord.stop_monitoring_session()
    coord.person_reid.stop_async_worker()
    if coord.person_reid.cross_camera is not None:
        coord.person_reid.cross_camera.db.close()
    mm.close()
    for h in list(mm.registry.log.handlers):
        h.close()
        mm.registry.log.removeHandler(h)


def test_scenarios_1_to_9_with_real_osnet_pipeline(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Validate all 9 Section 10 Re-ID test cases through real ModelManager + osnet_x0_5.onnx + SessionLabels."""
    coord, mm, _bundle = _make_osnet_system(tmp_path)
    try:
        caplog.set_level(logging.INFO, logger="vault_monitor.ai.live_gallery")
        r1 = coord.start_monitoring_session(name="Shift A")
        t0 = datetime(2026, 12, 22, 10, 0, 0)

        # Frames for distinct people: Person 1 (Blue Striped), Person 2 (Red Solid), Person 3 (Dark Blue slightly similar)
        box_a = (200, 60, 340, 420)
        box_b = (380, 70, 510, 420)
        f_p1_c1 = _textured_person_frame((210, 60, 30), (25, 25, 25), bbox=box_a, bg_brightness=185, stripes=True, seed=11)
        # Camera 2 simulated brightness/scale shift + slightly shifted bbox for Person 1
        box_p1_c2 = (170, 75, 295, 415)
        f_p1_c2 = _textured_person_frame((215, 70, 38), (30, 30, 35), bbox=box_p1_c2, bg_brightness=215, stripes=True, seed=11)
        # Distinct Person 2 (Bright Green + Light Khaki)
        f_p2_c1 = _textured_person_frame((35, 200, 45), (165, 185, 200), bbox=box_b, bg_brightness=185, stripes=False, seed=22)

        # --- Test 1: One person enters Camera 1 -> Assign Person 1 ---
        for i in range(4):
            tr = _feed_direct(coord, mm, 1, f_p1_c1, [(7, box_a)], t0 + timedelta(seconds=i * 0.25), run_id=r1.id)
        assert tr[0].identity_label == "Person 1"
        assert "Person 1 Identified" in tr[0].activity_message

        # Verify diagnostic logs contain required fields
        assert any("[REID_DIAG] cam=1 track=7 selected=Person 1" in rec.message and "latency_ms=" in rec.message for rec in caplog.records)

        # --- Test 2: Same person appears on Camera 2 with different track ID -> Retain Person 1 ---
        for i in range(4):
            tr2 = _feed_direct(coord, mm, 2, f_p1_c2, [(12, box_p1_c2)], t0 + timedelta(seconds=2.0 + i * 0.25), run_id=r1.id)
        assert tr2[0].identity_label == "Person 1"
        assert "Person 1 Identified" in tr2[0].activity_message
        assert len(coord.person_reid.cross_camera.profiles) == 1

        # --- Test 3: Different person enters -> Assign Person 2 ---
        for i in range(4):
            tr_p2 = _feed_direct(coord, mm, 1, f_p2_c1, [(21, box_b)], t0 + timedelta(seconds=4.0 + i * 0.25), run_id=r1.id)
        assert tr_p2[0].identity_label == "Person 2"
        assert len(coord.person_reid.cross_camera.profiles) == 2

        # --- Test 4: Same person temporarily disappears (missed 2 frames < 2.5s) -> Retain identity association ---
        _feed_direct(coord, mm, 1, f_p1_c1, [], t0 + timedelta(seconds=5.5), run_id=r1.id)
        tr_rec_same = _feed_direct(coord, mm, 1, f_p1_c1, [(7, box_a)], t0 + timedelta(seconds=6.2), run_id=r1.id)
        assert tr_rec_same[0].identity_label == "Person 1"

        # --- Test 5: Same person reappears later under NEW local track ID -> Recover previous identity ---
        for i in range(4):
            tr_reid = _feed_direct(coord, mm, 1, f_p1_c1, [(99, box_a)], t0 + timedelta(seconds=10.0 + i * 0.25), run_id=r1.id)
        assert tr_reid[0].identity_label == "Person 1"
        assert len(coord.person_reid.cross_camera.profiles) == 2

        # --- Test 6: Two people appear simultaneously -> Maintain separate identities ---
        f_both = _textured_person_frame((210, 60, 30), (25, 25, 25), bbox=box_a, bg_brightness=185, stripes=True, seed=11)
        # Paint Person 2 onto same combined frame cleanly
        f_p2_src = _textured_person_frame((35, 200, 45), (165, 185, 200), bbox=box_b, bg_brightness=185, stripes=False, seed=22)
        f_both[:, box_b[0] - 5 : box_b[2] + 5] = f_p2_src[:, box_b[0] - 5 : box_b[2] + 5]
        for i in range(4):
            tr_both = _feed_direct(coord, mm, 1, f_both, [(101, box_a), (102, box_b)], t0 + timedelta(seconds=13.0 + i * 0.25), run_id=r1.id)
        assert tr_both[0].identity_label == "Person 1"
        assert tr_both[1].identity_label == "Person 2"

        # --- Test 9: New monitoring session -> Start a fresh identity database ---
        coord.stop_monitoring_session()
        r2 = coord.start_monitoring_session(name="Shift B")
        assert len(coord.person_reid.cross_camera.profiles) == 0
        # Person 2's outfit entering first in Shift B must start freshly as Person 1 in Shift B
        for i in range(4):
            tr_s2 = _feed_direct(coord, mm, 1, f_p2_c1, [(1, box_b)], t0 + timedelta(seconds=30.0 + i * 0.25), run_id=r2.id)
        assert tr_s2[0].identity_label == "Person 1"
    finally:
        _cleanup_system(coord, mm)


def test_scenario_7_and_8_similar_clothing_no_merge_and_camera_transition(tmp_path: Path) -> None:
    """Validate Scenario 7 (avoid merging similar clothing) & Scenario 8 (appearance + transition matching)."""
    db = Gallery(tmp_path / "gallery.db", accept=0.66, margin=0.045, novel=0.59)
    try:
        db.runtime = type("_RT", (), {"cfg": type("_C", (), {
            "references": 4, "observations": 3, "confirm_seconds": 20.0, "confidence": 0.45, "extract": True, "unknown": "Unknown"
        })()})()
        db.outside_ids = {1}
        t0 = datetime(2026, 12, 22, 11, 0, 0)

        v1 = np.zeros(512, dtype=np.float32); v1[0] = 1.0
        # Ambiguous / similar dark-blue clothing track scoring 0.635 (< 0.66 accept, >= 0.59 novel)
        v_sim = np.zeros(512, dtype=np.float32); v_sim[0] = 0.642; v_sim[1] = np.sqrt(1.0 - 0.642 ** 2)
        s1 = Sample(v1, np.ones((120, 50, 3), np.uint8), {"upper_body": {"shirt_colour": "Dark Blue"}}, (v1, np.ones(1), "Dark Blue"))
        s_sim = Sample(v_sim, np.ones((120, 50, 3), np.uint8), {"upper_body": {"shirt_colour": "Dark Blue"}}, (v_sim, np.ones(1), "Dark Blue"))

        # Enroll Person 1 on Cam 1
        for i in range(4):
            ans = db.observe(1, {10: Sample(s1.vector.copy(), s1.image, s1.attributes, s1.encoded)},
                             (t0 + timedelta(seconds=i * 0.2)).isoformat(), captured=t0 + timedelta(seconds=i * 0.2))
        assert ans[10][0] == 1

        # Scenario 7: Similar-looking person enters simultaneously on Cam 1 track 11 (< 0.66, ambiguous >= 0.64) -> NEVER merges into Person 1
        for i in range(6):
            ts = t0 + timedelta(seconds=1.0 + i * 0.2)
            ans_sim = db.observe(1, {10: Sample(s1.vector.copy(), s1.image, s1.attributes, s1.encoded),
                                     11: Sample(s_sim.vector.copy(), s_sim.image, s_sim.attributes, s_sim.encoded)},
                                 ts.isoformat(), captured=ts)
        assert ans_sim[10][0] == 1
        assert ans_sim[11][0] != 1  # Never falsely merged into Person 1

        # Scenario 8: Camera transition evidence (Cam 1 -> Cam 2 within 15s, in transition band 0.615 in [0.60, 0.66), matching hue)
        v_trans = np.zeros(512, dtype=np.float32); v_trans[0] = 0.625; v_trans[2] = np.sqrt(1.0 - 0.625 ** 2)
        s_trans = Sample(v_trans, np.ones((120, 50, 3), np.uint8), {"upper_body": {"shirt_colour": "Dark Blue"}}, (v_trans, np.ones(1), "Dark Blue"))
        for i in range(3):
            ts = t0 + timedelta(seconds=4.0 + i * 0.2)
            ans_c2 = db.observe(2, {25: Sample(s_trans.vector.copy(), s_trans.image, s_trans.attributes, s_trans.encoded)},
                                ts.isoformat(), captured=ts)
        assert ans_c2[25][0] == 1  # Matched using appearance + transition evidence!

        # Contradictory shirt colour on transition must NOT force match even in transition band
        s_contradict = Sample(v_trans, np.ones((120, 50, 3), np.uint8), {"upper_body": {"shirt_colour": "White"}}, (v_trans, np.ones(1), "White"))
        for i in range(3):
            ts = t0 + timedelta(seconds=6.0 + i * 0.2)
            ans_bad = db.observe(2, {26: Sample(s_contradict.vector.copy(), s_contradict.image, s_contradict.attributes, s_contradict.encoded)},
                                 ts.isoformat(), captured=ts)
        assert ans_bad[26][0] is None
    finally:
        db.db.close()


def test_async_reid_worker_nonblocking_and_live_preview_statuses(tmp_path: Path) -> None:
    """Verify live async OSNet dispatch does not block preview frames and emits all Section 6 UI statuses."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.widgets.video_canvas import VideoCanvas

    coord, mm, _ = _make_osnet_system(tmp_path)
    try:
        # Inject slow stub encoder (150ms) to prove enqueue_observe_frame does NOT block preview loop
        def _slow_enc(crop, mask=None):
            time.sleep(0.12)
            v = np.zeros(512, dtype=np.float32); v[0] = 1.0
            return v, np.ones(16, dtype=np.float32), "Blue"

        coord.person_reid.encoder = _slow_enc
        r1 = coord.start_monitoring_session(name="Async Check")
        frm = _textured_person_frame((210, 60, 30), (25, 25, 25))
        t0 = datetime.utcnow()
        tracked = [TrackedPerson(1, 5, (240.0, 60.0, 400.0, 420.0), 0.96)]

        # 1. Calling enqueue_observe_frame returns immediately (non-blocking!), while status progresses asynchronously
        wall0 = time.perf_counter()
        coord.person_reid.enqueue_observe_frame(1, tracked, frm, t0, camera_name="Cam 1", allow_detection_capture=True, run_id=r1.id)
        dispatch_ms = (time.perf_counter() - wall0) * 1000.0
        assert dispatch_ms < 50.0  # Faster than 120ms OSNet call -> non-blocking!

        # Drain worker cleanly
        deadline = time.monotonic() + 2.0
        while coord.person_reid._async_pending and time.monotonic() < deadline:
            time.sleep(0.02)

        # 2. Verify all required Section 6 live preview statuses paint cleanly onto VideoCanvas (compact mode)
        app = QApplication.instance() or QApplication([])
        canvas = VideoCanvas()
        canvas._detailed_overlay = False
        image = QImage(640, 480, QImage.Format_RGB32)
        for status_txt, id_lbl in [
            ("Detecting Person", "Unknown"),
            ("Capturing Appearance (2/4)", "Unknown"),
            ("Extracting Features", "Unknown"),
            ("Identifying Person", "Unknown"),
            ("Person 1 Identified", "Person 1"),
            ("Unknown Person", "Unknown"),
            ("Identification Failed", "Unknown"),
        ]:
            p = TrackedPerson(1, 5, (240.0, 60.0, 400.0, 420.0), 0.96, identity_label=id_lbl, activity_message=status_txt)
            canvas.set_frame(frm, tracked=[p])
            rendered = []

            class _Cap(QPainter):
                def drawText(self, rect, flags, text):
                    rendered.append(text)
                    super().drawText(rect, flags, text)

            with _Cap(image) as painter:
                canvas._paint_tracks(painter, QRectF(0, 0, 640, 480))
            assert status_txt in rendered
        canvas.close()
        app.processEvents()
    finally:
        _cleanup_system(coord, mm)


def test_real_camera_1_and_camera_2_snapshots_end_to_end(tmp_path: Path) -> None:
    """When real workspace Camera 1 & Camera 2 snapshot assets exist, validate real-world cross-camera matching."""
    d22 = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "identity_assets" / "2026-12-22"
    c1_files = sorted(d22.glob("det_c1_t21_084*_best.png"))
    c2_files = sorted(d22.glob("det_c2_t2_084*_best.png"))
    if not c1_files or not c2_files:
        pytest.skip("Real site snapshot assets not present")

    cfg = RuntimeConfig(require_manual_session=True)
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.snapshots_dir = cfg.paths.data_dir / "snapshots"
    cfg.paths.db_path = cfg.paths.data_dir / "vault.db"
    cfg.paths.key_path = cfg.paths.data_dir / ".key"

    coord = VaultSystemCoordinator(config=cfg)
    coord.enable_cross_camera_identity()
    mm = ModelManager(coord)
    coord.model_manager = mm
    try:
        r1 = coord.start_monitoring_session(name="Real Snapshot E2E")
        t0 = datetime(2026, 12, 22, 8, 43, 30)
        c1_imgs = [cv2.imread(str(p)) for p in c1_files]
        c2_imgs = [cv2.imread(str(p)) for p in c2_files]
        assert c1_imgs and all(im is not None for im in c1_imgs)
        assert c2_imgs and all(im is not None for im in c2_imgs)

        enrolled_pids: set[str] = set()
        for i in range(16):
            v1 = coord.workers[1].process_single_frame(
                c1_imgs[i % len(c1_imgs)], "Camera 1", t0 + timedelta(seconds=i * 0.2), i * 0.2
            )
            enrolled_pids.update(p.identity_label for p in v1.tracked_persons if p.identity_label.startswith("Person "))
        assert "Person 1" in enrolled_pids and len(enrolled_pids) >= 2

        matched: list[tuple[str, float]] = []
        for i in range(8):
            v2 = coord.workers[2].process_single_frame(
                c2_imgs[i % len(c2_imgs)], "Camera 2", t0 + timedelta(seconds=5.0 + i * 0.2), 5.0 + i * 0.2
            )
            for p in v2.tracked_persons:
                if p.identity_label in enrolled_pids and p.identity_score is not None:
                    matched.append((p.identity_label, float(p.identity_score)))
        assert matched, "Expected Camera 2 person to match enrolled Camera 1 identity"
        assert any(lbl in enrolled_pids and sc >= 0.66 for lbl, sc in matched)
    finally:
        _cleanup_system(coord, mm)
