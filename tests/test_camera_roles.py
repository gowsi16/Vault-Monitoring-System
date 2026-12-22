from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from vault_monitor.config import RuntimeConfig
from vault_monitor.events.camera_rules import CameraRule
from vault_monitor.models.schemas import CameraConfigIn, CameraRole, PersonDetection
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.ui.views.camera_policies import PolicyDialog
from vault_monitor.ui.widgets.person_monitoring_table import build_person_monitoring_rows


class Detector:
    def detect(self, frame):
        return [PersonDetection(bbox=(40., 30., 120., 200.), confidence=.95)]


def system(tmp_path):
    cfg = RuntimeConfig(require_manual_session=True)
    cfg.paths.data_dir = tmp_path
    cfg.paths.snapshots_dir = tmp_path / "snapshots"
    cfg.paths.db_path = tmp_path / "db.sqlite"
    cfg.paths.key_path = tmp_path / ".key"
    return VaultSystemCoordinator(config=cfg, detector_override=Detector())


def test_role_swap_rules_and_run_boundaries(tmp_path):
    s = system(tmp_path)
    s.sync_camera_workers(6)
    with ThreadPoolExecutor(2) as pool:
        first, duplicate = pool.map(lambda _: s.start_monitoring_session(), range(2))
    assert first.id == duplicate.id
    assert s.session_labels.label(first.id, 81) == "Person 1"
    assert s.session_labels.label(first.id, 47) == "Person 2"
    old = dict(s.workers)
    frame = np.zeros((240, 320, 3), np.uint8)
    for worker in old.values():
        worker.process_single_frame(frame, "Demo")
    assert s.occupancy_engine.get_summary()["camera_counts"] == dict.fromkeys(old, 1)
    assert s.occupancy_engine.get_summary()["vault_occupancy"] == 0
    rule = CameraRule(name="Cover", camera=3, role="VAULT_ROOM", condition="Darkness",
                      threshold=20, seconds=1, repetitions=2)
    crowd = rule.model_copy(update={"id": "presence", "name": "Presence",
                                    "condition": "Restricted presence", "threshold": 1})
    s.policies.save([rule, crowd.model_copy(update={"enabled": False})])
    for t in range(3):
        old[3].process_single_frame(frame, "Demo", now_mono=t)
    assert not s.db.list_security_events(run_id=first.id)
    s.camera_manager.save_camera_config(CameraConfigIn(id=3, name="Room", role=CameraRole.VAULT_ROOM))
    s.sync_camera_workers()
    assert all(s.workers[c] is old[c] for c in old if c != 3)
    w = s.workers[3]
    assert w is not old[3] and w.inside_line_engine.camera_id == 3
    for t in range(4):
        w.process_single_frame(frame, "Room", now_mono=t)
    events = s.db.list_security_events(run_id=first.id)
    assert len(events) == 1 and events[0].rule_id == rule.id
    assert Path(events[0].evidence_path).is_file()
    assert events[0].camera_role == "VAULT_ROOM"
    assert len(s.db.list_tampering_events(run_id=first.id)) == 1
    assert s.db.active_alert_count(first.id) == 1
    s.db.update_security_event_status(events[0].id, "False Positive")
    assert s.db.active_alert_count(first.id) == 0
    old[4].snapshot_interval = 10
    old[4].process_single_frame(frame, "Hall", now_mono=4)
    old[4].process_single_frame(frame, "Hall", now_mono=5)
    assert len(s.db.list_snapshots(run_id=first.id, camera_id=4)) == 1
    s.policies.save([crowd, rule.model_copy(update={"enabled": False})])
    for t in range(5, 9):
        w.process_single_frame(frame, "Room", now_mono=t)
    assert len(s.db.list_security_events(run_id=first.id)) == 2
    s.assign_model(3, "Disabled")
    assert not w.process_single_frame(frame, "Room").tracked_persons
    s.assign_model(3, "Original")
    assert w.process_single_frame(frame, "Room").tracked_persons
    s.stop_monitoring_session()
    second = s.start_monitoring_session()
    assert first.id != second.id and not build_person_monitoring_rows(s)
    assert s.session_labels.label(second.id, 47) == "Person 1"
    assert s.session_labels.label(first.id, 47) == "Person 2"
    assert not s.db.list_security_events(run_id=second.id)
    assert len(s.db.list_security_events(run_id=first.id)) == 2
    assert not any(s.occupancy_engine.get_summary()["camera_counts"].values())
    s.stop_monitoring_session()


def test_editor_persistence(tmp_path):
    app = QApplication.instance() or QApplication([])
    s = system(tmp_path)
    for tamper in (True, False):
        dialog = PolicyDialog(s, tamper, None)
        dialog.fields["camera"].setCurrentText("2")
        dialog.save()
        dialog.selector.setCurrentIndex(1)
        assert dialog.fields["enabled"].isChecked()
        dialog.close()
    assert len(system(tmp_path).policies.rules) == 2
    app.processEvents()



def test_live_streams_survive_disconnect_and_role_swap(tmp_path):
    import time
    from vault_monitor.models.schemas import ConnectionStatus

    def wait_for(predicate):
        deadline = time.monotonic() + 12
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(.05)

    s = system(tmp_path)
    s.sync_camera_workers(5)
    for cid, w in s.workers.items():
        s.camera_manager.save_camera_config(CameraConfigIn(
            id=cid, name=f"Camera {cid}", role=w.camera_role,
            rtsp_url=f"sim://camera{cid}", resolution_width=320, resolution_height=240))
    s.start()
    try:
        s.start_monitoring_session()
        counts = lambda: s.occupancy_engine.get_summary()["camera_counts"]
        wait_for(lambda: all(counts().get(cid) == 1 for cid in range(1, 6)))
        s.camera_manager.disconnect_camera(4)
        assert s.camera_manager.get_camera_status(4).connection_status == ConnectionStatus.DISCONNECTED
        wait_for(lambda: counts().get(4) == 0)
        before = s.workers[5]._last_processed_seq
        s.configure_camera(CameraConfigIn(
            id=3, name="Vault", role=CameraRole.VAULT_ROOM, rtsp_url="sim://camera3",
            resolution_width=320, resolution_height=240))
        s.sync_camera_workers()
        wait_for(lambda: s.workers[5]._last_processed_seq > before and counts().get(3) == 1)
        s.camera_manager.connect_camera(4)
        wait_for(lambda: counts().get(4) == 1)
        assert s.occupancy_engine.get_summary()["vault_occupancy"] == 0
        s.stop_monitoring_session()
        assert not any(counts().values())
    finally:
        s.stop()
    assert all(not w._thread or not w._thread.is_alive() for w in s.workers.values())



def test_remapped_doorway_session_history(tmp_path):
    from datetime import datetime, timedelta
    from test_automatic_snapshots import rectangle
    from vault_monitor.models.schemas import ROIConfigSchema, VirtualLineSchema, TrackedPerson
    from vault_monitor.events.analytics_service import ReportsAnalyticsService

    s = system(tmp_path)
    s.sync_camera_workers(4)
    for cid, role in [(1, CameraRole.GENERAL_MONITORING), (2, CameraRole.GENERAL_MONITORING),
                      (3, CameraRole.OUTSIDE_ROOM), (4, CameraRole.VAULT_ROOM)]:
        s.camera_manager.save_camera_config(CameraConfigIn(id=cid, name=f"Cam {cid}", role=role))
    s.sync_camera_workers()
    for cid in [3, 4]:
        s.polygon_manager.save_full_roi_config(ROIConfigSchema(
            camera_id=cid, roi_type="COMBINED", polygon_points=rectangle(.25, .32, .75, .68),
            outside_region=rectangle(0, 0, 1, .32), inside_region=rectangle(0, .68, 1, 1),
            outer_line=VirtualLineSchema(name="OUTER_LINE", x1=.25, y1=.35, x2=.75, y2=.35),
            inner_line=VirtualLineSchema(name="INNER_LINE", x1=.25, y1=.65, x2=.75, y2=.65)))
    first = s.start_monitoring_session()
    # Fixed, consistent appearance samples isolate routing from encoder quality.
    for cid in (3, 4):
        s.event_manager.registries[cid].encode = lambda crop: (np.ones(1), np.ones(1), "Blue")
    ts = datetime.utcnow()
    for i, y in enumerate([100,120,200,140,110,210,260,365,390,300,220,130,110]):
        for cid in [3, 4]:
            person = TrackedPerson(cid, 11, (160, max(0,y-200),240,y), .96)
            s.tracker_engine.update = lambda *args: [person]
            s.workers[cid].process_single_frame(np.full((480,400,3), i+1, np.uint8),
                                                f"Cam {cid}", ts+timedelta(seconds=i*.2), i*.2)
        if i == 8:
            assert s.occupancy_engine.get_summary()["vault_occupancy"] == 1
    assert s.occupancy_engine.get_summary()["vault_occupancy"] == 0
    s.stop_monitoring_session()
    second = s.start_monitoring_session()
    assert build_person_monitoring_rows(s) == []
    reports = ReportsAnalyticsService(s)
    previous = reports.get_session_detail(first.id)
    assert len(previous["snapshots"]) == 4
    assert {snap.camera_id for snap in previous["snapshots"]} == {3, 4}
    assert len(previous["entry_exit_rows"]) == 1
    assert previous["entry_exit_rows"][0]["dwell_seconds"] > 0
    assert not reports.get_session_detail(second.id)["snapshots"]
    s.stop_monitoring_session()
