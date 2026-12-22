import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import json
import time
from datetime import datetime,timedelta

import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS
from vault_monitor.config import RuntimeConfig
from vault_monitor.pipeline.coordinator import VaultSystemCoordinator
from vault_monitor.model_manager.manager import ModelManager
from vault_monitor.model_manager.testing import preview


@pytest.fixture
def manager(tmp_path):
    c = RuntimeConfig(require_manual_session=True)
    c.paths.data_dir = tmp_path
    c.paths.db_path = tmp_path/"monitor.db"
    c.paths.snapshots_dir = tmp_path/"snapshots"
    c.paths.key_path = tmp_path/".key"
    s = VaultSystemCoordinator(config=c)
    s.enable_cross_camera_identity()
    s.model_manager = m = ModelManager(s)
    assert m.active, m.registry.rows()
    yield m
    if s._active_run:
        s.stop_monitoring_session()
    s.person_reid.cross_camera.db.close()


def test_camera_models(manager):
    b = manager.active
    s = manager.system
    frame = cv2.imread(str(ASSETS/"bus.jpg"))
    s.start_monitoring_session()
    with pytest.raises(ValueError):
        manager.action(1,"Deactivate")
    t = datetime.utcnow()
    for i in range(10):
        for cam in (1,2):
            view = s.workers[cam].process_single_frame(frame,"Test",t+timedelta(seconds=i*.25),i*.25)
            assert len(view.tracked_persons)>=2
            assert all(p.class_id==0 and mask.any() for p,mask in b.local.results)
            assert any(p.identity_contours for p in view.tracked_persons)
    assert b.tracker.get_tracker(1) is not b.tracker.get_tracker(2)
    assert all((i,"pipeline") in b.metrics for i in (1,2))
    print(b.metrics)
    v = b.embed(frame)
    assert v.shape==(512,) and np.isclose(v@v,1)
    assert s.person_reid.cross_camera.profiles
    print(s.person_reid.active_identities([]),s.person_reid._track_person_map)
    assert any(cam==2 for cam,tid in s.person_reid._track_person_map)


def test_versions(manager,tmp_path):
    m = manager
    c = m.active.cfg.model_dump()
    bad = tmp_path/"bad.onnx"
    bad.write_bytes(b"invalid")
    v = m.registry.save(dict(c,reid=str(bad)))
    with pytest.raises(Exception):
        m.action(v,"Activate")
    assert m.active.version==1 and m.registry.row(v)["status"]=="Error"
    v = m.registry.save(dict(c,width=64))
    with pytest.raises(ValueError):
        m.action(v,"Activate")
    v = m.registry.save(dict(c,resolution=320))
    m.action(v,"Activate")
    assert m.active.version==v
    m.action(v,"Rollback")
    assert m.active.version==1
    m.action(1,"Deactivate")
    assert not m.active


def test_ui_preview(manager):
    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.views.model_view import ModelView
    app = QApplication.instance() or QApplication([])
    view = ModelView(manager)
    view.path = str(ASSETS/"bus.jpg")
    view.test()
    end = time.monotonic()+15
    ticks = 0
    while not view.actions[0].isEnabled() and time.monotonic()<end:
        app.processEvents()
        time.sleep(.005)
        ticks += 1
    assert ticks>1 and "tracks" in view.results.toPlainText(),view.message.text()
    assert not manager.active.metrics
    view.shutdown()
    view.close()


def test_video_and_similarity(manager,tmp_path):
    video = tmp_path/"clip.avi"
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),5,(480,640))
    frame = cv2.resize(cv2.imread(str(ASSETS/"bus.jpg")),(480,640))
    for _ in range(3):
        writer.write(frame)
    writer.release()
    results=[]
    preview(manager,1,str(video),"Cosine",lambda image,text:results.append(text),lambda:False)
    assert len(results)==3 and "vs first crop" in results[-1]
    assert not manager.active.metrics
    print(manager.active.check)


def test_manager_desktop_and_persistence(manager, tmp_path):
    from PySide6.QtWidgets import QApplication
    from vault_monitor.ui.main_window import VaultMainWindow
    app = QApplication.instance() or QApplication([])
    s = manager.system
    window = VaultMainWindow(s)
    assert window.model_view.table.item(0,2).text()=="Active / Loaded"
    window._tick_data()
    window.close()
    manager.close()
    assert manager.active is None
    assert all(not w.bundle for w in s.workers.values())
    s.model_manager = ModelManager(s)
    assert s.model_manager.active.version == 1
    s.model_manager.close()
