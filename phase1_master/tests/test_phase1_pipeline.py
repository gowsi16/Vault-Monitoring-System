import time

import numpy as np

from vault_monitor.config import AppPaths, RuntimeConfig
from vault_monitor.models.schemas import PersonDetection
from vault_monitor.phase1.config import Phase1Config
from vault_monitor.phase1.runtime import Phase1Runtime


class ControlledDetector:
    """Test-only detections exercise real ByteTrack and the production event path."""
    box=(60,60,260,430)
    def detect(self, frame):
        return [PersonDetection(bbox=self.box,confidence=.95)] if self.box else []


def test_dual_camera_processing_without_identity_models(tmp_path):
    detector=ControlledDetector()
    runtime=Phase1Runtime(RuntimeConfig(paths=AppPaths(root=tmp_path)),detector=detector)
    cfg=Phase1Config(confirm_seconds=.1,entrance_frames=2,crossing_frames=2,
                     entrance_roi=[(0,0),(1,0),(1,1),(0,1)],
                     presentation_roi=[(0,0),(1,0),(1,1),(0,1)],
                     outside_zone=[(0,0),(.3,0),(.3,1),(0,1)],
                     door_roi=[(.3,0),(.6,0),(.6,1),(.3,1)],
                     inside_zone=[(.6,0),(1,0),(1,1),(.6,1)],recording_enabled=True)
    runtime.configure(cfg)
    assert runtime._models()
    frame=np.random.default_rng(1).integers(0,255,(480,640,3),dtype=np.uint8)
    try:
        runtime._process(1,frame);time.sleep(.12);runtime._process(1,frame)
        assert len(runtime.sessions.current["persons"])==1
        # Wide, gradual box motion maintains ordinary same-camera ByteTrack continuity.
        for x in [.15,.15,.15]+list(np.arange(.18,.83,.025))+[.83,.83]:
            detector.box=(x*640-60,60,x*640+60,430)
            runtime._process(2,np.roll(frame,int(x*1000),axis=1))
        s=runtime.sessions.current
        assert s["entries"]==1 and s["occupancy"]==1
        assert s["persons"][0]["id"]=="P1"
        assert s["persons"][0]["person_image"]
        assert not (tmp_path/"data/vault_persons.db").exists()
        assert not hasattr(runtime,"person_reid")
        assert list(runtime.store.root.rglob("recordings/**/*.jpg.enc"))
        time.sleep(.55)
        for x in list(np.arange(.8,.13,-.025))+[.15,.15]:
            detector.box=(x*640-60,60,x*640+60,430)
            runtime._process(2,np.roll(frame,int(x*1000),axis=1))
        assert s["exits"]==1 and s["occupancy"]==0
        assert s["compliance"]=="NON-COMPLIANT"  # actual missing captures, never fabricated
    finally:
        runtime.stop()


def test_blackout_is_not_empty_room_evidence(tmp_path):
    detector=ControlledDetector();detector.box=None
    runtime=Phase1Runtime(RuntimeConfig(paths=AppPaths(root=tmp_path)),detector=detector)
    try:
        runtime._models()
        runtime.sessions._start()
        runtime._process(2,np.zeros((480,640,3),dtype=np.uint8))
        assert not runtime.sessions.health[2]
        assert "CAMERA_2" in runtime.sessions.current["blocking"]
    finally:
        runtime.stop()
