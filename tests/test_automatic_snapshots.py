from datetime import datetime, timedelta
from pathlib import Path
import cv2
import numpy as np
import pytest

from test_occupancy_and_alerts import _make_coord
from vault_monitor.models.schemas import (ROIConfigSchema, VirtualLineSchema, PolygonPoint,
                                           TrackedPerson, CrossingState)


def rectangle(left, top, right, bottom):
    return [PolygonPoint(x=x,y=y) for x,y in
            ((left,top),(right,top),(right,bottom),(left,bottom))]


@pytest.mark.parametrize("cam", [1,2])
def test_live_counts_and_doorway_snapshot_pixels(tmp_path, cam):
    coord = _make_coord(tmp_path)
    worker = coord.workers[cam]
    worker.detector = type("Detector", (), {"detect": lambda self,frame: []})()
    cfg = ROIConfigSchema(camera_id=cam,roi_type="COMBINED",
        polygon_points=rectangle(.25,.32,.75,.68),
        outside_region=rectangle(0,0,1,.32),inside_region=rectangle(0,.68,1,1),
        outer_line=VirtualLineSchema(name="OUTER_LINE",x1=.25,y1=.35,x2=.75,y2=.35),
        inner_line=VirtualLineSchema(name="INNER_LINE",x1=.25,y1=.65,x2=.75,y2=.65))
    coord.polygon_manager.save_full_roi_config(cfg)
    coord.event_manager.registries[cam].encode = lambda crop: (np.ones(1), np.ones(1), "Blue")
    ts = datetime.utcnow()
    key = "outside_room_occupancy" if cam==1 else "vault_visual_count"
    for i,y in enumerate([100,120,200,140,110,210,260,365,390,300,220,130,110]):
        person = TrackedPerson(cam,11,(160,max(0,y-200),240,y),.96)
        worker.tracker_engine.update = lambda *args: [person]
        frame = np.full((480,400,3), i+1, np.uint8)
        worker.process_single_frame(frame,"Door",ts+timedelta(seconds=i*.2),i*.2)
        frame.fill(255)
        summary = coord.occupancy_engine.get_summary()
        assert summary[key] == int(y<=153 if cam==1 else y>=327)
        if i<8:
            assert not coord.db.list_snapshots()
        if i==8:
            assert summary["people_currently_inside"] == int(cam==2)
    prefix = "outside" if cam==1 else "vault"
    assert summary[prefix+"_entries_today"] == summary[prefix+"_exits_today"] == 1
    assert summary["people_currently_inside"] == 0
    snaps = sorted(coord.db.list_snapshots(),key=lambda s:s.id)
    assert len(snaps)==2
    for snap, pixel in zip(snaps,(6,10)):
        assert Path(snap.file_path).is_file()
        assert coord.db.get_event(snap.event_id).snapshot_path == snap.file_path
        assert np.all(cv2.imread(snap.file_path)==pixel)
        meta = coord.snapshot_manager.read_snapshot_metadata(snap.file_path)
        assert meta["FrameTimestamp"] == (ts+timedelta(seconds=(pixel-1)*.2)).isoformat()
        assert meta["Timestamp"] == snap.timestamp.isoformat()
    if cam==2:
        assert snaps[0].session_id is not None
        assert snaps[0].session_id == snaps[1].session_id


def test_late_track_birth_does_not_create_entry_or_session(tmp_path):
    coord = _make_coord(tmp_path)
    mgr = coord.event_manager
    mgr.registries[2].encode = lambda crop: (np.ones(1), np.ones(1), "Blue")
    frame = np.ones((200,200,3),np.uint8)
    for t in (0,10,11,12):
        people = [TrackedPerson(2,12,(10,10,110,160),.95,crossing_state=CrossingState.INSIDE)] if t else []
        mgr.process_people(2,"Vault",people,frame,t,datetime.utcnow(),[],None,True)
    assert not coord.db.list_sessions()
    assert not coord.db.list_events()
