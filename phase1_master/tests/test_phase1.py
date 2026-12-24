"""Deterministic software tests. Synthetic frames are test inputs, not camera validation."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from vault_monitor.phase1.config import Phase1Config, DISABLED_FEATURES
from vault_monitor.phase1.storage import Store
from vault_monitor.phase1.session import SessionManager
from vault_monitor.phase1.capture import CaptureManager, Detection, CaptureModels
from vault_monitor.phase1.geometry import Crossing
from vault_monitor.phase1.reports import ReportGenerator
from vault_monitor.security import CredentialCipher


class Clock:
    def __init__(self): self.value = 100.0
    def __call__(self): return self.value
    def advance(self, seconds): self.value += seconds


@pytest.fixture
def rig(tmp_path):
    cfg = Phase1Config(confirm_seconds=.1, entrance_frames=2, crossing_frames=2, capture_frames=2,
                       empty_seconds=1, cancel_seconds=1, entry_timeout=1, capture_timeout=10,
                       entrance_roi=[(0,0),(1,0),(1,1),(0,1)],
                       presentation_roi=[(0,0),(1,0),(1,1),(0,1)],
                       outside_zone=[(0,0),(.3,0),(.3,1),(0,1)],
                       door_roi=[(.3,0),(.6,0),(.6,1),(.3,1)],
                       inside_zone=[(.6,0),(1,0),(1,1),(.6,1)])
    store = Store(tmp_path/'vault.db', tmp_path/'sessions', CredentialCipher(tmp_path/'key'))
    clock = Clock()
    manager = SessionManager(store, cfg, clock)
    frame = np.random.default_rng(42).integers(0,256,(400,400,3),dtype=np.uint8)
    yield manager, cfg, clock, store, frame
    store.close()


def person(track=1, bbox=(.1,.05,.9,.95)):
    return dict(track_id=track, bbox=bbox, confidence=.95)


def arrive(rig, count=1):
    m,c,t,store,frame = rig
    people = [person(i+1, (i/count+.02,.05,(i+1)/count-.02,.95)) for i in range(count)]
    m.entrance(people);t.advance(.11);m.entrance(people)
    return people


def complete(rig, pid="P1", kind=None):
    m,c,t,store,frame = rig
    for field in ([kind] if kind else ["id_card","face"]):
        assert m.capture(pid,field,frame[20:120,20:120],frame,.95,{"status":"ACCEPTED"})


def move(rig, kind, track=10, key=None):
    m,c,t,store,frame = rig
    m.movement(kind,track,key or f"{kind}:{track}:{t()}",frame)


def fresh(rig, inside=0, entrance=0):
    m,c,t,store,frame=rig
    for cid in (c.entrance_camera,c.vault_camera):
        m.health[cid]=True;m.last_frames[cid]=t()
    m.visible[c.entrance_camera]=entrance
    m.vault_frame(inside,set())
    m.tick()


def close(rig):
    fresh(rig);rig[2].advance(1.01);fresh(rig)


def capture_samples(rig, detections):
    m,c,t,store,frame=rig
    people=arrive(rig)
    capture=CaptureManager(m,c)
    p,needed=capture.select(people,{1:"P1"})
    for _ in range(2):
        capture.process(p,detections,needed,frame,t());t.advance(.2)
    return capture


CARD=Detection("id_card",(.35,.45,.65,.7),.99)
FACE=Detection("face",(.32,.09,.55,.27),.99)


def test_01_single_person_success(rig):
    arrive(rig);complete(rig);move(rig,"ENTRY");rig[2].advance(.6);move(rig,"EXIT");close(rig)
    assert rig[0].current is None
    assert rig[0].last_closed["compliance"]=="COMPLIANT"


def test_02_two_individual_captures(rig):
    arrive(rig,2);complete(rig,"P1");complete(rig,"P2")
    assert len(rig[0].current["persons"])==2
    assert all(p["face"] and p["id_card"] for p in rig[0].current["persons"])


def test_03_three_arrivals(rig):
    arrive(rig,3)
    assert [p["id"] for p in rig[0].current["persons"]]==["P1","P2","P3"]


def test_04_card_only_retained(rig):
    capture_samples(rig,[CARD]);p=rig[0].current["persons"][0]
    assert p["id_card"] and p["face"] is None
    assert "face the camera" in rig[0].instruction


def test_05_face_only_retained(rig):
    capture_samples(rig,[FACE]);p=rig[0].current["persons"][0]
    assert p["face"] and p["id_card"] is None
    assert "show your ID card" in rig[0].instruction


def test_06_simultaneous_captures(rig):
    capture_samples(rig,[CARD,FACE]);p=rig[0].current["persons"][0]
    assert p["quality"]=="Capture Completed"


def test_07_blurred_card_rejected(rig):
    m,c,t,s,frame=rig;frame[:]=100
    capture_samples(rig,[CARD])
    assert m.current["persons"][0]["id_card"] is None


def test_08_printed_card_face_rejected(rig):
    printed=Detection("face",(.4,.48,.6,.68),.99)
    capture_samples(rig,[CARD,printed])
    assert rig[0].current["persons"][0]["face"] is None


def test_09_entry_without_card(rig):
    arrive(rig);complete(rig,kind="face");move(rig,"ENTRY")
    assert any(a["code"].startswith("MISSED:id_card") for a in rig[0].current["alerts"])
    assert rig[0].current["occupancy"]==1


def test_10_entry_without_face(rig):
    arrive(rig);complete(rig,kind="id_card");move(rig,"ENTRY")
    assert any(a["code"].startswith("MISSED:face") for a in rig[0].current["alerts"])


def test_11_remaining_person_timeout(rig):
    arrive(rig,2);move(rig,"ENTRY");rig[2].advance(1.1);fresh(rig,1)
    assert any(a["code"]=="COUNT_DISCREPANCY" for a in rig[0].current["alerts"])


def test_12_additional_entry(rig):
    arrive(rig);move(rig,"ENTRY",10);move(rig,"ENTRY",11)
    assert any(a["code"]=="ADDITIONAL_PERSON" for a in rig[0].current["alerts"])


def test_13_line_jitter_no_events(rig):
    cfg=rig[1].model_copy(update={"crossing_mode":"line","crossing_line":[(.5,0),(.5,1)]})
    crossing=Crossing(cfg)
    for n,x in enumerate([.49,.5,.51,.49,.51]*10):
        assert crossing.observe(1,(x-.01,.1,x+.01,.8),n*.1) is None


def passage(crossing,tid,xs,start=100):
    events=[]
    for n,x in enumerate(xs):
        result=crossing.observe(tid,(x-.03,.1,x+.03,.8),start+n*.3)
        if result:events.append(result[0])
    return events


def test_14_immediate_return(rig):
    assert passage(Crossing(rig[1]),1,[.15,.15,.45,.8,.8,.45,.15,.15])==["ENTRY","EXIT"]


def test_15_simultaneous_crossings(rig):
    crossing=Crossing(rig[1]);results=[]
    for n,x in enumerate([.15,.15,.45,.8,.8]):
        for tid in (1,2):
            result=crossing.observe(tid,(x-.03,.1,x+.03,.8),100+n*.3)
            if result:results.append(result[0])
    assert results==["ENTRY","ENTRY"]


def test_16_occlusion_preserves_occupancy(rig):
    arrive(rig);move(rig,"ENTRY");rig[2].advance(3);fresh(rig,0)
    assert rig[0].current["occupancy"]==1
    assert rig[0].current["visits"][0]["reliable"] is False


def test_17_tracker_change_conservative_reuse(rig):
    people=arrive(rig);p=dict(people[0],track_id=22)
    rig[0].entrance([p]);rig[2].advance(.11);rig[0].entrance([p])
    assert len(rig[0].current["persons"])==1
    assert rig[0].current["blocking"]


def test_18_partial_exit(rig):
    arrive(rig,2);move(rig,"ENTRY",10);move(rig,"ENTRY",11);move(rig,"EXIT",10)
    assert rig[0].current["occupancy"]==1
    assert rig[0].current["state"]=="EXIT_IN_PROGRESS"


def test_19_all_exit_auto_close(rig):
    arrive(rig,2);complete(rig,"P1");complete(rig,"P2")
    for tid in (10,11):move(rig,"ENTRY",tid)
    for tid in (10,11):move(rig,"EXIT",tid)
    close(rig)
    assert rig[0].last_closed["entries"]==rig[0].last_closed["exits"]==2


def test_20_no_entry_cancellation(rig):
    arrive(rig);complete(rig);close(rig)
    assert rig[0].last_closed["state"]=="SESSION_CANCELLED"
    assert rig[0].last_closed["compliance"]=="NOT APPLICABLE"


def test_21_disconnect_blocks_closure(rig):
    arrive(rig);move(rig,"ENTRY");move(rig,"EXIT");fresh(rig)
    rig[0].health_changed(2,False);rig[2].advance(5);rig[0].tick()
    assert rig[0].current and rig[0].current["blocking"]


def test_22_reconnect_preserves_review(rig):
    arrive(rig);rig[0].health_changed(2,True);rig[0].health_changed(2,False);rig[0].health_changed(2,True)
    assert rig[0].health[2]
    assert "CAMERA_2" in rig[0].current["blocking"]


def test_23_restart_recovers_active_record(rig):
    arrive(rig);move(rig,"ENTRY");sid=rig[0].current["id"]
    restored=SessionManager(rig[3],rig[1],rig[2])
    assert restored.current["id"]==sid and restored.current["occupancy"]==1
    assert "RESTART" in restored.current["blocking"]


def test_24_already_inside_at_startup(rig):
    rig[0].vault_frame(1,{99})
    assert rig[0].current["occupancy"]==0
    assert "UNKNOWN_INITIAL_OCCUPANCY" in rig[0].current["blocking"]


def test_25_consecutive_sessions_unique(rig):
    arrive(rig);move(rig,"ENTRY");move(rig,"EXIT");close(rig)
    sid=rig[0].last_closed["id"];arrive(rig)
    assert rig[0].current["id"]!=sid
    assert len(rig[3].history())==2


def test_26_missed_entry_or_exit(rig):
    move(rig,"EXIT",99)
    assert "UNMATCHED_EXIT" in rig[0].current["blocking"]
    assert rig[0].current["exits"]==1


def test_27_completed_noncompliant(rig):
    arrive(rig);move(rig,"ENTRY");move(rig,"EXIT");close(rig)
    assert rig[0].last_closed["state"]=="SESSION_COMPLETED"
    assert rig[0].last_closed["compliance"]=="NON-COMPLIANT"


def test_28_reentry_cancels_empty_confirmation(rig):
    arrive(rig);move(rig,"ENTRY");move(rig,"EXIT");fresh(rig);rig[2].advance(.6);move(rig,"ENTRY",11);fresh(rig,1)
    assert rig[0].current and rig[0].current["occupancy"]==1
    assert rig[0].empty_since is None


def test_29_report_during_next_session(rig):
    arrive(rig);complete(rig);move(rig,"ENTRY");move(rig,"EXIT");close(rig)
    completed=rig[0].last_closed;arrive(rig)
    reports=ReportGenerator(rig[3])
    reports.submit(completed)
    deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        record=rig[3].get(completed["id"])
        if record["report_status"] in ("READY","FAILED"):break
        time.sleep(.05)
    reports.close()
    assert record["report_status"]=="READY"
    assert rig[3].read(record["report"],"test").startswith(b"%PDF")
    assert rig[0].current["id"]!=completed["id"]


def test_30_two_people_presenting_wait(rig):
    people=arrive(rig,2);capture=CaptureManager(rig[0],rig[1])
    selected,needed=capture.select(people,{1:"P1",2:"P2"})
    assert selected is None and needed==set()
    assert "one person" in capture.message


def test_movement_idempotency_even_after_close(rig):
    arrive(rig);move(rig,"ENTRY",key="entry-1");move(rig,"ENTRY",key="entry-1")
    assert rig[0].current["entries"]==1
    move(rig,"EXIT",key="exit-1");close(rig);move(rig,"EXIT",key="exit-1")
    assert rig[0].current is None


def test_retakes_preserve_old_evidence_and_audit(rig):
    arrive(rig);complete(rig);m=rig[0];old=m.current["persons"][0]["face"]["evidence"]
    m.retake("P1","face","operator");complete(rig,kind="face")
    assert m.current["persons"][0]["face"]["evidence"]!=old
    assert rig[3].read(old,"test")[:2]==b'\xff\xd8'


def test_encrypted_evidence_and_traversal(rig):
    arrive(rig);complete(rig);p=rig[0].current["persons"][0]["face"]["evidence"]
    assert not (rig[3].root/p).read_bytes().startswith(b'\xff\xd8')
    with pytest.raises(ValueError):rig[3].read("../key","test")


def test_missing_models_never_claim_ready(rig,tmp_path):
    models=CaptureModels(rig[1],tmp_path)
    assert all(v.startswith("UNAVAILABLE") for v in models.status.values())
    assert models.detect(rig[4],{"face","id_card"})==[]
    assert not any(DISABLED_FEATURES.values())


def test_unknown_track_does_not_invent_duration(rig):
    arrive(rig);move(rig,"ENTRY",10);move(rig,"EXIT",99)
    visit=rig[0].current["visits"][0]
    assert visit["duration"] is None and visit["exit"] is None


def test_single_frame_does_not_create_session(rig):
    rig[0].entrance([person()]);rig[2].advance(1);rig[0].entrance([])
    assert rig[0].current is None


def test_no_crossing_without_door_observation(rig):
    assert passage(Crossing(rig[1]),1,[.15,.15,.8,.8,.8])==[]


def test_stale_frames_cannot_confirm_empty(rig):
    arrive(rig);move(rig,"ENTRY");move(rig,"EXIT");fresh(rig);rig[2].advance(4);rig[0].tick()
    assert rig[0].current is not None


def test_invalid_config_rejected():
    with pytest.raises(ValueError):Phase1Config(entrance_camera=2,vault_camera=2)
    with pytest.raises(ValueError):Phase1Config(entrance_roi=[(0,0),(2,0),(1,1)])
    with pytest.raises(ValueError):Phase1Config(crossing_line=[(.5,.5),(.5,.5)])


def test_durable_sequence_across_manager_restart(rig):
    arrive(rig);sid=rig[0].current["id"];close(rig)
    restored=SessionManager(rig[3],rig[1],rig[2]);restored._start()
    assert int(restored.current["id"].rsplit("-",1)[1])==int(sid.rsplit("-",1)[1])+1


def test_retention_removes_only_finalized_evidence(rig,monkeypatch):
    from datetime import datetime,timezone,timedelta
    old=(datetime.now(timezone.utc)-timedelta(days=100)).isoformat()
    monkeypatch.setattr("vault_monitor.phase1.session.utcnow",lambda:old)
    arrive(rig);complete(rig);closed_id=rig[0].current["id"]
    ref=rig[0].current["persons"][0]["face"]["evidence"];close(rig)
    arrive(rig);complete(rig);active_ref=rig[0].current["persons"][0]["face"]["evidence"]
    rig[3].expire(90)
    assert not (rig[3].root/ref).exists()
    assert (rig[3].root/active_ref).is_file()
    assert rig[3].get(closed_id)["evidence_expired"]
