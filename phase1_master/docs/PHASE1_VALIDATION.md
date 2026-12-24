# Phase 1 validation — 24 December 2026

## Method and results

The following 30 numbered tests in `tests/test_phase1.py` execute real session,
geometry, capture-quality and storage code with controlled detections, a fake
monotonic clock and synthetic image inputs. They validate software behavior, not
detection accuracy. No production mock detector or successful-capture fallback was
introduced. Missing real capture models remain unavailable.

| # | Scenario | Expected behavior | Actual automated result |
|---|---|---|---|
| 1 | One person, card and face | Capture, count entry/exit, close COMPLIANT | PASS |
| 2 | Two individual captures | Separate P1/P2 records with both captures | PASS |
| 3 | Three arrive | Three dynamic person records, no two-person cap | PASS |
| 4 | Card only | Save card, leave face pending, request face | PASS |
| 5 | Face only | Save face, leave card pending, request card | PASS |
| 6 | Both visible | Both stable quality crops saved | PASS |
| 7 | Blurred card | Reject crop, keep pending | PASS |
| 8 | Printed face on card | Reject face detection in torso/card area | PASS (geometry/quality test, not liveness validation) |
| 9 | Entry without card | Record missed-card alert; occupancy increments | PASS |
| 10 | Entry without face | Record missed-face alert; monitoring continues | PASS |
| 11 | Two arrive, one enters | Count discrepancy after waiting timeout | PASS |
| 12 | Additional entry | Immediate additional-person alert | PASS |
| 13 | Standing/jitter at line | No directional event in deadband | PASS |
| 14 | Cross and return | Exactly one ENTRY and one EXIT | PASS |
| 15 | Two simultaneous crossings | Independent entries for both tracks | PASS |
| 16 | Occlusion | Preserve occupancy; individual duration becomes uncertain | PASS |
| 17 | Tracker ID changes | Unique recent spatial reuse; no duplicate person; review flag | PASS |
| 18 | One exits, one stays | Occupancy one; active exit monitoring | PASS |
| 19 | Both exit | Balanced counts, empty confirmation, auto-close | PASS |
| 20 | Approach/capture but no entry | Cancel after absence timeout, NOT APPLICABLE | PASS |
| 21 | Camera disconnect | Block automatic closure, retain counts | PASS |
| 22 | Reconnect | Restore camera health, retain unresolved review | PASS |
| 23 | Application restart | Recover same active record/counts, flag downtime | PASS |
| 24 | Already inside at startup | Create review record, do not invent entry | PASS |
| 25 | Consecutive sessions | Separate durable unique IDs | PASS |
| 26 | Missed movement | Unmatched exit creates blocking discrepancy | PASS |
| 27 | SOP violations and final exit | Session COMPLETED, SOP NON-COMPLIANT | PASS |
| 28 | Re-entry before closure | Cancel empty confirmation; occupancy remains active | PASS |
| 29 | Report during next session | Previous encrypted PDF generated independently | PASS |
| 30 | Two presenting together | Wait for one candidate; do not associate captures | PASS |

Additional tests cover replay after closure, encrypted image round-trip, path
traversal rejection, retake history, single-frame suppression, missing models,
uncertain visit timing, missing doorway observations, stale-frame closure prevention,
invalid settings, authentication/roles, cross-origin rejection, history filtering,
review finalization, WebSocket messages, unavailable feeds, static assets, and
headless runtime start/stop without cameras or identity-model initialization.

The pipeline integration test uses controlled detections with **real ByteTrack** and
the production runtime, crossing, session and encrypted recording paths. This is
an automated pipeline test, not a recorded-video or physical-camera test.

## Frontend, API, models and performance

- Python compilation: PASS.
- Final consolidated Phase 1 unit/API/pipeline run: **50 passed**, one existing
  Starlette TestClient deprecation warning, in **27.11 seconds**. This includes
  blackout handling, sequence persistence and finalized-only evidence retention.
- Headless Chromium: PASS for frontend syntax/render, sign-in, live SSE session and
  timeline updates, and settings rendering against a real localhost API server.
  The sandbox initially prevented browser operation; the permitted localhost check
  succeeded. GPU context warnings did not prevent the check.
- WebSocket route: PASS using FastAPI TestClient. The environment lacks optional
  Uvicorn WebSocket transport. `wsproto` was added to requirements; installation
  attempts failed resolving `files.pythonhosted.org`. Browser SSE does not need it.
- Person model: existing local `yolo11n.pt` loaded successfully on CPU with no model
  download. Ten post-warmup 416-pixel inferences on a synthetic blank 1280×720 frame:
  mean **122.23 ms**, p95 **219.22 ms** on this host under concurrent test load.
  This is a smoke benchmark, not detection accuracy, a comparison with the old
  pipeline, a Mini PC benchmark, or proof of sustained dual-camera throughput.
- Acquisition remains on existing independent latest-frame handlers. Inference is
  serialized across the shared model, drops stale frames, and does not block feed
  acquisition. Reports run separately with a bounded queue. No long-running memory
  or real-stream capacity test has been performed.

## Preserved legacy regression results

The full existing suite was attempted and reported failures, then stalled. A second
run with a 40-second stack dump identified a lock wait in
`test_camera_roles.py::test_live_streams_survive_disconnect_and_role_swap`, involving
legacy `person_reid.identity_status`, `live_gallery.process` and
`person_reid.invalidate_camera`. The stalled run was stopped. These modules were
already modified in the working tree before this task and were not edited here.

A separate completed subset covering security/database, polygons/crossing, rules,
snapshot resilience, sessions/reports and occupancy/alerts returned **28 passed,
8 failed**. Failures were:

- Polygon-gated crossing and cross-camera verification expect camera-role behavior
  different from the current legacy coordinator.
- Four snapshot-resilience cases expect an inside crossing engine on a worker that
  currently has no inside engine.
- Two legacy occupancy tests expect identity-independent exit closure/counts that
  the current identity-based legacy path does not produce.

An isolated automatic-snapshot test also failed its legacy live-count assertion
(`0 != 1`). The regression suite is **not green**; these failures are not claimed
fixed by isolating Phase 1. No failing tests were deleted or weakened.

## Recorded-video and physical-camera acceptance

**Not performed.** No representative footage or commissioned physical camera/model
setup was supplied for this work. All 30 scenarios still require recorded-video
and physical acceptance where applicable, especially occlusion, ID handoffs,
printed photographs near the head, simultaneous crossings, backtracking,
disconnection/recovery and sustained consecutive sessions.

Capture adapters cannot be physically validated until the trained card model and
YuNet weights are provided. UNKNOWN door state, encrypted 1-fps time-lapse rather
than full-rate video, conservative review requirements and unverified sustained
hardware throughput are explicit limitations, not completed acceptance criteria.
