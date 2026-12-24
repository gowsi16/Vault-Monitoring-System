# Phase 1 deployment and operation

## What changed

The default launcher serves a local browser dashboard with two feeds, session
summary, instructions, capture thumbnails, chronological SOP events and alerts.
Session History provides ID/date/branch/compliance/alert filters, evidence previews,
PDF downloads and recorded-frame playback. Administration contains camera sources,
resolution/FPS, interactive region drawing and validated workflow/model settings.

The existing camera manager, reconnecting latest-frame acquisition, signal/tamper
quality detector, local YOLO
person detector, ByteTrack, encrypted camera settings, SQLite file and logo are
reused. The identity-dependent legacy coordinator is not imported by the Phase 1
launcher. Its desktop UI and implementations remain accessible with `--legacy`.
No existing models, recordings, configuration or historical tables were deleted.
The repository already contained uncommitted legacy changes; those were preserved.

Disabled Phase 1 features are explicitly reported as false: RFID, face recognition,
face embeddings, OCR, employee verification, ID/live-face comparison and cross-camera
identity. They cannot be enabled through Phase 1 settings. Future integration must
be explicit; the legacy path is not a Phase 1 production mode.

## Install and run

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Headless service (same browser UI):

```powershell
.\.venv\Scripts\python.exe main.py --headless --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765`. On first launch, a random admin token is generated in
`data/.phase1_admin_token` unless `VAULT_ADMIN_TOKEN` is set. Read that file locally
and enter its value into the sign-in form. Do not paste tokens into logs or URLs.
You can provision distinct `VAULT_ADMIN_TOKEN`, `VAULT_OPERATOR_TOKEN` and
`VAULT_VIEWER_TOKEN` environment variables (at least 24 characters each).

| Role | Permissions |
|---|---|
| Viewer | Live feeds, counts, timeline, metadata/history; no saved evidence |
| Operator | Viewer permissions plus saved evidence, PDF, recordings and retakes |
| Administrator | All above plus configuration and interrupted-session finalization |

These are local role credentials, not a named-user directory. Access audits record
the role. Use OS/service account controls and individual-account integration for a
bank production rollout. Browser sessions expire after eight hours; cookies are
HttpOnly and SameSite Strict. HTTPS requests receive Secure cookies. Keep the default
loopback binding; remote use requires a correctly configured TLS reverse proxy.
No cloud evidence uploads are implemented. Live updates use authenticated SSE;
`/ws` is also available when Uvicorn's optional `wsproto` transport is installed.

Windows must restrict the data directory and encryption/token files to the service
account and authorized administrators. POSIX `chmod` is best effort and does not
configure Windows ACLs. Back up the existing encryption key with the database and
encrypted evidence. Losing that key makes stored evidence unreadable.

## Commission cameras and geometry

1. Sign in as admin. Choose the actual entrance and vault camera IDs in settings.
   Phase 1 defaults to **1 = entrance, 2 = vault**, regardless of legacy role labels.
2. Configure actual sources in Administration. Existing sources/settings are reused.
   Phase 1 opens only the selected two camera handlers. Synthetic `sim://` sources
   are rejected. Local recorded video paths are supported for commissioning.
3. Load a camera frame in the region editor. Select the corresponding camera and
   region, click vertices, select **Use drawing**, then **Save configuration**.
   Entrance/presentation/ignored-entrance regions belong to the entrance camera;
   door/inside/outside/restricted/ignored-vault regions belong to the vault camera.
4. Default `crossing_mode: zones` requires observed outside → doorway → inside for
   entry and the reverse for exit. Endpoint confirmations use consecutive frames.
   Regions should be non-overlapping and cover the entire passage. The tracked
   bottom-center point is the reference; camera calibration must account for this.
5. Alternatively select `crossing_mode: line`, draw two endpoints and set
   `entry_side` to +1 or -1. Entry is movement toward that side of the directed line;
   exit is the reverse. The line is finite, with configurable deadband, consecutive
   confirmation frames and cooldown. Configure the inside zone in both modes.
6. Verify direction and occlusions using representative footage before live use.
   No default full-frame ROI or fabricated door state is used. Door stays UNKNOWN.

Configuration changes are blocked while a session is active. Technical parameters
include detection resolution/FPS/confidence, tracker buffer, temporal confirmation,
spatial association windows, crop size/blur/confidence/stability, capture/entry/no-entry
timeouts, maximum stay, empty confirmation, retention, overlays and business counts.
`max_persons: 0` means no maximum; `min_persons: 0` means no minimum rule.

## Required capture models

No documented trained card detector or scored face detector was found in this
repository. `models/model.tflite` has no documented input/output/label contract and
is not guessed or treated as an ID detector.

| Setting | Required contract |
|---|---|
| `person_model` | Existing local `yolo11n.pt` (default); COCO person class 0 |
| `card_model` | Local Ultralytics YOLO detection weights trained on ID cards; configure `card_class_id` to the card class |
| `face_model` | Local OpenCV FaceDetectorYN-compatible YuNet ONNX model; box/landmark/detection-score output |

Paths are relative to `models/` unless absolute. No weights are downloaded by Phase 1.
The card and face adapters expose actual availability/error status. Missing models
leave captures pending and do not block physical entry/exit monitoring. Entry before
completed captures produces the corresponding missed-capture SOP violations.

Capture selects one confirmed person in the presentation region. Multiple people or
overlapping bodies cause it to wait. A card must be within the candidate's torso;
a face must be within the candidate's head region and outside detected card boxes.
Crops must meet confidence, size, blur and consecutive-frame stability requirements;
the best scored crop in the stable window is saved. Card and face completion are
independent. Retakes preserve previous evidence and create audit events.

Detection is not liveness or identity authentication. A photograph held over the
head region cannot be guaranteed to be rejected by these non-biometric heuristics.
Train/calibrate the card detector and verify this scenario on site. No face
embeddings or identity templates are stored in Phase 1.

## Session and occupancy behavior

Entrance confirmation requires both elapsed time and consecutive observations
inside the configured ROI. Temporary P1/P2/... labels are camera-local. Recent,
unique spatial matches can bridge an entrance tracker-ID change; this is flagged
for review. Ambiguous matches wait; long absences/new tracks may require review
rather than claiming an exact unique-person count.

Session IDs use an atomic SQLite sequence per branch and UTC date:
`VLT-BR001-20261224-0001`. The sequence survives restarts. UTC ISO timestamps include
the timezone. Live durations use monotonic time and checkpoint to the database.

Entries/exits are independent of capture. Raw camera IDs are never used to join
entrance people to vault visits. Count and capture checks are aggregate SOP checks,
not proof that the same people entered. Each crossing has a durable deduplication
key; event/count changes commit together. Occupancy is entries minus exits and is
never reduced by a missed detection. An unmatched exit may make that arithmetic
negative; it is an unresolved discrepancy, not a claim of negative physical people.

Individual durations require continuous vault-camera tracks. Lost continuity,
restart or camera failure prevents a reliable individual-duration claim. Session
occupied time remains separately tracked; downtime after a restart is marked
uncertain rather than invented. A visible person without a confirmed entry triggers
review; a missed exit preserves occupancy and prevents automatic closure.

Closure requires at least one entry, balanced exit counts, current empty observations,
both cameras healthy, configured geometry, the empty confirmation period (7 seconds
default) and no blocking discrepancy. Pending entrance counts get the entry waiting
timeout. Re-entry resets empty confirmation. SOP failures remain NON-COMPLIANT even
when closure succeeds. No-entry activity cancels after absence/timeout with NOT
APPLICABLE. Restart/disconnect/uncertain occupancy requires administrator review;
reconnecting does not silently clear potentially missed movement.

Existing blackout/obstruction/blur/freeze checks also make camera observations
untrusted, preventing a covered lens from being accepted as an empty room. Site
validation must check these conservative thresholds against normal scene lighting.

An administrator can finalize an interrupted session with a recorded reason after
physical inspection. This preserves all counts and marks REVIEW REQUIRED; it does
not create entries/exits or assert that the room is empty. Normal sessions need no
manual ID, start or stop action.

## Storage, history and reports

New tables in the existing database: `phase1_sessions`, `phase1_movements`,
`phase1_sequences`, `phase1_access`. Configuration uses the existing settings table.
Evidence is stored under:

```text
data/sessions/YYYY-MM-DD/VLT-.../
  session.json.enc
  events.json.enc
  persons/P1/person.jpg.enc
  persons/P1/id_card_<version>.jpg.enc
  persons/P1/face_<version>.jpg.enc
  entry/*.jpg.enc
  exit/*.jpg.enc
  recordings/camN/*.jpg.enc
  report.pdf.enc
```

All these files are Fernet-encrypted using the existing credential key. Metadata in
SQLite is not encrypted; protect the database with OS permissions/full-disk encryption.
Saved-evidence API access is role-checked, path-contained, audited and sent without
caching. Retention deletes only finalized Phase 1 encrypted evidence older than the
configured period; session/audit metadata and legacy storage are retained.

Reports are generated by a separate worker with a bounded queue and durable pending
status. They include the logo, branch/device, session counts and times, reliable
individual timings, person/movement images, complete timeline, checklist and alerts.
Reports use raster PDF pages (not searchable text). Compressed pages avoid retaining
all decoded page images. Failed reports can be retried from history.

Optional Phase 1 recording is **encrypted time-lapse at one frame per second per
camera**, with browser playback. It is not full-frame-rate video or audio. Existing
legacy recordings remain untouched and remain accessible through the legacy path;
they are not migrated into Phase 1 history.

## Verification and current limits

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase1.py tests/test_phase1_api.py tests/test_phase1_pipeline.py -q
.\.venv\Scripts\python.exe -m compileall -q vault_monitor/phase1 main.py
.\.venv\Scripts\python.exe scripts/verify_phase1_ui.py
```

There is no frontend bundler: local HTML/CSS/JavaScript is served directly. The
headless Chromium script verifies parsing/rendering and actual HTTP/SSE integration.
It uses a temporary database and controlled session input, not physical cameras.

See [validation matrix](PHASE1_VALIDATION.md). Deployment still requires the two
capture models, camera/ROI calibration, recorded/physical-camera acceptance tests,
credential/ACL provisioning and sustained Mini PC capacity testing. Door detection
is unavailable. Severe occlusions and tracker changes can require human review.
The conservative camera-gap policy deliberately prevents unattended closure after
potentially missed movement. No complete physical-camera POC validation is claimed.

## Files changed for this work

- `main.py`, `requirements.txt`, `README.md`
- `vault_monitor/phase1/__init__.py`, `config.py`, `storage.py`, `geometry.py`,
  `session.py`, `capture.py`, `reports.py`, `runtime.py`, `api.py`
- `vault_monitor/phase1/web/index.html`, `style.css`, `app.js`
- `tests/test_phase1.py`, `tests/test_phase1_api.py`, `tests/test_phase1_pipeline.py`
- `scripts/verify_phase1_ui.py`
- `docs/PHASE1_PLAN.md`, `docs/PHASE1.md`, `docs/PHASE1_VALIDATION.md`

Other modified legacy files shown by `git status` predate this task.
