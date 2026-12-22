# VaultGuard AI — Multi-camera vault room monitoring

VaultGuard runs locally with a PySide6 desktop and FastAPI. Camera roles select the workflow. Cameras 1 and 2 are the default doorway pair in the examples below.

## Configure a monitoring session

1. Open **Camera Configuration**. Use a count preset or **Add** to configure up to 64 slots. **Remove last** reduces the active count and preserves the saved configuration, ROI and history for that slot. Disable individual cameras to keep the other IDs unchanged. Actual capacity depends on the streams, inference rate and hardware.
2. Assign **Outside Vault** to the approach view and **Inside Vault Room** to the view that confirms crossings. Draw the doorway and room regions separately for each camera in **ROI Configuration**. Use one confirming view per physical passage to avoid counting the same movement from overlapping angles. Use **General Monitoring** for other views. General snapshots are optional and rate limited by the configured interval.
3. In **Model Manager**, open **Camera model assignments**. Managed uses the active bundle with the original detector as fallback when no bundle is active. Original selects the built-in detector. Disabled suspends person detection on that camera. The model registry, tracking stages and global stage switches remain shared.
4. Select **Start Session**. Repeating Start returns the same active run. Verified people receive display numbers starting at 1 within each run. The permanent gallery retains its own identifiers. An uncertain match stays unknown. Reconcile unresolved visits from earlier runs explicitly if needed.
5. Review live frame counts on the individual cards and confirmed occupancy in the header. Click a visit's entry or exit time for a side-by-side comparison. **Snapshot Gallery** groups images by run and person. Stop recording before starting another run. Use **Reports & Analytics** to open a previous session.

## Camera rules

Open **Rule Engine** and choose **Tampering Rules** or **Suspicious Activity Rules**. A rule applies only when both the camera ID and required role match. An undrawn region never satisfies a region-specific condition. General cameras skip these rules.

| Condition | Threshold | Confidence |
|---|---|---|
| Darkness or overexposure | Maximum dark or minimum bright intensity, 0–255 | Minimum fraction of affected pixels |
| Blur | Baseline Laplacian variance from a sharp image | Required fractional decrease from baseline |
| Crowding or restricted presence | Minimum people within the region | Minimum detection confidence per person |

Both continuous duration and consecutive frame requirements must be met. Cooldown limits repeat alerts. Custom tampering definitions replace automatic tampering detection for the matching camera and role, including when all those definitions are disabled. Delete those definitions to restore the automatic detector. Existing global policies remain available separately. Use the security event table in Reports to acknowledge, resolve or mark a false positive.

For a local regression check run `python -m pytest -q` in the application environment. The role tests use temporary databases, controlled detections and local synthetic streams. They do not establish recognition accuracy or stream capacity on a particular installation.

## Model Manager

Open **Model Manager** in the desktop sidebar for ONNX validation, configuration,
version activation, rollback, performance and isolated previews. See
[MODEL_MANAGER.md](MODEL_MANAGER.md) for model sources, setup and calibration.
The managed pipeline uses its own gallery for each model and preprocessing
combination. The original gallery remains available when deactivated.

## Identify who entered or exited

Launch `python main.py`, configure both cameras and their doorway regions as described in
[DOORWAY.md](DOORWAY.md), enable entry and exit snapshots and start a monitoring session.
Camera 1 registers a person after five consistent segmented observations. Camera 2
verifies the same ID. The dashboard shows the person and temporary track number.
Its **Vault entry and exit snapshots** list shows the latest confirmed movement,
time and snapshot status. Double-click a saved image to open the original PNG.
Announcements are on screen only.

Camera 2 confirms entry from outside through the doorway to inside, and exit in
reverse. Each identified visit stores the normalized mean of three to five segmented
Camera 2 OSNet vectors at entry. With fewer than five samples, every sample must
match both the combined appearance profile and its OSNet embedding. A confirmed
crossing saves its photo immediately even if the identity is Unknown. The app can
update that label for up to eight seconds while the original crossing sample is
still part of the same continuous track's decision. Overlap or track loss resets
the evidence.

On exit the current vectors and their mean
must all select the same open visit by cosine similarity, and the result must
agree with the Camera 1 identity. A verified person with no corresponding open
visit can still appear on an exit photo. Such an exit has no dwell time.
A missing reference, tied score or disagreement
leaves the visit open for manual review. The live visit count includes unresolved
visits even if the camera no longer sees the person. The Reports tab lists the person,
entry and exit timestamps, linked snapshots and dwell time for each completed visit.

The shared local OSNet encoder runs on CPU. Detection and segmentation use the
configured device. The gallery uses a minimum cosine of 0.84, a 0.07 lead over
the runner-up and a novelty threshold of 0.58. Calibrate on footage from both cameras.
Similar outfits can cause errors. Keep the unencrypted `vault_persons.gallery.sqlite3`
with `vault_persons.db` and the main vault database when backing up or restoring.
The main database now stores entry vectors with the visit. Existing historical records
remain intact. Older profiles without gallery samples require Camera 1 enrollment
and may receive a new number.

## Architecture (14 Modules)

| Module | Location | Responsibility |
|---|---|---|
| 1. Camera Manager | `vault_monitor/camera/manager.py` | Independent lifecycle and telemetry for each configured camera |
| 2. RTSP Stream Handler | `vault_monitor/camera/rtsp_handler.py` | Non-blocking RTSP/video capture, latest-frame buffer, auto-reconnect, RTSP pre-save probe |
| 3. Human Detection Engine | `vault_monitor/ai/detector.py` | Pre-trained YOLO human-only (`class 0`) + YOLO-Pose keypoint extraction, CPU/CUDA fallback |
| 4. Person Tracking Engine | `vault_monitor/ai/tracker.py` | Isolated per-camera ByteTrack / BoT-SORT tracking IDs |
| 5. Polygon ROI Manager | `vault_monitor/roi/polygon_manager.py` | Normalized `[0..1]` polygon persistence, lock/unlock, entry direction vector, exact overlap math |
| 6. Full-Body Crossing Validator | `vault_monitor/roi/crossing_validator.py` | Head-to-feet pose & clipping validation + temporal state machine (`APPROACHING → ENTERING_POLYGON → FULL_BODY_INSIDE → CROSSING_COMPLETED → EVENT_REGISTERED`) |
| 7. Entry/Exit Event Manager | `vault_monitor/events/event_manager.py` | Confirmed vs uncertain handling, deduplication, tailgating checks, session updates |
| 8. Snapshot Capture Manager | `vault_monitor/events/snapshot_manager.py` | Untouched raw frames saved date-wise (`data/snapshots/YYYY-MM-DD/cam_X/`) with embedded PNG metadata |
| 9. RFID Integration Manager | `vault_monitor/events/rfid_manager.py` | Modular RFID adapters (Demo, HTTP webhook, file drop, DB/serial hooks) + time-window correlation |
| 10. Occupancy Monitoring Engine | `vault_monitor/events/occupancy_engine.py` | Outside & Vault primary occupancy, active stay durations, startup recovery & reconciliation |
| 11. Alert Manager | `vault_monitor/events/alert_manager.py` | Missing RFID, mismatch, uncertain crossing, multiple entry, unauthorized access, extended stay, disconnect, tracking interruption, occupancy mismatch |
| 12. Database Manager | `vault_monitor/database/manager.py` | SQLite persistence (SQLAlchemy) with Fernet-encrypted RTSP credentials |
| 13. Dashboard UI | `vault_monitor/ui/` | PySide6 desktop app with interactive polygon editor, dual feeds, RFID console, and snapshot viewer |
| 14. Reports and History | `vault_monitor/ui/views/reports_view.py` & `vault_monitor/api/routes.py` | Filterable events, session duration history, reconciliation, CSV/JSON export |

## Setup & Running

1. **Activate virtual environment & install dependencies** (if setting up fresh):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Download pre-trained YOLO models locally** (requires internet once):
   ```powershell
   .\.venv\Scripts\python.exe scripts\download_models.py --models yolo11n.pt yolo11n-pose.pt
   ```
   You can also download `yolov8n.pt` / `yolov8n-pose.pt` or point the AI settings to any local `.pt` file.
3. **Launch Desktop Application + FastAPI Backend**:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```
   Or headless API server only:
   ```powershell
   .\.venv\Scripts\python.exe main.py --headless --host 127.0.0.1 --port 8765
   ```

## RFID Hardware Webhook Integration

External RFID controllers can push tag scans to:
```http
POST http://127.0.0.1:8765/api/rfid/scan
Content-Type: application/json

{
  "tag_id": "RFID-1001",
  "reader_id": "VAULT_DOOR_READER_1",
  "direction": "ENTRY"
}
```

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
