# VaultGuard AI — Two-Camera Vault Room Access & Security Surveillance System

A modular, locally-running AI surveillance desktop and FastAPI application for monitoring movement between an **Outside Room (Camera 1)** and a secured **Inside Vault Room (Camera 2)** using pre-trained YOLO human detection, YOLO-Pose full-body validation, ByteTrack / BoT-SORT tracking, fixed polygon ROI crossing detection, automatic raw-frame snapshots, and modular RFID integration.

## Architecture (14 Modules)

| Module | Location | Responsibility |
|---|---|---|
| 1. Camera Manager | `vault_monitor/camera/manager.py` | Independent lifecycle & telemetry for Camera 1 and Camera 2 |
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
