# Phase 1 repository review and implementation plan

The existing frontend is PySide6; FastAPI exposes the same coordinator. SQLite via
SQLAlchemy stores cameras, settings, monitoring runs, identity visits, snapshots,
rules and alerts. RTSPStreamHandler owns acquisition, a latest-frame buffer and
reconnection; CameraManager opens one handler per camera. HumanDetectionEngine
provides lazy RF-DETR/YOLO inference and PersonTrackingEngine isolates ByteTrack
state per camera. Local YOLO person/pose/segmentation and OSNet weights are present.

The current coordinator unconditionally creates the permanent identity database,
segmentation and Re-ID services, enables a shared cross-camera gallery, and main.py
requires manual monitoring runs. The occupancy/event services associate visits
with identity; the UI exposes manual runs and technical configuration. These are
unsuitable defaults for Phase 1. Existing process-verification records lack the
independent per-person ID/face capture lifecycle and automatic closure contract.
Existing exports are CSV/JSON rather than the requested PDF audit.

Preserve existing implementations and uncommitted edits. Reuse camera acquisition,
camera settings/credential storage, detector, tracking, database and logo. Introduce
an isolated count-based Phase 1 runtime and additive SQLite tables in the same
database; do not route Phase 1 events through identity-dependent legacy handlers.
Serve a local browser dashboard from FastAPI, keeping the existing desktop workflow
available only through explicit legacy opt-in. This avoids rewriting working legacy
features and avoids loading identity models in Phase 1.

Implement in order:
1. Validated Phase 1 configuration, durable sessions/events, encrypted evidence.
2. Temporal entrance confirmation, conservative spatial continuity, independent
   capture and directional movement, reliable-count closure and restart review.
3. Local capture-model adapters, quality gates and bounded shared inference.
4. Authenticated API/WebSocket, operator dashboard, history and admin ROI drawing.
5. Asynchronous PDF reports, tests, startup checks and deployment documentation.

No documented card detector or scored face detector is present. model.tflite has
no label map or inference contract. Do not repurpose it by guessing. Provide local
YOLO card and OpenCV YuNet face interfaces; operators must supply validated weights.
No OCR, biometric comparison, embeddings or employee/RFID lookup in this path.
Door state must remain UNKNOWN without a supported sensor/detector.

Validation must distinguish deterministic software tests from camera/video tests.
Hardware throughput, crop accuracy and physical SOP operation require site footage
and hardware. No production synthetic streams or fabricated success events.
