# VaultGuard doorway and identity setup

Use the existing polygon editor for each camera. Draw the doorway around the walking passage at floor level. Draw the outside and inside regions beyond opposite ends. Place the outer line on the approach side and the inner line on the vault side. Orient both cameras consistently along the route. Save the regions and lines. Camera 2 must see both boundaries and the feet beyond each end. Camera 1 should observe a corresponding passage in the same direction. Legacy region-only operation remains available.

A confirmed event describes movement. VERIFIED in the event validation notes describes independent camera corroboration. UNKNOWN indicates no reliable local identity. UNVERIFIED indicates missing or ambiguous corroboration. Only a locally matched open session can be closed by a worker. Review unresolved sessions manually. For people already present at startup, the first confirmed observation starts the duration and there is no entry event or entry snapshot.

The main application keeps the Camera 1 gallery across monitoring runs. Both cameras use the same permanent Person number. Temporary tracks and evidence windows reset for each run. Events keep the track ID at capture. Sessions store the verified permanent person ID and can follow a changed track. Review the linked entry and exit snapshots in Reports. An outside observation arriving later updates event notes without backfilling session snapshot fields.

The runtime uses OpenCV DNN with models/osnet.onnx. The original MSMT17 model is from https://huggingface.co/anriha/osnet_x0_25_msmt17 and has SHA256 E78604F4CCDA49B8F41CD0F8F7303800CE75D2361895EBB0729513C1BF53D277. From the project root, scripts/convert_osnet.py uses the optional onnx package to replace the fixed batch reshape with Flatten and compare one output. No conversion is needed at startup.

Before operational use, replay representative footage including variable lighting, uniforms, crowds, occlusions, reversals and camera clock offsets. Validate the .80 matching threshold, ambiguity margins and eight-second pairing window against labeled examples. Scores are similarities, not calibrated probabilities. Overlap suppression and missed detections may leave open sessions. Long interruptions or a new ID mid-passage can prevent a complete crossing. The shared network serializes crop inference across workers. Monitor processing latency under load.

## Automatic snapshots and counts

Start a monitoring session when manual recording is enabled. The first boundary crossing buffers a raw frame. A completed traversal saves it. A return without completing the passage produces no snapshot. The PNG FrameTimestamp records the buffered frame time and Timestamp records the confirmation time. Date folders follow the existing UTC event clock.

Outside Room Live and Inside visible use the tracked foot positions in the saved Camera 1 outside and Camera 2 inside regions. Open Vault Visits counts open vault sessions, including unresolved sessions. The API field people_currently_inside retains that session count. Inside visible uses the Camera 2 floor region. The event log records line crossings, timeouts and tracks lost during a passage for diagnosis. A brief occlusion may lower the visible count without changing the session count. Only people already visible inside at the first processed frame can seed startup sessions. A new track appearing later requires a confirmed traversal to open a session. Confirmed Entries and Exits count Camera 2 traversals once. Camera 1 observations have separate totals.

The gallery automatically checks for new snapshots while open. Existing camera, event, date, run and track filters still apply. If storage fails, review the snapshot write alert and event notes. A missing image does not invalidate a confirmed traversal.

