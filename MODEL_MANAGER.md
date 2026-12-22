# Model Manager

Run from the project root in PowerShell.

```powershell
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python main.py
```

Open **Model Manager** in the sidebar. The first launch validates the default
version on CPU before starting camera workers. If validation fails the existing
pipeline remains available. Open **Registry & versions** for the validation
result. Start monitoring from the normal dashboard.

## Models and provenance

Both exports are present locally under models/. No downloads are performed
during inference. To reproduce them in a fresh workspace use the following
steps. Preserve files associated with active versions for rollback.

* Use the official [Ultralytics YOLO11 segmentation weights](https://docs.ultralytics.com/models/yolo11/)
  and [ONNX exporter](https://docs.ultralytics.com/modes/export/).
  The local export used the existing models/yolo11n-seg.pt.
* Use the [Torchreid model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO)
  and [upstream OSNet architecture](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py).
  This export uses the [MSMT17 x0.5 checkpoint](https://drive.google.com/uc?id=1UT3AxIaDvS2PdxzZmbkLmjtiqq7AIKCv)
  listed in the [tracking model catalog](https://huggingface.co/spaces/bhasker412/IDD-YOLO-Tracking/commit/e2159253bd7b9559662f795455b5c4a19da534f1).
  Checkpoint SHA256 D80F5B7913076AE1CA89C3ED02EB93133F3114FF6E51CADC5E3CB0AA33F2BF38.
  Save as data/osnet_half.pt and save the upstream Python source as data/osnet_source.py.
  Review downloaded code before executing. The export script checks the entire state dictionary.
  The older models/osnet.onnx belongs to the previous gallery.

```powershell
.venv/Scripts/python -c "from ultralytics import YOLO; YOLO('models/yolo11n-seg.pt').export(format='onnx',imgsz=416,opset=17,simplify=False,dynamic=True)"
.venv/Scripts/python scripts/export_osnet.py
```

Expected files are models/yolo11n-seg.onnx and models/osnet_x0_5.onnx.
The detector takes RGB float NCHW, square resolution divisible by 32,
letterboxed with 114, scaled to 0–1. It must return raw COCO predictions
and 32 mask prototypes without embedded NMS. Class 0 is locked to person.
OSNet takes 1×3×256×128 RGB with ImageNet normalization and returns a 512-D
embedding. Check preprocessing against the publisher of any replacement.
Tensor checks cannot establish model provenance or training quality.

## Operating the registry

* **Upload & configuration** edits YAML for the selected version. Choose detector
  or reid in the selector, choose a local ONNX file and save a version.
  Choose a different filename for replacements. Keep original model files in
  place. External files are copied by digest to data/model_uploads/. Registry
  records live in data/model_registry.db. The paths follow the main DB directory.
  configs/model_manager.yaml and configs/bytetrack.yaml seed the first version.
* **Validate** checks files, hashes, ONNX structure, provider, input and output
  shapes, numeric outputs, then uses Ultralytics bus.jpg to check person masks
  and compare OSNet scores. The sample check uses 0.35 for detection.
  Validation and preview run on a background thread. Use **Activate** between
  sessions. Activation is atomic across the two camera workers. Select the active
  version for **Rollback** or **Deactivate**. Deactivation restores the previous
  application pipeline. A failed candidate does not replace a working pipeline.
* The four registry rows form one versioned pipeline. Set extract to false to
  disable identification. Disable masks only with extraction off. Disabling
  persistence resets tracking every frame and prevents normal traversal tracking.
  The detector and tracker are essential for the managed pipeline.
* **Hardware & performance** shows recent timings and instantaneous rates.
  fps caps worker processing. reid_every samples every N processed frames and
  always checks confirmed transitions. Matching uses only fresh observations.
  Use CPU by default. For NVIDIA systems install the appropriate
  [ONNX Runtime GPU package](https://onnxruntime.ai/docs/install/) in place
  of the CPU package, configure CUDA and validate before activating.
* **Test & compare** runs local files with private sessions and trackers.
  Choose reid for embedding previews or Cosine for scores against the first
  crop. Compare with active shows the first frame side by side. Preview shares
  hardware capacity and may reduce live throughput. It never writes visits or
  changes the live gallery. **Model logs** shows data/model_manager.log.
* The pipeline keeps detection, mask extraction, tracking and matching separate
  from the existing doorway, occupancy, snapshot and alert engines.
  Version-specific galleries use data/identity_<fingerprint>.sqlite3. The
  fingerprint covers weights and preprocessing. Back these up with vault_persons.db.
  Different weights require fresh Camera 1 enrollment. Reference count controls
  samples for new enrollments. Profiles use the normalized mean of the samples.
  The Unknown setting only changes the display. No mode forces a match.

## Calibration

The inherited thresholds are starting values. The bundled image is a smoke
test only. Record representative labelled positive and negative pairs from
both cameras, including similar clothing and occlusion. Keep calibration
visits separate from evaluation visits. Compare cosine scores for genuine and
impostor pairs, choose similarity and margin against the required false match
rate, and check unknown rejection, duplicate enrollments and timing on the
held-out visits. Save each candidate as a new version.

Run tests with `.venv/Scripts/python -m pytest -q`. Model tests require both
weights and the Ultralytics sample image.

## Reproducibility notes

The local exports used PyTorch 2.11 CPU, Ultralytics 8.4.39, ONNX Runtime
1.32.0 and ONNX opset 17. SHA256 fingerprints for this workspace are

| File | SHA256 |
| --- | --- |
| models/yolo11n-seg.onnx | 9F973AC4F2D9DC25ABD01B6D65DF7A3B80B0EAF82BB48E03234254D1449429BE |
| models/osnet_x0_5.onnx | B4A2B50ECC8108F90E97E0555E7B089E565E5B4CD0D00026C48D02D0EA5AC31D |
| data/osnet_source.py | C7C1C29187D6330F859C91DA229271531920464C7011AEC13842A086B2263CAE |

On bus.jpg the local CPU validation returned 3 masks. The minimum cosine
after a synthetic brightness change was 0.988. The maximum between different
boxes was 0.562. A six-iteration timing sample on this machine gave medians of
115 ms for the combined detector and mask pass, 2 ms for tracking and
298 ms for a single OSNet crop. These standalone measurements vary with
machine load and exclude capture, rendering, event processing and storage.
Measure actual performance in Hardware & performance before selecting an FPS target.
