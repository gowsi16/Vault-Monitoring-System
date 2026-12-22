"""Raw Ultralytics segmentation and OSNet ONNX contracts."""
import cv2
import numpy as np
from vault_monitor.models.schemas import PersonDetection
from vault_monitor.ai.segmentation import build_isolated_from_mask, _box_iou


def prepare(frame, width, height, normalization):
    rgb = cv2.cvtColor(cv2.resize(frame, (width, height)), cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255
    if normalization == "imagenet":
        x = (x - [.485, .456, .406]) / [.229, .224, .225]
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32)


def decode(outputs, frame, cfg, scale, left, top):
    pred, proto = outputs
    n = cfg.resolution
    if (pred.shape != (1,116,21*(n//32)**2) or proto.shape != (1,32,n//4,n//4)
            or not all(np.isfinite(a).all() for a in outputs)):
        raise ValueError("Expected finite raw COCO YOLO11 segmentation predictions and 32 prototypes")
    rows = pred[0].T
    scores = rows[:, 4:84]
    if scores.min() < 0 or scores.max() > 1:
        raise ValueError("Expected class probabilities")
    rows = rows[(scores.argmax(1) == cfg.person_class) & (scores[:,0] >= cfg.confidence)]
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    h,w = frame.shape[:2]
    result = []
    for i in np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), rows[:,4].tolist(), cfg.confidence, .5)).flatten():
        x,y,bw,bh = boxes[i]
        box = np.array([x-left,y-top,x+bw-left,y+bh-top]) / scale
        box = tuple(np.clip(box, 0, [w,h,w,h]).tolist())
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        mask = None
        if cfg.masks:
            logits = (rows[i,84:] @ proto[0].reshape(32,-1)).reshape(n//4,n//4)
            resized = cv2.resize(logits, (n,n))[top:top+round(h*scale),left:left+round(w*scale)]
            mask = (cv2.resize(resized,(w,h)) > 0).astype(np.uint8)*255
        result.append((PersonDetection(box, float(rows[i,4])), mask))
    return result


class Network:
    def __init__(self, kind, path, cfg):
        import onnx
        import onnxruntime as ort
        if path.suffix.lower() != ".onnx" or not path.is_file():
            raise ValueError(f"Missing ONNX file: {path}")
        graph = onnx.load(str(path), load_external_data=False)
        if any(t.external_data for t in graph.graph.initializer):
            raise ValueError("Use a self-contained ONNX export")
        onnx.checker.check_model(graph)
        options = ort.SessionOptions()
        options.intra_op_num_threads = cfg.threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        provider = cfg.provider + "ExecutionProvider"
        if provider not in ort.get_available_providers():
            raise ValueError(f"{provider} unavailable")
        self.session = ort.InferenceSession(graph.SerializeToString(), options, providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError("Requested provider failed to initialize")
        self.session.disable_fallback()
        self.kind, self.cfg = kind, cfg
        inp, = self.session.get_inputs()
        self.name = inp.name
        h,w = (cfg.resolution,)*2 if kind == "detector" else (cfg.height,cfg.width)
        if inp.type != "tensor(float)" or len(inp.shape)!=4 or any(
                isinstance(d,int) and d!=s for d,s in zip(inp.shape,(1,3,h,w))):
            raise ValueError(f"Expected float NCHW [1,3,{h},{w}], found {inp.shape}")
        sample = np.random.default_rng(4).integers(0,256,(h,w,3),dtype=np.uint8)
        out = self.run(sample)
        if kind == "reid" and np.allclose(out,self.run(255-sample)):
            raise ValueError("Constant embedding")
        self.description = f"{inp.shape} -> {[o.shape for o in self.session.get_outputs()]}"

    def run(self, frame, validation=False):
        c = self.cfg
        if self.kind == "reid":
            x = prepare(frame,c.width,c.height,c.normalization)
            emb, = self.session.run(None,{self.name:x})
            length = np.linalg.norm(emb)
            if emb.shape != (1,512) or not np.isfinite(length) or length < 1e-8:
                raise ValueError("Expected nonzero finite 512-D embedding")
            return emb[0]/length
        n = c.resolution
        h,w = frame.shape[:2]
        scale = n/max(h,w)
        a,b = round(w*scale),round(h*scale)
        left,top = (n-a)//2,(n-b)//2
        canvas = np.full((n,n,3),114,np.uint8)
        canvas[top:top+b,left:left+a] = cv2.resize(frame,(a,b))
        out = self.session.run(None,{self.name:prepare(canvas,n,n,"unit")})
        if validation:
            c = c.model_copy(update={"confidence":.35,"masks":True})
        return decode(out,frame,c,scale,left,top)


def isolate(frame, bbox, results):
    best = max(results, key=lambda pair:_box_iou(bbox,pair[0].bbox), default=None)
    mask = best[1] if best and _box_iou(bbox,best[0].bbox) > .3 else None
    return build_isolated_from_mask(frame,bbox,mask)
