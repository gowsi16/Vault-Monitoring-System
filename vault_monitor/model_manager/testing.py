"""Offline preview. No live trackers, gallery writes or event processing."""
import time
import cv2
import numpy as np
from .manager import Bundle
from .runtime import isolate


def preview(manager, version, path, kind, emit, cancelled):
    bundle = Bundle(manager.registry,manager.registry.row(version))
    cap = cv2.VideoCapture(path)
    reference = None
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open media")
        count = 0
        while not cancelled():
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            start = time.perf_counter()
            tracks = bundle.track(1,frame)
            view = frame.copy()
            output = []
            for p in tracks:
                seg = isolate(frame,p.bbox,bundle.local.results)
                x,y,r,b = map(int,p.bbox)
                if seg.segmented:
                    mask = seg.mask_full>0
                    view[mask] = view[mask]*.6 + np.array([30,85,20])
                cv2.rectangle(view,(x,y),(r,b),(60,230,100),2)
                cv2.putText(view,f"T{p.track_id} {p.confidence:.2f}",(x,max(y,20)),0,.6,(60,230,100),2)
                if kind in ("reid","Cosine") and seg.segmented:
                    v = bundle.embed(seg.isolated_crop_bgr)
                    if v is not None:
                        if reference is None:
                            reference = v
                        if kind=="Cosine":
                            output.append(f"T{p.track_id} vs first crop: {float(reference @ v):.3f}")
                            continue
                        output.append(f"T{p.track_id} {v.size}D {v[:5].round(3)}")
            if kind=="reid" and not tracks:
                v = bundle.embed(frame)
                if v is not None:
                    output.append(f"Whole image {v.size}D {v[:5].round(3)}")
            ms = (time.perf_counter()-start)*1000
            emit(view,f"v{version} frame {count} | {len(tracks)} tracks | {ms:.1f} ms | {output}")
            time.sleep(.04)
        if not count:
            raise ValueError("No decodable frames")
    finally:
        cap.release()
