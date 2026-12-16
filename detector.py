"""
Small-object detection: pretrained YOLO + tiled inference.
Default weights: COCO YOLO11s (street-level views). For top-down drone footage use a
VisDrone-trained model, e.g. --weights hf:mshamrai/yolov8s-visdrone/best.pt

At 1280x720, a 25 px bike shrinks to ~12 px when the frame is resized to the usual 640
input, which is below what the detector reliably sees. So the frame is cut into
overlapping 640x640 tiles (native resolution, no downscaling) and run as one batch, plus
one full-frame pass for larger/nearby vehicles. Boxes cut by an interior tile edge are
dropped (the overlap guarantees the object is complete in the neighbouring tile), then
everything is merged with class-agnostic NMS (bicycle and motorcycle boxes on the same
object are duplicates, not two objects).
"""
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

TWO_WHEELER_NAMES = {"bicycle", "motorcycle", "motor", "motorbike"}   # works for COCO and VisDrone models


def load_weights(spec):
    """'yolo11s.pt' (COCO, auto-download) or 'hf:<repo_id>/<file>' e.g. 'hf:mshamrai/yolov8s-visdrone/best.pt'."""
    if spec.startswith("hf:"):
        from huggingface_hub import hf_hub_download
        repo, fname = spec[3:].rsplit("/", 1)
        spec = hf_hub_download(repo_id=repo, filename=fname)
    return YOLO(spec)


class TiledDetector:
    def __init__(self, weights="yolo11s.pt", tile=640, overlap=160, use_tiles=True,
                 full_imgsz=640, conf=0.10, nms_iou=0.5, edge_px=3):
        self.model = load_weights(weights)
        self.names = self.model.names
        self.classes = [i for i, n in self.names.items() if n.lower() in TWO_WHEELER_NAMES]
        print("Detector classes used:", {i: self.names[i] for i in self.classes})
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.tile, self.overlap, self.use_tiles = tile, overlap, use_tiles
        self.full_imgsz, self.conf, self.nms_iou, self.edge_px = full_imgsz, conf, nms_iou, edge_px
        self._grid = None

    def _starts(self, length):
        step = self.tile - self.overlap
        s = list(range(0, max(length - self.tile, 0) + 1, step))
        if s[-1] + self.tile < length:
            s.append(length - self.tile)
        return s

    def _predict(self, imgs, imgsz):
        return self.model.predict(imgs, imgsz=imgsz, conf=self.conf, classes=self.classes,
                                  device=self.device, verbose=False)

    def __call__(self, frame):
        H, W = frame.shape[:2]
        boxes, scores, classes = [], [], []

        if self.use_tiles:
            if self._grid is None:
                self._grid = [(x, y) for y in self._starts(H) for x in self._starts(W)]
            crops = [frame[y:y + self.tile, x:x + self.tile] for x, y in self._grid]
            for r, (ox, oy) in zip(self._predict(crops, self.tile), self._grid):
                b = r.boxes.xyxy.cpu().numpy()
                if len(b) == 0:
                    continue
                th, tw = r.orig_shape
                e = self.edge_px
                # an edge counts as "cut" only if it is a tile border that is not also an image border
                cut = (((b[:, 0] <= e) & (ox > 0)) | ((b[:, 1] <= e) & (oy > 0)) |
                       ((b[:, 2] >= tw - e) & (ox + tw < W)) | ((b[:, 3] >= th - e) & (oy + th < H)))
                keep = ~cut
                boxes.append(b[keep] + [ox, oy, ox, oy])
                scores.append(r.boxes.conf.cpu().numpy()[keep])
                classes.append(r.boxes.cls.cpu().numpy()[keep])

        r = self._predict(frame, self.full_imgsz)[0]
        boxes.append(r.boxes.xyxy.cpu().numpy())
        scores.append(r.boxes.conf.cpu().numpy())
        classes.append(r.boxes.cls.cpu().numpy())

        b = np.concatenate(boxes) if boxes else np.zeros((0, 4))
        s = np.concatenate(scores) if scores else np.zeros(0)
        c = np.concatenate(classes) if classes else np.zeros(0)
        if len(b) == 0:
            return []
        keep = nms(torch.as_tensor(b, dtype=torch.float32), torch.as_tensor(s, dtype=torch.float32),
                   self.nms_iou).numpy()
        return [{"box": b[k].tolist(), "conf": float(s[k]), "cls": int(c[k])} for k in keep]
