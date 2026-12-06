"""Where the element boxes come from. Everything downstream only sees

    list of dict(cls=<title|text|shape|picture|icon>, conf=float, bbox=[x, y, w, h])

so the detector can be swapped without touching the rebuilder:
- YoloDetector: an Ultralytics .pt (or .onnx) file, through detector.predict.detect.
- JsonDetector: JSON files in the detector/predict.py format, one per image, from any
  model (e.g. the two-stage detector); extra keys such as "group" are passed through.
"""
import json
import os


class YoloDetector:
    def __init__(self, weights, imgsz=1280, conf=0.25):
        from ultralytics import YOLO

        self.model, self.imgsz, self.conf = YOLO(weights), imgsz, conf
        self.name = os.path.basename(os.path.dirname(os.path.dirname(weights))) or weights

    def __call__(self, image_path, img_rgb=None):
        from detector.predict import detect

        src = img_rgb[:, :, ::-1].copy() if img_rgb is not None else image_path   # BGR array: no path issues
        return detect(self.model, src, self.imgsz, self.conf)


class JsonDetector:
    """src: one .json file, or a folder with <image stem>.json files."""

    def __init__(self, src):
        self.src, self.name = src, os.path.basename(src.rstrip("/\\"))

    def __call__(self, image_path, img_rgb=None):
        path = self.src
        if os.path.isdir(path):
            path = os.path.join(path, os.path.splitext(os.path.basename(image_path))[0] + ".json")
            if not os.path.exists(path):
                raise FileNotFoundError(f"no detections for {image_path}: expected {path}")
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return d["detections"] if isinstance(d, dict) else d


class WithObjects:
    """Adds shapes and icons from image-processing proposals + CNN classifier (detector/objcls.py)
    to another detector's boxes. On the 20 labelled real slides: icon AP50 0.33 -> 0.50,
    shape 0.28 -> 0.33 on top of YOLO R=0.5."""

    def __init__(self, base, weights, classes=("shape", "icon"), conf=0.3, ocr=None):
        from detector.objcls import ObjectClassifier

        self.base, self.clf, self.classes, self.conf = base, ObjectClassifier(weights), classes, conf
        self.ocr, self.name = ocr, f"{base.name}+objcls"

    def __call__(self, image_path, img_rgb=None):
        import numpy as np
        from PIL import Image

        from detector.objcls import nms, objects
        if self.ocr is None:
            from .ocr import Ocr
            self.ocr = Ocr()
        img = img_rgb if img_rgb is not None else np.array(Image.open(image_path).convert("RGB"))
        extra = [d for d in objects(img, [l.box for l in self.ocr(img)], self.clf, self.conf) if d["cls"] in self.classes]
        return nms(list(self.base(image_path, img_rgb)) + extra)


class Tidy:
    """detector.objcls.tidy on another detector's boxes: shapes need conf >= 0.5, and a shape
    box on top of an icon / picture box is dropped. On the 20 real slides at the rebuild's
    operating point: shape precision 0.47 -> 0.66, recall 0.61 -> 0.55 (results/shape_fp.md)."""

    def __init__(self, base):
        self.base, self.name = base, base.name

    def __call__(self, image_path, img_rgb=None):
        from detector.objcls import tidy
        return tidy(list(self.base(image_path, img_rgb)))


# Best setup on the real slides (docs/HANDOFF.md): NotebookLM v2 YOLO + proposals/CNN.
DEFAULT_WEIGHTS = "runs/nlm2/r0.50/weights/last.pt"
DEFAULT_OBJCLS = "runs/objcls_cpu700/best.pt"


def load_detector(spec=None, objcls=None, tidy=True, **kw):
    """spec / objcls default to DEFAULT_WEIGHTS / DEFAULT_OBJCLS; objcls=False turns the
    classifier off, tidy=False keeps every box (for AP evaluation)."""
    spec = spec or DEFAULT_WEIGHTS
    if objcls is None:
        objcls = DEFAULT_OBJCLS if os.path.exists(DEFAULT_OBJCLS) else None
    if not os.path.exists(spec):
        raise FileNotFoundError(f"{spec} not found: copy it from Drive slide2pptx/{spec} (docs/HANDOFF.md)")
    if spec.endswith(".json") or os.path.isdir(spec):
        det = JsonDetector(spec)
    else:
        det = YoloDetector(spec, **kw)
    det = WithObjects(det, objcls) if objcls else det
    return Tidy(det) if tidy else det
