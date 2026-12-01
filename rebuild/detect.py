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


def load_detector(spec, **kw):
    if spec.endswith(".json") or os.path.isdir(spec):
        return JsonDetector(spec)
    return YoloDetector(spec, **kw)
