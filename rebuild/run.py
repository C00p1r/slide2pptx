"""Slide image(s) -> one editable .pptx.

    python -m rebuild.run SRC --out out.pptx       # NotebookLM v2 YOLO + objcls (runs/, see HANDOFF)
    python -m rebuild.run SRC --weights runs/ratio/r0.50/weights/last.pt --no-objcls --out out.pptx
    python -m rebuild.run SRC --dets results/pred_real --out out.pptx     # boxes from any model

SRC is an image, a folder of images, or a NotebookLM .pptx export (its slide pictures
are pulled out first). Each image becomes one slide. --debug DIR also saves, per slide,
the detections drawn on the image and the text-free background.
"""
import argparse
import glob
import io
import os
import time

import numpy as np
from PIL import Image

from .build import Rebuilder
from .detect import load_detector
from .ocr import Ocr

EXTS = ("png", "jpg", "jpeg", "webp")


def load_images(src):
    """-> list of (name, RGB array)."""
    if src.lower().endswith(".pptx"):
        from pptx import Presentation
        from tools.extract_slides import pictures

        prs, out = Presentation(src), []
        stem = os.path.splitext(os.path.basename(src))[0]
        for i, slide in enumerate(prs.slides, 1):
            pics = list(pictures(slide.shapes))
            if pics:
                big = max(pics, key=lambda p: p.width * p.height)
                out.append((f"{stem}_{i:02d}", np.array(Image.open(io.BytesIO(big.image.blob)).convert("RGB"))))
        return out
    files = [src] if os.path.isfile(src) else sorted(
        f for e in EXTS for f in glob.glob(os.path.join(src, f"*.{e}")))
    return [(os.path.splitext(os.path.basename(f))[0], np.array(Image.open(f).convert("RGB"))) for f in files]


def convert(images, detector, rebuilder, out, debug=None, log=print):
    prs = None
    for name, img in images:
        t = time.time()
        dets = detector(name, img)
        if prs is None:
            prs = rebuilder.new_presentation(img.shape[1], img.shape[0])
        info = rebuilder.add_slide(prs, img, dets)
        if debug:
            from detector.predict import COLORS
            from PIL import ImageDraw

            os.makedirs(debug, exist_ok=True)
            vis = Image.fromarray(img)
            d = ImageDraw.Draw(vis)
            for det in dets:
                x, y, w, h = det["bbox"]
                d.rectangle([x, y, x + w, y + h], outline=COLORS.get(det["cls"], (0, 0, 0)), width=3)
            vis.save(os.path.join(debug, f"{name}_det.jpg"), quality=90)
            Image.fromarray(info["background"]).save(os.path.join(debug, f"{name}_bg.jpg"), quality=90)
        log(f"{name}: {len(dets)} boxes -> {info['text_boxes']} text boxes ({info['lines']} OCR lines), "
            f"{info['pictures']} pictures + {info['icons']} icons ({info['cutouts']} cut out), {info['shapes']} native shapes  "
            f"[{time.time() - t:.1f}s]")
    if prs is None:
        raise SystemExit("no images found")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    prs.save(out)
    if rebuilder.fonts_used:
        log("fonts: " + ", ".join(f"{k} x{v}" for k, v in sorted(rebuilder.fonts_used.items(), key=lambda t: -t[1])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="image, folder of images, or NotebookLM .pptx")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--weights", help="detector weights (.pt), default runs/nlm2/r0.50/weights/last.pt")
    g.add_argument("--dets", help="detector JSON file or folder (detector/predict.py format)")
    ap.add_argument("--out", default="results/rebuilt.pptx")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--no-native-shapes", action="store_true", help="keep every shape in the background picture")
    ap.add_argument("--detected-text-only", action="store_true",
                    help="drop OCR lines that no title/text box covers (default keeps them)")
    ap.add_argument("--ocr-dir", help="folder with det.onnx, rec.onnx, dict.txt (offline OCR models)")
    ap.add_argument("--debug", help="folder for detection drawings and text-free backgrounds")
    ap.add_argument("--objcls", help="object classifier weights (detector/objcls.py): add proposal shapes and icons; "
                                     "default runs/objcls_cpu700/best.pt when present")
    ap.add_argument("--no-objcls", action="store_true", help="YOLO boxes only")
    ap.add_argument("--no-tidy", action="store_true", help="keep low-conf shapes and shapes on icons/pictures")
    a = ap.parse_args()

    det = load_detector(a.weights or a.dets, objcls=False if a.no_objcls else a.objcls, tidy=not a.no_tidy,
                        **({} if a.dets else {"conf": a.conf, "imgsz": a.imgsz}))
    rb = Rebuilder(Ocr(a.ocr_dir), native_shapes=not a.no_native_shapes, keep_orphan_text=not a.detected_text_only)
    print("saved", convert(load_images(a.src), det, rb, a.out, a.debug))


if __name__ == "__main__":
    main()
