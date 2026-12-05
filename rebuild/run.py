"""Slide image(s) -> one editable .pptx.

    python -m rebuild.run SRC --weights runs/ratio/r0.50/weights/last.pt --out out.pptx
    python -m rebuild.run SRC --dets results/pred_real --out out.pptx     # boxes from any model

SRC is an image, a folder of images, a .pdf, or a NotebookLM .pptx export (its slide
pictures are pulled out first). Each image becomes one slide. --debug DIR also saves, per slide,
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


FULL_SLIDE = 0.8   # a .pptx picture must cover this share of the slide to count as the slide image


class NoSlides(ValueError):
    """Nothing in the input could be turned into a slide image."""


def load_images(src, log=None):
    """-> list of (name, RGB array).

    SRC: an image, a folder of images, a .pdf (each page rendered, needs PyMuPDF), or a .pptx
    whose slides are each one full-slide picture (NotebookLM exports). Slides of an ordinary
    .pptx (Canva, PowerPoint) have no such picture: they are skipped and reported to `log`,
    since rendering native text and shapes needs PowerPoint or LibreOffice.
    """
    stem = os.path.splitext(os.path.basename(src))[0]
    low = src.lower()
    if low.endswith(".pptx"):
        from pptx import Presentation
        from tools.extract_slides import pictures

        prs, out, skipped = Presentation(src), [], []
        area = prs.slide_width * prs.slide_height
        for i, slide in enumerate(prs.slides, 1):
            pics = [p for p in pictures(slide.shapes) if p.width * p.height >= FULL_SLIDE * area]
            if not pics:
                skipped.append(i)
                continue
            big = max(pics, key=lambda p: p.width * p.height)
            out.append((f"{stem}_{i:02d}", np.array(Image.open(io.BytesIO(big.image.blob)).convert("RGB"))))
        if skipped and log:
            log(f"{os.path.basename(src)}: slide(s) {', '.join(map(str, skipped))} are not one full-slide "
                f"picture (normal for Canva / PowerPoint decks, whose text is already editable); skipped. "
                f"Export them as PNG or PDF to convert them anyway.")
        return out
    if low.endswith(".pdf"):
        try:
            import pymupdf as fitz
        except ImportError:
            raise NoSlides("reading a PDF needs PyMuPDF: pip install pymupdf")
        out = []
        with fitz.open(src) as doc:
            for i, page in enumerate(doc, 1):
                zoom = 1920 / max(page.rect.width, 1)      # render at 1920 px wide
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
                out.append((f"{stem}_{i:02d}", img.copy()))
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
        raise NoSlides("no slide images found in the input")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    prs.save(out)
    if rebuilder.fonts_used:
        log("fonts: " + ", ".join(f"{k} x{v}" for k, v in sorted(rebuilder.fonts_used.items(), key=lambda t: -t[1])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="image, folder of images, .pdf, or NotebookLM .pptx")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights", help="detector weights (.pt)")
    g.add_argument("--dets", help="detector JSON file or folder (detector/predict.py format)")
    ap.add_argument("--out", default="results/rebuilt.pptx")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--no-native-shapes", action="store_true", help="keep every shape in the background picture")
    ap.add_argument("--detected-text-only", action="store_true",
                    help="drop OCR lines that no title/text box covers (default keeps them)")
    ap.add_argument("--ocr-dir", help="folder with det.onnx, rec.onnx, dict.txt (offline OCR models)")
    ap.add_argument("--debug", help="folder for detection drawings and text-free backgrounds")
    a = ap.parse_args()

    det = load_detector(a.weights or a.dets, **({"conf": a.conf, "imgsz": a.imgsz} if a.weights else {}))
    rb = Rebuilder(Ocr(a.ocr_dir), native_shapes=not a.no_native_shapes, keep_orphan_text=not a.detected_text_only)
    try:
        print("saved", convert(load_images(a.src, log=print), det, rb, a.out, a.debug))
    except NoSlides as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
