"""Class-agnostic box proposals for shapes, pictures and icons with plain image processing.

No learning, so no synthetic-to-real gap at this stage: on the 20 labelled NotebookLM slides
these boxes cover 0.62 of icons and 0.54 of shapes at IoU 0.5 (YOLO R=0.5: 0.34 and 0.25).
They are not classified and most of them (~78 %) are background, so a classifier
(detector/objcls.py) decides what each one is.

How: text is masked out first (OCR line boxes, or label boxes on synthetic slides), then two
foreground maps are combined into contours:
  1. colour distance (Lab) to a heavily median-blurred copy of the slide = "local background",
     thresholded with Otsu;
  2. Canny edges.
Each map is closed with a 7x7 kernel and every contour of the hierarchy (RETR_TREE, so a card
and the icon on it are both proposed) becomes a box. Near-duplicates (IoU > 0.8) are dropped.
"""
import cv2
import numpy as np


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    i = ix * iy
    return i / (aw * ah + bw * bh - i + 1e-9)


def propose(img_rgb, text_boxes=(), work_w=640, blur=71, min_side=0.019, close=7, dedupe=0.8):
    """img_rgb: HxWx3 uint8. text_boxes: [x, y, w, h] in pixels to ignore. The slide is worked on
    at work_w pixels wide; min_side is the smallest box side as a share of the slide width.
    -> list of [x, y, w, h] in pixels of the original image, biggest first."""
    s = work_w / img_rgb.shape[1]
    sm = cv2.resize(img_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab_u8 = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    bg = cv2.medianBlur(lab_u8, blur | 1).astype(np.float32)
    dist = np.linalg.norm(lab_u8.astype(np.float32) - bg, axis=2)
    d8 = np.clip(dist * 2, 0, 255).astype(np.uint8)
    _, colour = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    tmask = np.zeros(gray.shape, np.uint8)
    for x, y, w, h in text_boxes:
        cv2.rectangle(tmask, (int(x * s) - 2, int(y * s) - 2), (int((x + w) * s) + 2, int((y + h) * s) + 2), 255, -1)
    area_max = 0.9 * gray.shape[0] * gray.shape[1]
    min_area = (min_side * work_w) ** 2
    cands = []
    for m in (colour, edges):
        m = m.copy()
        m[tmask > 0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
        contours, _ = cv2.findContours(m, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < min_area or w * h > area_max:
                continue
            cands.append([x / s, y / s, w / s, h / s])
    out = []
    for c in sorted(cands, key=lambda b: -b[2] * b[3]):
        if all(iou(c, o) < dedupe for o in out):
            out.append(c)
    return out
