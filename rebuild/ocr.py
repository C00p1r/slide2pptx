"""OCR backend: whole-slide text lines with RapidOCR (PP-OCRv5, ONNX, CPU is fine).

PP-OCRv5 reads Traditional Chinese, Simplified Chinese and English in one model;
the older PP-OCRv4 default turns Traditional text into Simplified, so v5 matters here.
The models download on first use. Offline, point SLIDE2PPTX_OCR_DIR at a folder holding
det.onnx, rec.onnx and dict.txt.
"""
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Line:
    box: list          # [x, y, w, h] in pixels, axis-aligned hull of the OCR polygon
    text: str
    score: float
    angle: float = 0.0  # degrees, slope of the polygon's top edge


FULLWIDTH = {",": "，", ":": "：", ";": "；", "?": "？", "!": "！"}


def cjk_punct(text):
    """OCR returns ASCII punctuation; after a Chinese character the slide has the full-width form."""
    from .text import CJK
    out = []
    for i, ch in enumerate(text):
        if ch in FULLWIDTH and i and CJK.search(text[i - 1]):
            ch = FULLWIDTH[ch]
        out.append(ch)
    return "".join(out)


KEEP = set("台凶秘")   # variants that are normal in Taiwan text; s2tw would rewrite them


def _simplified_only(ch):
    """True for a Han character that Big5 (Traditional) cannot encode, e.g. 题 / 说."""
    if not ("\u4e00" <= ch <= "\u9fff"):
        return False
    try:
        ch.encode("big5")
        return False
    except UnicodeEncodeError:
        return True


def to_traditional(texts):
    """PP-OCRv5 reads both scripts with one model and now and then emits a Simplified
    character on a Traditional slide (例题示范). If the slide is mostly Traditional,
    lines holding Simplified-only characters are converted with OpenCC (s2tw).
    Needs the optional `opencc-python-reimplemented`; without it texts pass through."""
    try:
        from opencc import OpenCC
    except ImportError:
        return texts
    s2t, t2s = OpenCC("s2tw"), OpenCC("t2s")
    joined = "".join(texts)
    trad = sum(1 for ch in joined if t2s.convert(ch) != ch)   # clearly Traditional glyphs
    simp = sum(1 for ch in joined if _simplified_only(ch))
    if simp == 0 or trad <= simp:      # nothing to fix, or the slide itself is Simplified
        return texts
    out = []
    for t in texts:
        if any(_simplified_only(ch) for ch in t):
            c = s2t.convert(t)
            t = "".join(a if a in KEEP else b for a, b in zip(t, c)) if len(c) == len(t) else c
        out.append(t)
    return out


class Ocr:
    def __init__(self, model_dir=None, min_score=0.5):
        from rapidocr import ModelType, OCRVersion, RapidOCR

        params = {"Det.ocr_version": OCRVersion.PPOCRV5, "Rec.ocr_version": OCRVersion.PPOCRV5,
                  "Det.model_type": ModelType.MOBILE, "Rec.model_type": ModelType.MOBILE,
                  "Global.use_cls": False, "Global.log_level": "warning"}
        model_dir = model_dir or os.environ.get("SLIDE2PPTX_OCR_DIR")
        if model_dir:
            params.update({"Det.model_path": os.path.join(model_dir, "det.onnx"),
                           "Rec.model_path": os.path.join(model_dir, "rec.onnx"),
                           "Rec.rec_keys_path": os.path.join(model_dir, "dict.txt")})
        try:
            self.engine = RapidOCR(params=params)
        except Exception:   # older rapidocr without the log_level key
            params.pop("Global.log_level")
            self.engine = RapidOCR(params=params)
        self.min_score = min_score

    def __call__(self, img_rgb):
        """img_rgb: HxWx3 uint8 -> list[Line], reading order not guaranteed."""
        r = self.engine(np.ascontiguousarray(img_rgb[:, :, ::-1]))   # RapidOCR wants BGR
        if r.boxes is None:
            return []
        out = []
        for poly, txt, s in zip(r.boxes, r.txts, r.scores):
            txt = cjk_punct(txt.strip()).replace("((", "(").replace("))", ")")
            if not txt or s < self.min_score or (len(txt) == 1 and s < 0.9):   # lone glyphs: often icons
                continue
            x0, y0 = poly.min(0)
            x1, y1 = poly.max(0)
            (tlx, tly), (trx, try_) = poly[0], poly[1]
            angle = float(np.degrees(np.arctan2(try_ - tly, trx - tlx)))
            out.append(Line([float(x0), float(y0), float(x1 - x0), float(y1 - y0)], txt, float(s), angle))
        for ln, t in zip(out, to_traditional([ln.text for ln in out])):
            ln.text = t
        return out
