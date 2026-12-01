"""Compose the editable slide.

Layers, bottom to top:
1. background: the slide image with rebuilt text (and moved pictures / icons / native
   shapes) painted out, set as the slide's background fill so it can't be dragged by accident
2. native shapes: only for flat-coloured shape boxes (textured or hand-drawn shapes stay
   in the background picture, which looks right and is still editable around them)
3. pictures, then icons: cropped from the text-free image
4. text boxes: real text, size, colour, bold, alignment, line spacing
"""
import io

import cv2
import numpy as np
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

from .text import CJK, alignment, build_blocks

SLIDE_W = 12192000   # 13.333 in, 16:9
FONTS = {"latin": "Arial", "cjk": "Microsoft JhengHei"}
# Where the first line's ink top sits below the text-box top, in em. Measured by
# rendering (rebuild/check.py) so the rebuilt text lands on the original text.
TOP_OFFSET = {"latin": 0.22, "cjk": 0.18}


def _png(arr, fmt="PNG", **kw):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, fmt, **kw)
    buf.seek(0)
    return buf


def _iou_cover(a, b):
    """share of box a covered by box b"""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, a[2] * a[3])


def _inpaint(img, mask, big=False):
    if not mask.any():
        return img
    if not big:
        return cv2.inpaint(img, mask.astype(np.uint8) * 255, 4, cv2.INPAINT_TELEA)
    # large holes: inpaint at quarter size (fast, smooth), paste only into the hole
    H, W = mask.shape
    s = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask.astype(np.uint8) * 255, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
    s = cv2.inpaint(s, cv2.dilate(m, np.ones((3, 3), np.uint8)), 6, cv2.INPAINT_TELEA)
    up = cv2.resize(s, (W, H), interpolation=cv2.INTER_LINEAR)
    out = img.copy()
    out[mask] = up[mask]
    return out


def flat_shape(img, box, skip_mask, min_share=0.75):
    """If the shape is mostly one flat colour (ignoring text and anything placed on it),
    return dict(fill, line, rounded), else None."""
    H, W = img.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    x, y = max(0, x), max(0, y)
    w, h = min(W - x, w), min(H - y, h)
    if w < 8 or h < 8:
        return None
    m = max(3, int(0.08 * min(w, h)))           # inner area, away from border and corners
    inner = img[y + m:y + h - m, x + m:x + w - m].reshape(-1, 3).astype(np.float32)
    inner = inner[~skip_mask[y + m:y + h - m, x + m:x + w - m].reshape(-1)]
    if len(inner) < 50:
        return None
    q = (inner // 16).astype(np.int32)
    keys, counts = np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2], return_counts=True)
    k = keys[counts.argmax()]
    mode = inner[(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]) == k].mean(0)
    near = np.linalg.norm(inner - mode, axis=1) < 20
    if near.mean() < min_share:
        return None
    fill = inner[near].mean(0)
    # whole box (corners included) must be fill or border: chevrons, arrows, circles stay in the picture
    full = img[y:y + h, x:x + w].reshape(-1, 3).astype(np.float32)[~skip_mask[y:y + h, x:x + w].reshape(-1)]
    edge_tol = 2 * max(2, int(0.02 * min(w, h))) * (w + h) / (w * h)   # share a 1-2 px border may take
    if (np.linalg.norm(full - fill, axis=1) < 30).mean() < 0.93 - edge_tol:
        return None
    # the box must hold the whole object: if the fill carries on past a side, it is a crop of
    # something bigger (a gradient bar, a panel) and a flat copy would show a seam
    g = max(3, int(0.02 * min(w, h)))
    sides = [(img[max(0, y - 2 * g):max(0, y - g), x:x + w], img[y + g:y + 2 * g, x:x + w]),
             (img[y + h + g:y + h + 2 * g, x:x + w], img[y + h - 2 * g:y + h - g, x:x + w]),
             (img[y:y + h, max(0, x - 2 * g):max(0, x - g)], img[y:y + h, x + g:x + 2 * g]),
             (img[y:y + h, x + w + g:x + w + 2 * g], img[y:y + h, x + w - 2 * g:x + w - g])]
    for out_, in_ in sides:
        if out_.size and in_.size:
            d = np.linalg.norm(np.median(out_.reshape(-1, 3), 0) - np.median(in_.reshape(-1, 3), 0))
            if d < 25:
                return None
    edge = img[y + h // 4:y + 3 * h // 4, x + 1:x + 3].reshape(-1, 3).astype(np.float32)   # left border strip
    line = np.median(edge, 0)
    has_line = np.linalg.norm(line - fill) > 40
    corner = img[y + 2, x + 2].astype(np.float32)
    rounded = np.linalg.norm(corner - fill) > 30 and (not has_line or np.linalg.norm(corner - line) > 30)
    return dict(fill=tuple(int(c) for c in fill), line=tuple(int(c) for c in line) if has_line else None,
                rounded=bool(rounded))


def _set_font(run, name, ea_name):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    for tag, val in (("a:ea", ea_name), ("a:cs", name)):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", val)


def _set_background(slide, arr):
    _, rid = slide.part.get_or_add_image_part(_png(arr, "JPEG", quality=92))
    cSld = slide._element.find(qn("p:cSld"))
    old = cSld.find(qn("p:bg"))
    if old is not None:
        cSld.remove(old)
    bg = etree.fromstring(
        '<p:bg xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<p:bgPr><a:blipFill dpi="0" rotWithShape="1"><a:blip r:embed="{rid}"/><a:srcRect/>'
        '<a:stretch><a:fillRect/></a:stretch></a:blipFill><a:effectLst/></p:bgPr></p:bg>')
    cSld.insert(0, bg)


class Rebuilder:
    def __init__(self, ocr, native_shapes=True, keep_orphan_text=True, fonts=None):
        self.ocr, self.native_shapes, self.keep_orphans = ocr, native_shapes, keep_orphan_text
        self.fonts = dict(FONTS, **(fonts or {}))

    def new_presentation(self, w_px, h_px):
        prs = Presentation()
        prs.slide_width = Emu(SLIDE_W)
        prs.slide_height = Emu(int(round(SLIDE_W * h_px / w_px)))
        return prs

    def add_slide(self, prs, img, dets):
        """img: HxWx3 RGB uint8, dets: detector output. Returns a summary dict."""
        H, W = img.shape[:2]
        emu = prs.slide_width / W
        E = lambda v: Emu(int(round(v * emu)))
        pt_per_px = prs.slide_width / 12700 / W

        lines = self.ocr(img)
        blocks = build_blocks(img, lines, dets, self.keep_orphans)
        text_mask = np.zeros((H, W), bool)
        for b in blocks:
            for s in b.lines:
                text_mask |= s.mask
        k = max(2, int(round(0.004 * W)))
        text_mask = cv2.dilate(text_mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        clean = _inpaint(img, text_mask)

        # pictures that are mostly rebuilt text are detector mistakes: skip them
        tboxes = [b.box for b in blocks]
        pics = [d for d in dets if d["cls"] in ("picture", "icon")
                and sum(_iou_cover(t, d["bbox"]) * t[2] * t[3] for t in tboxes) < 0.25 * d["bbox"][2] * d["bbox"][3]]
        shapes = []
        if self.native_shapes:
            skip = text_mask.copy()
            for d in pics:
                x, y, w, h = [int(round(v)) for v in d["bbox"]]
                skip[max(0, y):y + h, max(0, x):x + w] = True
            for d in dets:
                if d["cls"] == "shape":
                    st = flat_shape(img, d["bbox"], skip)
                    if st:
                        shapes.append((d, st))

        # background: paint out everything that becomes its own object
        hole = np.zeros((H, W), bool)
        for d in pics + [d for d, _ in shapes]:
            x, y, w, h = [int(round(v)) for v in d["bbox"]]
            hole[max(0, y):y + h, max(0, x):x + w] = True
        bg = _inpaint(clean, hole, big=True)

        slide = prs.slides.add_slide(prs.slide_layouts[6])
        _set_background(slide, bg)

        for d, st in sorted(shapes, key=lambda t: -t[0]["bbox"][2] * t[0]["bbox"][3]):
            x, y, w, h = d["bbox"]
            sp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if st["rounded"] else MSO_SHAPE.RECTANGLE,
                                        E(x), E(y), E(w), E(h))
            sp.fill.solid()
            sp.fill.fore_color.rgb = RGBColor(*st["fill"])
            if st["line"]:
                sp.line.color.rgb = RGBColor(*st["line"])
                sp.line.width = Pt(max(0.75, 0.003 * W * pt_per_px))
            else:
                sp.line.fill.background()
            if st["rounded"]:
                sp.adjustments[0] = 0.12
            sp.shadow.inherit = False
            sp.name = "shape"

        for d in sorted(pics, key=lambda d: (d["cls"] == "icon", -d["bbox"][2] * d["bbox"][3])):
            x, y, w, h = [int(round(v)) for v in d["bbox"]]
            x, y = max(0, x), max(0, y)
            w, h = min(W - x, w), min(H - y, h)
            if w < 4 or h < 4:
                continue
            p = slide.shapes.add_picture(_png(clean[y:y + h, x:x + w]), E(x), E(y), E(w), E(h))
            p.name = d["cls"]

        for b in sorted(blocks, key=lambda b: (b.box[1], b.box[0])):
            self._add_text(slide, b, E, pt_per_px)

        return dict(lines=len(lines), text_boxes=len(blocks), pictures=sum(d["cls"] == "picture" for d in pics),
                    icons=sum(d["cls"] == "icon" for d in pics), shapes=len(shapes), clean=clean, background=bg)

    def _add_text(self, slide, b, E, pt_per_px):
        cjk = any(CJK.search(s.text) for s in b.lines)
        script = "cjk" if cjk else "latin"
        size_px = float(np.median([s.size_px for s in b.lines]))
        size_pt = max(6.0, round(size_px * pt_per_px * 2) / 2)
        if len(b.lines) > 1:
            tops = [s.ink[1] + s.ink[3] for s in b.lines]   # baselines-ish: bottoms of ink
            pitch = float(np.median(np.diff(tops)))
            size_px = min(size_px, pitch / 1.1)   # lines must not overlap
            size_pt = max(6.0, round(size_px * pt_per_px * 2) / 2)
        else:
            pitch = 1.2 * size_px
        stroke = float(np.median([s.stroke for s in b.lines]))
        # stroke / em thresholds from synthetic slides with known bold (regular ~0.09, bold ~0.15)
        bold = stroke > (0.095 if b.cls == "title" else 0.105 if cjk else 0.125)
        align = alignment(b)
        x, y, w, h = b.box
        first = b.lines[0]
        if first.vertical:
            return self._add_vertical(slide, b, E, pt_per_px, bold)
        top = first.ink[1] - TOP_OFFSET[script] * size_px - max(0.0, pitch - 1.2 * size_px) / 2
        pad = 0.06 * w + 0.5 * size_px     # rendering fonts differ: leave room so nothing wraps
        left = {"left": x, "center": x - pad / 2, "right": x - pad}[align]
        tb = slide.shapes.add_textbox(E(left), E(top), E(w + pad), E(y + h - top + 0.3 * size_px))
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = False
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = MSO_ANCHOR.TOP
        for i, s in enumerate(b.lines):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            para.line_spacing = Pt(round(pitch * pt_per_px, 1))
            run = para.add_run()
            run.text = s.text
            run.font.size = Pt(size_pt)
            run.font.bold = bold
            run.font.color.rgb = RGBColor(*s.color)
            _set_font(run, self.fonts["cjk" if cjk else "latin"], self.fonts["cjk"])
        tb.name = b.cls

    def _add_vertical(self, slide, b, E, pt_per_px, bold):
        """Top-to-bottom CJK: one character per centred line (renders the same everywhere)."""
        s = b.lines[0]
        x, y, w, h = s.ink
        chars = [c for c in s.text if not c.isspace()]
        pitch = h / max(1, len(chars))
        size_pt = max(6.0, round(min(s.size_px, pitch) * pt_per_px * 2) / 2)
        top = y - TOP_OFFSET["cjk"] * s.size_px - max(0.0, pitch - 1.2 * s.size_px) / 2
        tb = slide.shapes.add_textbox(E(x - 0.25 * w), E(top), E(1.5 * w), E(h + 0.5 * s.size_px))
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = False
        tf.auto_size = MSO_AUTO_SIZE.NONE
        for i, c in enumerate(chars):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = PP_ALIGN.CENTER
            para.line_spacing = Pt(round(pitch * pt_per_px, 1))
            run = para.add_run()
            run.text = c
            run.font.size = Pt(size_pt)
            run.font.bold = bold
            run.font.color.rgb = RGBColor(*s.color)
            _set_font(run, self.fonts["cjk"], self.fonts["cjk"])
        tb.name = b.cls
