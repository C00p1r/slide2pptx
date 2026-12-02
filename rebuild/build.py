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

from . import fonts
from .text import CJK, alignment, build_blocks

SLIDE_W = 12192000   # 13.333 in, 16:9
FONTS = {"latin": "Arial", "cjk": "Microsoft JhengHei"}
# Where the first line's ink top sits below the text-box top, in em. Measured by
# rendering (rebuild/check.py) so the rebuilt text lands on the original text.
TOP_OFFSET = {"latin": 0.22, "cjk": 0.18}
# With exact line spacing the first baseline sits one line pitch minus this many em below
# the box top (measured: 0.98 em at 1.2 em spacing, 1.40 em at 1.6 em, for all fonts in fonts.py)
BASELINE_GAP = 0.217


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


def cutout(img, box, keep_rect=0.92):
    """Separate a picture / icon from what is around it inside its box.

    -> (fg, rect): fg is a bool mask over the whole image (the element's own pixels), rect is
    the tight [x, y, w, h] around it. A flat background around the box is removed by colour
    distance; a textured one with GrabCut. Elements that fill their box (photos, framed
    pictures) keep the whole rectangle.
    """
    H, W = img.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    x, y = max(0, x), max(0, y)
    w, h = min(W - x, w), min(H - y, h)
    full = np.zeros((H, W), bool)
    full[y:y + h, x:x + w] = True
    if w < 6 or h < 6:
        return full, [x, y, w, h]
    m = max(4, int(0.12 * max(w, h)))
    X0, Y0, X1, Y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    crop = img[Y0:Y1, X0:X1]
    inbox = np.zeros(crop.shape[:2], bool)
    inbox[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = True
    ring = crop[~inbox].reshape(-1, 3).astype(np.float32)
    bg = np.median(ring, 0)
    ring_d = np.linalg.norm(ring - bg, axis=1)
    if np.percentile(ring_d, 90) < 25:      # flat surroundings: colour distance is enough
        d = np.linalg.norm(crop.astype(np.float32) - bg, axis=2)
        fg = (d > max(30.0, 2 * np.percentile(ring_d, 95))) & inbox
    else:
        gc = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
        gc[inbox] = cv2.GC_PR_FGD
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(np.ascontiguousarray(crop[:, :, ::-1]), gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return full, [x, y, w, h]
        fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)) & inbox
    # tidy: close small gaps, fill enclosed holes (white inside a white-bordered icon), drop specks
    k = max(3, int(0.02 * max(w, h)) | 1)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        fg = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.02 * big]).astype(np.uint8)
    flood = fg.copy()
    cv2.floodFill(flood, np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8), (0, 0), 1)
    fg = (fg | (1 - flood)).astype(bool) & inbox
    share = fg.sum() / float(w * h)
    if share > keep_rect or share < 0.03:
        return full, [x, y, w, h]
    out = np.zeros((H, W), bool)
    out[Y0:Y1, X0:X1] = fg
    ys, xs = np.nonzero(out)
    return out, [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def _rgba(img, fg, rect):
    x, y, w, h = rect
    a = fg[y:y + h, x:x + w].astype(np.uint8) * 255
    if not a.all():
        a = cv2.GaussianBlur(a, (3, 3), 0)     # soft 1 px edge
    return np.dstack([img[y:y + h, x:x + w], a])


def _set_font(run, name, ea_name):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    for tag, val in (("a:ea", ea_name), ("a:cs", name)):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", val)
    # Without a language tag renderers pick their default CJK locale and draw
    # Simplified/Japanese glyph forms (e.g. bottom-left "：，").
    if CJK.search(run.text or ""):
        rPr.set("lang", "zh-TW")
        rPr.set("altLang", "en-US")
    else:
        rPr.set("lang", "en-US")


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
    def __init__(self, ocr, native_shapes=True, keep_orphan_text=True, default_fonts=None, match_fonts=True):
        self.ocr, self.native_shapes, self.keep_orphans = ocr, native_shapes, keep_orphan_text
        self.fonts = dict(FONTS, **(default_fonts or {}))
        self.match_fonts = match_fonts
        self.fonts_used = {}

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

        # pictures and icons: only the element's own pixels, not the background in its box
        cuts = [(d,) + cutout(clean, d["bbox"], keep_rect=0.97 if d["cls"] == "icon" else 0.85) for d in pics]

        # background: paint out everything that becomes its own object
        hole = np.zeros((H, W), bool)
        for d, fg, _ in cuts:
            hole |= cv2.dilate(fg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        for d, _ in shapes:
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

        for d, fg, (x, y, w, h) in sorted(cuts, key=lambda c: (c[0]["cls"] == "icon", -c[2][2] * c[2][3])):
            if w < 4 or h < 4:
                continue
            p = slide.shapes.add_picture(_png(_rgba(clean, fg, [x, y, w, h])), E(x), E(y), E(w), E(h))
            p.name = d["cls"]

        blocks = sorted(blocks, key=lambda b: (b.box[1], b.box[0]))
        picks = fonts.pick_consistent([self._font_scores(b) for b in blocks],
                                      [sum(len(s.text) for s in b.lines) for b in blocks])
        for b, pick in zip(blocks, picks):
            self._add_text(slide, b, E, pt_per_px, pick)

        n_cut = sum(not fg[y:y + h, x:x + w].all() for _, fg, (x, y, w, h) in cuts)
        return dict(lines=len(lines), text_boxes=len(blocks), cutouts=n_cut, pictures=sum(d["cls"] == "picture" for d in pics),
                    icons=sum(d["cls"] == "icon" for d in pics), shapes=len(shapes), clean=clean, background=bg)

    def _font_scores(self, b):
        cjk = any(CJK.search(s.text) for s in b.lines)
        samples = [(s.text, s.ink_mask) for s in sorted(b.lines, key=lambda s: -len(s.text))[:4]
                   if len(s.text.strip()) >= 2 and not s.vertical and s.ink_mask is not None and s.ink_mask.any()]
        if not samples or not self.match_fonts or np.median([m.shape[0] for _, m in samples]) < 14:
            return None    # tiny text: too few pixels to tell fonts apart, use the slide's main family
        return fonts.scores(samples, "cjk" if cjk else "latin")

    def _pick_font(self, b, cjk, picked=None):
        """Font family + weight: matched against the font set (picked), else a default."""
        if isinstance(picked, dict):     # no own match: the slide's main family, weight from strokes
            c = picked.get("cjk" if cjk else "latin")
            stroke = float(np.median([s.stroke for s in b.lines]))
            bold = stroke > (0.095 if b.cls == "title" else 0.105 if cjk else 0.125)
            if c is not None:
                return c, bold
        elif picked:
            return picked
        stroke = float(np.median([s.stroke for s in b.lines]))
        bold = stroke > (0.095 if b.cls == "title" else 0.105 if cjk else 0.125)
        name = self.fonts["cjk" if cjk else "latin"]
        return next((c for c in fonts.CANDIDATES if c.name == name), None), bold

    def _add_text(self, slide, b, E, pt_per_px, pick=None):
        cjk = any(CJK.search(s.text) for s in b.lines)
        script = "cjk" if cjk else "latin"
        size_px = float(np.median([s.size_px for s in b.lines]))
        if len(b.lines) > 1:
            bottoms = [s.ink[1] + s.ink[3] for s in b.lines]
            pitch = float(np.median(np.diff(bottoms)))
            size_px = min(size_px, pitch / 1.1)   # lines must not overlap
        else:
            pitch = 1.2 * size_px
        size_pt = max(6.0, round(size_px * pt_per_px * 2) / 2)
        size_px = size_pt / pt_per_px
        cand, bold = self._pick_font(b, cjk, pick)
        name = cand.name if cand else self.fonts[script]
        self.fonts_used[name + (" Bold" if bold else "")] = self.fonts_used.get(name + (" Bold" if bold else ""), 0) + 1
        first = b.lines[0]
        if first.vertical:
            return self._add_vertical(slide, b, E, pt_per_px, bold, name if cjk else self.fonts["cjk"])
        align = alignment(b)
        x, y, w, h = b.box
        if cand:   # put the first baseline where it is on the slide
            baseline = first.ink[1] + fonts.ink_above_baseline(first.text, cand, bold, size_px)
            top = baseline - (pitch - BASELINE_GAP * size_px)
        else:
            top = first.ink[1] - TOP_OFFSET[script] * size_px - max(0.0, pitch - 1.2 * size_px) / 2
        pad = 0.3 * size_px                # a little room so nothing wraps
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
            # fit the width: character spacing makes the line as long as on the slide; if the
            # text is longer than the slide's line even when tightened, this line gets smaller
            line_pt, spc = size_pt, 0
            n = len(s.text)
            if cand and n > 1:
                rw = fonts.ink_width(s.text, cand, bold, size_px)
                if rw:
                    per_gap = (s.ink[2] - rw) / (n - 1)
                    lo, hi = -0.06 * size_px, (1.5 if n <= 8 else 0.12) * size_px   # long lines: no letter-spread look
                    if per_gap < lo:
                        line_pt = max(6.0, round(size_pt * s.ink[2] / rw * 2) / 2)
                        rw2 = rw * line_pt / size_pt
                        per_gap = (s.ink[2] - rw2) / (n - 1)
                    spc = int(round(float(np.clip(per_gap, lo, hi)) * pt_per_px * 100))
            for text, color in self._colour_runs(s, cand, bold):
                run = para.add_run()
                run.text = text
                run.font.size = Pt(line_pt)
                run.font.bold = bold
                run.font.color.rgb = RGBColor(*color)
                _set_font(run, name, name if cjk else self.fonts["cjk"])
                if abs(spc) >= 10:
                    run._r.get_or_add_rPr().set("spc", str(spc))
        tb.name = b.cls

    @staticmethod
    def _colour_runs(s, cand, bold):
        """Split a line into runs of one colour each, using the colour of the ink columns
        under each character (character positions from the matched font's advances)."""
        if not s.palette or s.col_ids is None or not cand or len(s.text) < 2:
            return [(s.text, s.color)]
        path, index, _ = fonts.font_file(cand, bold)
        f = fonts._pil(path, index, 64)
        edges = [f.getlength(s.text[:i]) for i in range(len(s.text) + 1)]
        scale = len(s.col_ids) / max(1e-6, edges[-1])
        runs = []
        for i, ch in enumerate(s.text):
            c0, c1 = int(edges[i] * scale), max(int(edges[i] * scale) + 1, int(edges[i + 1] * scale))
            ids = s.col_ids[c0:c1]
            ids = ids[ids >= 0]
            k = int(np.bincount(ids).argmax()) if len(ids) and not ch.isspace() else (runs[-1][1] if runs else 0)
            if runs and runs[-1][1] == k:
                runs[-1][0] += ch
            else:
                runs.append([ch, k])
        return [(t, s.palette[k]) for t, k in runs]

    def _add_vertical(self, slide, b, E, pt_per_px, bold, name):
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
            _set_font(run, name, name)
        tb.name = b.cls
