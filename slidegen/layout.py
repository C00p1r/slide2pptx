"""Random slide layouts. A slide spec is plain JSON-able data (+ picture files).

Coordinates are pixels on a 1280x720 canvas; build.py converts them to EMU.
"""
import os
import uuid

import numpy as np

from . import CANVAS_H as H, CANVAS_W as W, PX_PER_PT, content, fonts, nlm

INSET = 5  # text frame inner margin, px (same on all sides)

ROLES = {
    "title":    dict(cls="title", pt=(28, 46), words=(2, 7),  paras=(1, 1), max_lines=2),
    "subtitle": dict(cls="text",  pt=(16, 24), words=(4, 12), paras=(1, 1), max_lines=2),
    "heading":  dict(cls="text",  pt=(15, 22), words=(1, 4),  paras=(1, 1), max_lines=2, bold=True),
    "body":     dict(cls="text",  pt=(13, 20), words=(6, 22), paras=(1, 3)),
    "bullets":  dict(cls="text",  pt=(15, 24), words=(4, 14), paras=(2, 6), bullet=True),
    "caption":  dict(cls="text",  pt=(11, 15), words=(2, 8),  paras=(1, 1), max_lines=2),
    "stat":     dict(cls="text",  pt=(34, 58), number=True,   paras=(1, 1), max_lines=1, bold=True),
    "label":    dict(cls="text",  pt=(16, 28), number=True,   paras=(1, 1), max_lines=1, bold=True),
}


# ------------------------------------------------------------------ text

def _measure(paras, fam, bold, size_px, width, lang, bullet):
    indent = size_px * 1.2 if bullet else 0
    lh = fonts.line_height(fam, bold, size_px)
    gap = size_px * 0.35 if len(paras) > 1 else 0
    wrapped = [fonts.wrap(p, fam, bold, size_px, width - indent, lang) for p in paras]
    n_lines = [len(w) for w in wrapped]
    h = sum(n_lines) * lh + gap * (len(paras) - 1)
    # a single word wider than the box would be broken mid-word by PowerPoint: treat as not fitting
    if any(fonts.text_width(line, fam, bold, size_px) > width - indent for w in wrapped for line in w):
        h = float("inf")
    return h, n_lines


def make_text(rng, th, role, x, y, w, max_h, align="l", color=None, bold=None):
    r = ROLES[role]
    lang = th["lang"]
    latin = th["title_font"] if role == "title" else th["body_font"]
    if r.get("number"):
        lang = "en"
    measure_font = th["cjk_font"] if lang == "zh" else latin
    if bold is None:
        bold = th["title_bold"] if role == "title" else r.get("bold", bool(rng.random() < 0.08))
    width = w - 2 * INSET
    for attempt in range(10):
        pt = float(rng.uniform(*r["pt"])) * (0.9 ** attempt)
        size_px = pt * PX_PER_PT
        if r.get("number"):
            paras = [content.number_text(rng)] if role == "stat" else [str(int(rng.integers(1, 10))).zfill(2)]
        else:
            n = int(rng.integers(r["paras"][0], r["paras"][1] + 1))
            paras = [content.sentence(rng, int(rng.integers(*r["words"]) ), lang) for _ in range(n)]
            if role in ("title", "heading") and lang == "en" and rng.random() < 0.6:
                paras = [content.title_case(p) for p in paras]
        while True:
            h, nl = _measure(paras, measure_font, bold, size_px, width, lang, r.get("bullet"))
            too_many = r.get("max_lines") and sum(nl) > r["max_lines"]
            if (h + 2 * INSET <= max_h and not too_many) or len(paras) <= 1:
                break
            paras.pop()
        if h + 2 * INSET <= max_h and not too_many:
            lh = fonts.line_height(measure_font, bold, size_px)
            frame_h = h + 2 * INSET + 0.25 * lh
            return dict(
                kind="text", cls=r["cls"], role=role, box=[x, y, w, frame_h],
                paras=paras, bullet=bool(r.get("bullet")), font=latin,
                ea_font=th["cjk_font"] if lang == "zh" else None, lang=lang,
                size_pt=round(pt, 2), bold=bool(bold),
                italic=bool(role in ("caption", "subtitle") and rng.random() < 0.15),
                color=list(color or (th["text"] if role != "caption" else th["muted"])),
                align=align,
            )
    return None


# --------------------------------------------------------------- helpers

class Builder:
    def __init__(self, rng, th, assets_dir, photo_dir, nlm_assets=None):
        self.rng, self.th, self.assets, self.photo_dir = rng, th, assets_dir, photo_dir
        self.nlm = nlm_assets is not None          # NotebookLM-style slide (slidegen/nlm.py)
        self.nlm_assets = nlm_assets or {}
        self.els = []

    def add(self, el):
        if el is not None:
            self.els.append(el)
        return el

    def text(self, role, x, y, w, max_h, **kw):
        if self.nlm and role in ("body", "bullets", "heading") and w > 220 and self.rng.random() < 0.2:
            return self._text_with_icon(role, x, y, w, max_h, **kw)
        return self.add(make_text(self.rng, self.th, role, x, y, w, max_h, **kw))

    def _text_with_icon(self, role, x, y, w, max_h, **kw):
        """A small icon in front of the first line ("💡 Key point ..."), as in many AI decks."""
        size = ROLES[role]["pt"][1] * 96 / 72 * self.rng.uniform(0.9, 1.4)
        gap = self.rng.uniform(4, 12)
        el = make_text(self.rng, self.th, role, x + size + gap, y, w - size - gap, max_h, **kw)
        if el is not None:
            line_h = el["size_pt"] * 96 / 72 * 1.2
            self.icon(x + size / 2, y + INSET + line_h / 2, size)
        return self.add(el)

    def shape(self, kind, box, fill, alpha=None, line=None, line_w=0):
        x, y, w, h = box
        if (self.nlm and kind in ("rect", "rounded") and fill is not None and w >= 60 and h >= 40
                and self.rng.random() < 0.5):
            img, style = nlm.sketch_shape(self.rng, self.th, w, h, fill)
            return self.add(dict(kind="picture", cls="shape", style=style, box=list(map(float, box)),
                                 src=self._save(img, "shape")))
        el = dict(kind="shape", cls="shape", shape=kind, box=list(map(float, box)),
                  fill=list(fill) if fill is not None else None, alpha=alpha,
                  line=list(line) if line else None, line_w=line_w)
        if kind == "rounded":
            el["radius"] = float(self.rng.uniform(0.03, 0.15))
        return self.add(el)

    def _save(self, img, prefix):
        # uuid: names must never collide across slides in the same batch
        path = os.path.join(self.assets, f"{prefix}_{uuid.uuid4().hex}.png")
        img.save(path)
        return path

    def picture(self, box):
        x, y, w, h = box
        img = content.picture(self.rng, w, h, self.th, self.photo_dir)
        return self.add(dict(kind="picture", cls="picture", box=list(map(float, box)),
                             src=self._save(img, "pic")))

    def icon(self, cx, cy, size):
        img = nlm.icon(self.rng, self.th, self.nlm_assets) if self.nlm else None
        if img is None:
            img = content.icon(self.rng, self.th)
        s = size / max(img.width, img.height)
        w, h = img.width * s, img.height * s
        return self.add(dict(kind="icon", cls="icon", box=[cx - w / 2, cy - h / 2, w, h],
                             src=self._save(img, "icon")))

    def arrow(self, p0, p1, **kw):
        """NotebookLM-style arrow / connector from p0 to p1, labelled shape."""
        img, box, style = nlm.random_arrow(self.rng, self.th, p0, p1, **kw)
        if img is None:
            return None
        return self.add(dict(kind="picture", cls="shape", style=style, box=list(map(float, box)),
                             src=self._save(img, "arrow")))

    def path_arrow(self, path, color, style, **kw):
        r = nlm.arrow(self.rng, self.th, path, color, **kw)
        if r is None:
            return None
        return self.add(dict(kind="picture", cls="shape", style=style, box=list(map(float, r[1])),
                             src=self._save(r[0], "arrow")))

    def block_arrow(self, box, direction, fill):
        img = nlm.block_arrow(self.rng, self.th, box[2], box[3], direction, fill)
        return self.add(dict(kind="picture", cls="shape", style="arrow_block", box=list(map(float, box)),
                             src=self._save(img, "arrow")))

    def frame(self, box, at=None):
        """Outline-only container frame (a frame around other frames). Inserted at index `at`
        so it is drawn behind what it encloses."""
        th = self.th
        el = dict(kind="shape", cls="shape", shape=self.card_kind(), box=list(map(float, box)),
                  fill=list(th["card"]) if self.rng.random() < 0.3 else None, alpha=None,
                  line=list(th["accent"] if self.rng.random() < 0.5 else th["muted"]),
                  line_w=float(self.rng.uniform(1.0, 3.0)))
        if el["shape"] == "rounded":
            el["radius"] = float(self.rng.uniform(0.02, 0.08))
        self.els.insert(len(self.els) if at is None else at, el)
        return el

    def card_kind(self):
        return "rounded" if self.th["rounded"] else "rect"


def _title(b, m, top=None, align="l", max_h=0.24):
    y = top if top is not None else m * 0.7
    t = b.text("title", m, y, W - 2 * m, H * max_h, align=align,
               color=b.th["accent"] if b.rng.random() < 0.3 else None)
    bottom = (t["box"][1] + t["box"][3]) if t else y
    if t and b.nlm and b.rng.random() < 0.3:   # marker stroke behind the lower half of the title
        tw = min(t["box"][2], b.rng.uniform(0.4, 1.0) * t["box"][2])
        hh = t["box"][3] * b.rng.uniform(0.25, 0.45)
        tx = t["box"][0] + (t["box"][2] - tw) * (0.5 if align == "c" else 0)
        box = [tx, bottom - hh - 4, tw, hh]
        hl = dict(kind="picture", cls="shape", style="highlighter", box=box,
                  src=b._save(nlm.highlighter(b.rng, tw, hh), "hl"))
        b.els.insert(b.els.index(t), hl)       # drawn first, so the title stays on top
    elif b.rng.random() < 0.35:   # accent bar under the title
        bw = b.rng.uniform(60, 200)
        bx = m if align == "l" else (W - bw) / 2
        b.shape("rect", [bx, bottom + 4, bw, b.rng.uniform(4, 8)], b.th["accent"])
        bottom += 14
    return bottom + b.rng.uniform(14, 34)


def _footer(b, m):
    if b.rng.random() < 0.3:
        b.text("caption", W - m - 60, H - m * 0.6 - 18, 60, 40, align="r",
               color=b.th["muted"])
    if b.rng.random() < 0.15:
        b.text("caption", m, H - m * 0.6 - 18, 300, 40, color=b.th["muted"])


# --------------------------------------------------------------- layouts

def t_title(b, m):
    rng, th = b.rng, b.th
    split = rng.random() < 0.4
    tw = (W - 2 * m) * (0.5 if split else 1.0)
    align = "l" if split or rng.random() < 0.5 else "c"
    y = H * rng.uniform(0.28, 0.4)
    t = b.text("title", m, y, tw, H * 0.35, align=align)
    if t:
        b.text("subtitle", m, t["box"][1] + t["box"][3] + 10, tw, H * 0.2, align=align,
               color=th["muted"])
    if split:
        px = m + tw + 30
        b.picture([px, m, W - px - m * (0 if rng.random() < 0.5 else 1), H - 2 * m])
    elif rng.random() < 0.5:
        b.shape("rect", [0, H - rng.uniform(10, 40), W, 40], th["accent"])


def t_bullets(b, m):
    rng = b.rng
    y = _title(b, m)
    w = (W - 2 * m) * b.rng.uniform(0.7, 1.0)
    b.text("bullets", m, y, w, H - y - m)
    if w < (W - 2 * m) * 0.8 and rng.random() < 0.6:     # decorative icon in the free space
        free = W - m - (m + w)
        size = min(free * 0.7, rng.uniform(80, 180))
        b.icon(m + w + free / 2, y + (H - y - m) / 2, size)
    _footer(b, m)


def t_split(b, m):
    rng = b.rng
    y = _title(b, m)
    frac = rng.uniform(0.4, 0.58)
    gap = rng.uniform(24, 60)
    tw = (W - 2 * m - gap) * frac
    pw = W - 2 * m - gap - tw
    left_text = rng.random() < 0.6
    tx = m if left_text else m + pw + gap
    px = m + tw + gap if left_text else m
    role = "bullets" if rng.random() < 0.6 else "body"
    b.text(role, tx, y, tw, H - y - m)
    ph = min(H - y - m, pw * rng.uniform(0.55, 1.0))
    b.picture([px, y, pw, ph])
    _footer(b, m)


def t_cards(b, m):
    rng, th = b.rng, b.th
    y = _title(b, m)
    k = int(rng.integers(2, 5))
    grid = k == 4 and rng.random() < 0.4
    cols, rows = (2, 2) if grid else (k, 1)
    gap = rng.uniform(16, 36)
    # NotebookLM extras (drawn only on nlm slides, so old datasets reproduce)
    connect = b.nlm and rng.random() < 0.45     # arrows / connectors between cards
    header = b.nlm and rng.random() < 0.3       # coloured header band = frame inside the card
    inner = b.nlm and rng.random() < 0.25       # small boxes stacked inside the card
    container = b.nlm and rng.random() < 0.25   # one frame around all cards
    if connect:
        gap = rng.uniform(46, 90)
    if container:
        y += 14
        m2 = m + rng.uniform(12, 24)
    else:
        m2 = m
    at = len(b.els)
    cw = (W - 2 * m2 - gap * (cols - 1)) / cols
    ch = (H - y - m2 - gap * (rows - 1)) / rows
    ch = min(ch, rng.uniform(0.7, 1.0) * ch + 40)
    outline = th["muted"] if rng.random() < 0.3 else None
    with_icon = rng.random() < 0.85 and not header
    fit_cards = rows == 1 and rng.random() < 0.6
    cards, bottoms = [], []
    for i in range(k):
        cx = m2 + (i % cols) * (cw + gap)
        cy = y + (i // cols) * (ch + gap)
        card = b.shape(b.card_kind(), [cx, cy, cw, ch], th["card"], line=outline, line_w=1)
        pad = rng.uniform(14, 26)
        iy = cy + pad
        if header:
            bh = rng.uniform(42, 64)
            b.shape("rect" if rng.random() < 0.6 else b.card_kind(), [cx, cy, cw, bh],
                    th["accent"] if i % 2 == 0 or rng.random() < 0.5 else th["accent2"])
            b.text("heading", cx + pad * 0.6, cy + 4, cw - 1.2 * pad, bh - 6,
                   color=(255, 255, 255) if rng.random() < 0.8 else th["text"])
            iy = cy + bh + pad * 0.6
            if inner:
                iy = _inner_boxes(b, cx + pad * 0.6, iy, cw - 1.2 * pad, cy + ch - iy - pad * 0.6)
            else:
                body = b.text("body", cx + pad, iy, cw - 2 * pad, cy + ch - iy - pad)
                iy = body["box"][1] + body["box"][3] if body else iy
            cards.append(card)
            bottoms.append(iy + pad)
            continue
        if with_icon:
            size = min(56, ch * 0.22)
            icx = cx + pad + size / 2 if rng.random() < 0.6 else cx + cw / 2
            if rng.random() < 0.4:
                b.shape("oval", [icx - size * 0.7, iy, size * 1.4, size * 1.4], th["accent"])
                b.icon(icx, iy + size * 0.7, size * 0.8)
                iy += size * 1.4 + 10
            else:
                b.icon(icx, iy + size / 2, size)
                iy += size + 10
        hd = b.text("heading", cx + pad, iy, cw - 2 * pad, ch * 0.3)
        if hd:
            iy = hd["box"][1] + hd["box"][3] + 4
        if inner:
            iy = _inner_boxes(b, cx + pad * 0.6, iy, cw - 1.2 * pad, cy + ch - iy - pad * 0.6)
            cards.append(card)
            bottoms.append(iy + pad)
            continue
        body = b.text("body", cx + pad, iy, cw - 2 * pad, cy + ch - iy - pad)
        cards.append(card)
        bottoms.append((body["box"][1] + body["box"][3] if body else iy) + pad)
    if fit_cards:                   # shrink all cards to the tallest content
        for card in cards:
            card["box"][3] = min(card["box"][3], max(bottoms) - card["box"][1])
    if connect:
        _connect_row(b, [c["box"] for c in cards[:cols]])
        if rows == 2:
            _connect_row(b, [c["box"] for c in cards[cols:]])
    if container:
        x0 = min(c["box"][0] for c in cards) - (m2 - m)
        y0 = min(c["box"][1] for c in cards) - (m2 - m)
        x1 = max(c["box"][0] + c["box"][2] for c in cards) + (m2 - m)
        y1 = max(c["box"][1] + c["box"][3] for c in cards) + (m2 - m)
        b.frame([x0, y0, x1 - x0, min(y1, H - 4) - y0], at=at)


def _inner_boxes(b, x, y, w, max_h):
    """2-3 small filled boxes stacked inside a card, each with a short text: frame in a frame."""
    rng, th = b.rng, b.th
    n = int(rng.integers(2, 4))
    gap = rng.uniform(8, 14)
    bh = min(70.0, (max_h - gap * (n - 1)) / n)
    if bh < 34 or w < 60:
        return y
    fill = th["bg"] if rng.random() < 0.5 else th["accent2"]
    for j in range(n):
        by = y + j * (bh + gap)
        b.shape(b.card_kind(), [x, by, w, bh], fill)
        b.text("caption" if rng.random() < 0.5 else "body", x + 8, by + 4, w - 16, bh - 8)
    return y + n * (bh + gap) - gap


def _connect_row(b, boxes):
    """Arrows or connector lines across the gaps between neighbouring boxes in a row."""
    rng, th = b.rng, b.th
    color = th["accent"] if rng.random() < 0.6 else th["muted"]
    fy = rng.uniform(0.3, 0.6)
    style = str(rng.choice(["line", "line", "connector", "dashed", "block", "curve"]))
    for a, c in zip(boxes, boxes[1:]):
        x0, x1 = a[0] + a[2], c[0]
        g = x1 - x0
        if g < 24:
            continue
        cy = min(a[1] + a[3] * fy, c[1] + c[3] * fy)
        if style == "block":
            bw, bh = g * rng.uniform(0.5, 0.8), rng.uniform(22, 40)
            b.block_arrow([x0 + (g - bw) / 2, cy - bh / 2, bw, bh], "r", color)
        else:
            m = rng.uniform(4, 10)
            b.arrow((x0 + m, cy), (x1 - m, cy), color=color, kinds=[style])


def t_hero(b, m):
    rng, th = b.rng, b.th
    full = rng.random() < 0.6
    if full:
        b.picture([0, 0, W, H])
        dark = (10, 10, 20)
        if rng.random() < 0.5:
            b.shape("rect", [0, 0, W, H], dark, alpha=rng.uniform(0.35, 0.65))
            box = [m, H * 0.3, W * 0.6, H * 0.5]
        else:
            box = [m, H * rng.uniform(0.25, 0.45), W * rng.uniform(0.45, 0.6), H * 0.42]
            b.shape(b.card_kind(), [box[0] - 20, box[1] - 20, box[2] + 40, box[3] + 40],
                    dark, alpha=rng.uniform(0.5, 0.8))
        white = (250, 250, 250)
        t = b.text("title", box[0], box[1], box[2], box[3] * 0.6, color=white)
        if t:
            ty = t["box"][1] + t["box"][3] + 8
            b.text("subtitle", box[0], ty, box[2], box[1] + box[3] - ty, color=(220, 220, 220))
    else:
        side = rng.random() < 0.5
        pw = W * rng.uniform(0.38, 0.5)
        b.picture([0 if side else W - pw, 0, pw, H])
        tx = pw + m if side else m
        tw = W - pw - 2 * m
        t = b.text("title", tx, H * 0.25, tw, H * 0.3)
        if t:
            ty = t["box"][1] + t["box"][3] + 12
            b.text("body", tx, ty, tw, H - ty - m)


def t_gallery(b, m):
    rng = b.rng
    y = _title(b, m)
    k = int(rng.integers(2, 7))
    cols = k if k <= 3 else int(np.ceil(k / 2))
    rows = int(np.ceil(k / cols))
    gap = rng.uniform(16, 30)
    cw = (W - 2 * m - gap * (cols - 1)) / cols
    cap = rng.random() < 0.7
    cell_h = (H - y - m - gap * (rows - 1)) / rows
    ph = cell_h - (36 if cap else 0)
    for i in range(k):
        cx = m + (i % cols) * (cw + gap)
        cy = y + (i // cols) * (cell_h + gap)
        b.picture([cx, cy, cw, ph])
        if cap:
            b.text("caption", cx, cy + ph + 4, cw, 34, align=rng.choice(["l", "c"]))


def t_stats(b, m):
    rng, th = b.rng, b.th
    y = _title(b, m)
    k = int(rng.integers(2, 5))
    gap = rng.uniform(20, 40)
    cw = (W - 2 * m - gap * (k - 1)) / k
    on_card = rng.random() < 0.5
    stat_icons = rng.random() < 0.5
    ch = min(H - y - m, 360 if stat_icons else 300)
    for i in range(k):
        cx = m + i * (cw + gap)
        if on_card:
            b.shape(b.card_kind(), [cx, y, cw, ch], th["card"])
        sy0 = y + 20
        if stat_icons:
            size = rng.uniform(36, 56)
            b.icon(cx + cw / 2, sy0 + size / 2, size)
            sy0 += size + 8
        st = b.text("stat", cx + 10, sy0, cw - 20, 110, align="c", color=th["accent"])
        if st:
            sy = st["box"][1] + st["box"][3] + 6
            b.text("caption" if rng.random() < 0.5 else "body", cx + 14, sy, cw - 28,
                   y + ch - sy - 10, align="c")


def t_process(b, m):
    rng, th = b.rng, b.th
    y = _title(b, m)
    k = int(rng.integers(3, 6))
    gap = rng.uniform(16, 36)
    cw = (W - 2 * m - gap * (k - 1)) / k
    kind = rng.choice(["oval", "chevron", "rounded"])
    sh = min(90, cw * 0.6) if kind == "oval" else 70
    sw = sh if kind == "oval" else cw
    step_icons = rng.random() < 0.4
    if b.nlm and kind != "chevron" and rng.random() < 0.6:   # arrows between steps
        steps = []
        for i in range(k):
            sx = m + i * (cw + gap) + (cw - sw) / 2
            steps.append([sx, y, sw, sh])
        if sw > cw - 40:          # widen gaps so an arrow fits
            sw = cw - 40
            steps = [[m + i * (cw + gap) + 20, y, sw, sh] for i in range(k)]
        _connect_row(b, steps)
    elif kind == "oval" and rng.random() < 0.7:     # connector line behind circles
        b.shape("rect", [m + cw / 2, y + sh / 2 - 2, W - 2 * m - cw, 4], th["muted"])
    for i in range(k):
        cx = m + i * (cw + gap)
        sx = cx + (cw - sw) / 2
        b.shape(kind, [sx, y, sw, sh], th["accent"] if i % 2 == 0 or rng.random() < 0.5 else th["accent2"])
        if step_icons:
            b.icon(sx + sw / 2, y + sh / 2, sh * 0.55)
        else:
            b.text("label", sx + 6, y + sh / 2 - 26, sw - 12, 52, align="c", color=(255, 255, 255))
        hd = b.text("heading", cx, y + sh + 16, cw, 70, align="c")
        ty = (hd["box"][1] + hd["box"][3] + 4) if hd else y + sh + 16
        b.text("body", cx, ty, cw, H - ty - m, align="c")


def t_iconlist(b, m):
    """Rows of icon + heading + text: very common in AI-generated decks."""
    rng, th = b.rng, b.th
    y = _title(b, m)
    k = int(rng.integers(3, 7))
    cols = 2 if k >= 4 and rng.random() < 0.6 else 1
    rows = int(np.ceil(k / cols))
    gap = rng.uniform(12, 24)
    cw = (W - 2 * m - 40 * (cols - 1)) / cols
    rh = (H - y - m - gap * (rows - 1)) / rows
    size = min(rh * 0.7, rng.uniform(36, 60))
    circle = rng.random() < 0.4
    for i in range(k):
        cx = m + (i % cols) * (cw + 40)
        cy = y + (i // cols) * (rh + gap)
        icx, icy = cx + size * 0.7, cy + size * 0.7
        if circle:
            b.shape("oval", [icx - size * 0.7, icy - size * 0.7, size * 1.4, size * 1.4],
                    th["accent"] if rng.random() < 0.7 else th["card"])
            b.icon(icx, icy, size * 0.8)
        else:
            b.icon(icx, icy, size)
        tx = cx + size * 1.4 + 16
        hd = b.text("heading", tx, cy, cx + cw - tx, rh * 0.45)
        ty = (hd["box"][1] + hd["box"][3]) if hd else cy
        if rh - (ty - cy) > 30:
            b.text("body", tx, ty, cx + cw - tx, cy + rh - ty)


def _node(b, box, filled):
    """A box in a diagram: card or accent fill, optional icon, a heading or label inside."""
    rng, th = b.rng, b.th
    x, y, w, h = box
    fill = th["accent"] if filled else th["card"]
    b.shape(b.card_kind() if rng.random() < 0.8 else "oval", box, fill,
            line=th["muted"] if not filled and rng.random() < 0.4 else None, line_w=1)
    col = (255, 255, 255) if filled else None
    ty = y + 8
    if h > 90 and w > 70 and rng.random() < 0.5:
        size = min(44, h * 0.3)
        b.icon(x + w / 2, y + 8 + size / 2, size)
        ty += size + 6
    b.text("heading", x + 8, ty, w - 16, y + h - ty - 6, align="c", color=col)


def t_flow(b, m):
    """Diagram slides (nlm only): boxes joined by arrows, cycles, hub-and-spoke, frames in frames.

    The arrows are what the detector missed most on real NotebookLM slides (TRACE 2026-12-06).
    """
    rng, th = b.rng, b.th
    y = _title(b, m)
    kind = str(rng.choice(["row", "row", "cycle", "hub", "column"]))
    filled = rng.random() < 0.5
    at = len(b.els)
    if kind == "row":
        k = int(rng.integers(3, 6))
        gap = rng.uniform(50, 100)
        cw = (W - 2 * m - gap * (k - 1)) / k
        loop = rng.random() < 0.45
        avail = H - y - m - (110 if loop else 0)
        ch = min(avail, rng.uniform(90, 220))
        by = y + (avail - ch) * rng.uniform(0, 0.4)
        boxes = [[m + i * (cw + gap), by, cw, ch] for i in range(k)]
        for bx in boxes:
            _node(b, bx, filled)
        _connect_row(b, boxes)
        bottom = boxes[0][1] + ch
        if loop:                                 # cycle arrow under the row, back to the start
            x0 = boxes[0][0] + cw / 2
            x1 = boxes[-1][0] + cw / 2
            ry = rng.uniform(40, min(100, H - m - bottom - 10))
            path = nlm.path_arc((x0 + x1) / 2, bottom + 8, (x1 - x0) / 2, ry, 0, 180)
            b.path_arrow(path, th["accent"] if rng.random() < 0.6 else th["muted"], "arrow_cycle",
                         width=float(rng.choice([2, 3, 4, 6])), head=str(rng.choice(["tri", "wide", "open"])),
                         dashed=rng.random() < 0.3, glow=th["dark"] and rng.random() < 0.4)
            if rng.random() < 0.6:
                b.text("caption", (x0 + x1) / 2 - 150, bottom + 8 + ry * 0.35, 300, ry * 0.6, align="c")
        else:
            for bx in boxes:
                if bottom + 60 < H - m:
                    b.text("body", bx[0], bottom + 10, cw, H - m - bottom - 10, align="c")
    elif kind == "cycle":
        n = int(rng.integers(3, 7))
        cx, cy = W / 2, (y + H - m) / 2
        ry = (H - m - y) / 2 - 50
        rx = min(W / 2 - m - 90, ry * rng.uniform(1.2, 2.2))
        nw, nh = rng.uniform(130, 190), rng.uniform(60, 90)
        a0 = rng.uniform(-90, -60)
        angs = [a0 + 360 * i / n for i in range(n)]
        for a in angs:
            px, py = cx + rx * np.cos(np.radians(a)), cy + ry * np.sin(np.radians(a))
            _node(b, [px - nw / 2, py - nh / 2, nw, nh], filled)
        color = th["accent"] if rng.random() < 0.6 else th["muted"]
        width = float(rng.choice([2, 3, 4]))
        head = str(rng.choice(["tri", "open", "wide"]))
        trim = np.degrees(max(nw, nh) * 0.5 / max(rx, ry)) + 2
        for a in angs:
            path = nlm.path_arc(cx, cy, rx, ry, a + trim, a + 360 / n - trim, n=30)
            b.path_arrow(path, color, "arrow_cycle", width=width, head=head)
        if rng.random() < 0.6:
            b.text("heading", cx - rx * 0.5, cy - 30, rx, 60, align="c")
    elif kind == "hub":
        k = int(rng.integers(2, 5))
        hw, hh = rng.uniform(180, 280), rng.uniform(90, 160)
        hx, hy = m, (y + H - m) / 2 - hh / 2
        _node(b, [hx, hy, hw, hh], True)
        bw = rng.uniform(260, 420)
        bx = W - m - bw
        gap = rng.uniform(14, 30)
        bh = min(110.0, (H - m - y - gap * (k - 1)) / k)
        y0 = (y + H - m) / 2 - (k * bh + (k - 1) * gap) / 2
        style = str(rng.choice(["elbow", "line", "curve"]))
        color = th["accent"] if rng.random() < 0.6 else th["muted"]
        for i in range(k):
            by = y0 + i * (bh + gap)
            _node(b, [bx, by, bw, bh], filled and rng.random() < 0.5)
            b.arrow((hx + hw + 8, hy + hh / 2), (bx - 8, by + bh / 2), color=color, kinds=[style])
    else:                                        # column: steps top to bottom, text beside each
        k = int(rng.integers(3, 5))
        gap = rng.uniform(34, 56)
        bh = (H - m - y - gap * (k - 1)) / k
        bw = rng.uniform(220, 360)
        bx = m + rng.uniform(0, 60)
        color = th["accent"] if rng.random() < 0.6 else th["muted"]
        for i in range(k):
            by = y + i * (bh + gap)
            _node(b, [bx, by, bw, bh], filled)
            b.text("body", bx + bw + 30, by, W - m - bx - bw - 30, bh)
            if i < k - 1:
                if rng.random() < 0.3:
                    b.block_arrow([bx + bw / 2 - 14, by + bh + 4, 28, gap - 8], "d", color)
                else:
                    b.arrow((bx + bw / 2, by + bh + 4), (bx + bw / 2, by + bh + gap - 4), color=color,
                            kinds=["line", "dashed", "connector"])
    if rng.random() < 0.25 and len(b.els) > at:  # frame around the whole diagram
        bx = [el["box"] for el in b.els[at:]]
        x0 = max(4, min(v[0] for v in bx) - 16)
        y0 = max(4, min(v[1] for v in bx) - 16)
        x1 = min(W - 4, max(v[0] + v[2] for v in bx) + 16)
        y1 = min(H - 4, max(v[1] + v[3] for v in bx) + 16)
        b.frame([x0, y0, x1 - x0, y1 - y0], at=at)


def _overlaps(box, placed, pad=8):
    x, y, w, h = box
    for px, py, pw, ph in placed:
        if x < px + pw + pad and px < x + w + pad and y < py + ph + pad and py < y + h + pad:
            return True
    return False


def t_random(b, m):
    """Domain randomisation: element types scattered at random, no overlaps.

    Not chosen by template weight; used only through --random-ratio.
    """
    rng, th = b.rng, b.th
    placed = []
    if rng.random() < 0.5:                       # keep a normal title half the time
        y0 = _title(b, m)
        placed.append([0, 0, W, y0 - 10])
    else:                                        # or put it anywhere
        w = rng.uniform(300, W - 2 * m)
        el = make_text(rng, th, "title", rng.uniform(0, W - w), rng.uniform(0, H * 0.8), w, H * 0.3)
        if el:
            b.add(el)
            placed.append(el["box"])
    n = int(rng.integers(4, 13))
    for _ in range(n * 6):                       # attempts
        if len(placed) > n:
            break
        kind = rng.choice(["text", "text", "shape", "picture", "icon", "card"] + (["arrow"] if b.nlm else []))
        if kind == "arrow":
            L = rng.uniform(50, 320)
            a = rng.uniform(0, 2 * np.pi) if rng.random() < 0.4 else rng.choice([0, np.pi / 2, np.pi, -np.pi / 2])
            p0 = (rng.uniform(20, W - 20), rng.uniform(20, H - 20))
            p1 = (p0[0] + L * np.cos(a), p0[1] + L * np.sin(a))
            pad = 16
            box = [min(p0[0], p1[0]) - pad, min(p0[1], p1[1]) - pad, abs(p1[0] - p0[0]) + 2 * pad,
                   abs(p1[1] - p0[1]) + 2 * pad]
            if 0 <= box[0] and box[0] + box[2] <= W and 0 <= box[1] and box[1] + box[3] <= H \
                    and not _overlaps(box, placed):
                el = b.arrow(p0, p1)
                if el:
                    placed.append(el["box"])
            continue
        if kind == "icon":
            size = rng.uniform(28, 120)
            box = [rng.uniform(0, W - size), rng.uniform(0, H - size), size, size]
            if not _overlaps(box, placed):
                b.icon(box[0] + size / 2, box[1] + size / 2, size)
                placed.append(box)
            continue
        w, h = rng.uniform(60, 600), rng.uniform(40, 360)
        box = [rng.uniform(0, W - w), rng.uniform(0, H - h), w, h]
        if kind == "text":
            role = str(rng.choice(["body", "bullets", "heading", "caption", "stat", "subtitle"]))
            el = make_text(rng, th, role, box[0], box[1], max(w, 120), h,
                           align=str(rng.choice(["l", "c", "r"])))
            if el and not _overlaps(el["box"], placed):
                b.add(el)
                placed.append(el["box"])
        elif _overlaps(box, placed):
            continue
        elif kind == "shape":
            b.shape(str(rng.choice(list(("rect", "rounded", "oval", "chevron", "pentagon")))), box,
                    th["accent"] if rng.random() < 0.5 else th["accent2"])
            placed.append(box)
        elif kind == "picture":
            b.picture(box)
            placed.append(box)
        else:                                    # card: shape with text on top
            b.shape(b.card_kind(), box, th["card"])
            b.text("body", box[0] + 12, box[1] + 12, w - 24, h - 24)
            placed.append(box)


LAYOUTS = {
    "title": (t_title, 1.0), "bullets": (t_bullets, 1.2), "split": (t_split, 1.6),
    "cards": (t_cards, 1.6), "hero": (t_hero, 0.8), "gallery": (t_gallery, 0.8),
    "stats": (t_stats, 0.8), "process": (t_process, 1.0), "iconlist": (t_iconlist, 1.2),
}


def random_slide(rng, assets_dir, photo_dir=None, zh_ratio=0.3, random_ratio=0.0, nlm_ratio=0.0, asset_dir=None):
    th = content.random_theme(rng, zh_ratio)
    names = list(LAYOUTS)
    p = np.array([LAYOUTS[n][1] for n in names]); p /= p.sum()
    name = str(rng.choice(names, p=p))
    # only draw the extra random number when asked, so ratio 0 reproduces old datasets exactly
    if random_ratio > 0 and rng.random() < random_ratio:
        name = "random"
    # same rule: no extra random number unless asked
    is_nlm = nlm_ratio > 0 and rng.random() < nlm_ratio
    if is_nlm and name != "random" and rng.random() < 0.3:
        name = "flow"                            # diagram slide with arrows, nlm only
    b = Builder(rng, th, assets_dir, photo_dir, nlm.load_assets(asset_dir) if is_nlm else None)
    m = float(rng.uniform(44, 96))
    (t_random if name == "random" else t_flow if name == "flow" else LAYOUTS[name][0])(b, m)
    bg = dict(style=th["bg_style"], color=list(th["bg"]))
    if is_nlm:
        bg["style"] = "nlm"
        bg["src"] = b._save(nlm.background(rng, th, W, H, b.nlm_assets), "bg")
    elif th["bg_style"] != "solid":
        img = content.background_image(rng, th, W, H)
        bg["src"] = b._save(img, "bg")
    # keep everything on the canvas
    for el in b.els:
        x, y, w, h = el["box"]
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(W), x + w), min(float(H), y + h)
        el["box"] = [x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)]
    return dict(layout=name, nlm=is_nlm, theme={k: v for k, v in th.items()}, background=bg, elements=b.els)
