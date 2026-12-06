"""Turn OCR lines + detector boxes into text blocks with font size, colour, bold, alignment.

Detector boxes decide *which class* a line belongs to (title / text) and which lines to
leave alone (text inside a picture stays part of the picture). The final box geometry
comes from the OCR lines themselves, so loose or doubled detector boxes do not hurt.
Lines no detector box covers are still kept as text (detector recall on real slides is
the weak point), unless they sit inside a picture or icon. Tilted lines are left in the
image: a rotated text box rarely lines up and looks worse than the original pixels.
"""
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

CJK = re.compile(r"[　-ヿ㐀-鿿豈-﫿＀-￯]")


@dataclass
class LineStyle:
    text: str
    ink: list            # tight [x, y, w, h] of the text pixels
    color: tuple         # RGB
    size_px: float       # estimated em size in pixels
    stroke: float        # stroke width / em
    vertical: bool = False   # CJK written top to bottom
    mask: np.ndarray = field(repr=False, default=None)   # text pixels (whole image), to paint out
    ink_mask: np.ndarray = field(repr=False, default=None)   # text pixels inside the ink box, for font matching
    palette: list = None     # text colours when a line mixes several (else None)
    col_ids: np.ndarray = field(repr=False, default=None)    # palette index per ink-box column (-1 = no ink)


@dataclass
class Block:
    cls: str
    lines: list          # list[LineStyle], top to bottom
    det: dict = None

    @property
    def box(self):
        x0 = min(l.ink[0] for l in self.lines)
        y0 = min(l.ink[1] for l in self.lines)
        x1 = max(l.ink[0] + l.ink[2] for l in self.lines)
        y1 = max(l.ink[1] + l.ink[3] for l in self.lines)
        return [x0, y0, x1 - x0, y1 - y0]


def _center_in(box, det, pad=6):
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    x, y, w, h = det["bbox"]
    return x - pad <= cx <= x + w + pad and y - pad <= cy <= y + h + pad


def line_style(img, line):
    """Separate text pixels from the local background inside one OCR line box."""
    H, W = img.shape[:2]
    x, y, w, h = line.box
    px = max(2, int(0.2 * min(h, w)))   # OCR boxes often clip the first / last glyph (a bracket): look a bit wider
    x0, y0 = max(0, int(x) - px), max(0, int(y) - 2)
    x1, y1 = min(W, int(np.ceil(x + w)) + px), min(H, int(np.ceil(y + h)) + 2)
    crop = img[y0:y1, x0:x1].astype(np.float32)
    ring = np.concatenate([crop[:2].reshape(-1, 3), crop[-2:].reshape(-1, 3),
                           crop[:, :2].reshape(-1, 3), crop[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, 0)
    dist = np.linalg.norm(crop - bg, axis=2)
    thr = max(35.0, 0.45 * np.percentile(dist, 99))
    mask = dist > thr
    if mask.sum() < 4:
        mask = dist > 0.5 * dist.max()
    # rows that are almost all "ink" are an underline / highlight bar running under the text: clear
    # them first, or every glyph touching the bar is dropped together with it
    ch_, cw_ = mask.shape
    if cw_ > 4 * ch_:
        run = max(15, int(0.3 * cw_))
        bar = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
        bar = cv2.dilate(bar, np.ones((3, 1), np.uint8)).astype(bool)
        mask &= ~bar
    # drop blobs that touch the crop edge (frame lines, the next line's glyphs) or are thin rules
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    ch, cw = mask.shape
    # (a tall narrow blob touching the edge is this line's bracket or bar, not a neighbour's sliver)
    bad = [i for i in range(1, n) if ((st[i, 1] == 0 or st[i, 1] + st[i, 3] >= ch)
                                      and not (st[i, 3] >= 0.6 * ch and st[i, 2] <= 0.45 * ch))
           or (st[i, 2] > 0.6 * cw and st[i, 3] < 0.1 * st[i, 2])
           or (px > 2 and (st[i, 0] == 0 or st[i, 0] + st[i, 2] >= cw))]   # the next word over
    if bad and len(bad) < n - 1:
        mask = mask & ~np.isin(lab, bad)
    # decorations drawn around text (circles, highlight rings): taller and wider than the glyphs and
    # mostly hollow. They are neither measured nor painted out, so they stay in the picture.
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    hts = st[1:, cv2.CC_STAT_HEIGHT] if n > 1 else np.array([0])
    ref = float(np.percentile(hts[hts >= 0.3 * hts.max()], 75)) if n > 3 else 0.0
    deco = [i for i in range(1, n) if ref and st[i, 3] > 1.2 * ref and st[i, 2] > 0.6 * ref
            and st[i, cv2.CC_STAT_AREA] < 0.3 * st[i, 2] * st[i, 3]]
    if deco and len(deco) < n - 1:
        mask = mask & ~np.isin(lab, deco)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    # measure on the line's main band only: blobs wholly above / below it are i-dots, accents or
    # the tops of the next line (they are still painted out with the rest of the mask)
    measure = mask
    rows = mask.sum(1)
    if rows.max() > 0:
        band = np.nonzero(rows >= 0.15 * rows.max())[0]
        b0, b1 = band.min(), band.max()
        far = [i for i in range(1, n) if st[i, 1] > b1 or st[i, 1] + st[i, 3] - 1 < b0]
        if far and len(far) < n - 1:
            measure = mask & ~np.isin(lab, far)
    # tight vertical / horizontal extent, ignoring stray pixels
    rows, cols = measure.sum(1), measure.sum(0)
    ry = np.nonzero(rows > 0)[0]
    rx = np.nonzero(cols > 0)[0]
    iy0, iy1, ix0, ix1 = ry.min(), ry.max() + 1, rx.min(), rx.max() + 1
    ink_h = iy1 - iy0
    cjk = bool(CJK.search(line.text))
    has_desc = bool(re.search(r"[gjpqy(),;\[\]{}]", line.text))
    has_cap = bool(re.search(r"[A-Z0-9bdfhkl(\[{]", line.text))
    only_t = not has_cap and "t" in line.text
    # ink height as a share of the em box, per script (Noto/Calibri-like metrics)
    brackets = bool(re.search(r"[()（）\[\]{}『』「」【】]", line.text))
    # (measured on 40 synthetic slides with known sizes: median error 2-6 %, IQR about ±4 %)
    ratio = (1.05 if brackets else 0.97) if cjk else 0.74 + 0.2 * has_desc if has_cap else (0.64 if only_t else 0.54) + 0.2 * has_desc
    size_px = ink_h / ratio
    # sub- and superscripts (x₁, wcwᴿ) stretch the ink extent: check against the glyphs' own heights
    # (thin glyphs such as | l 1 and brackets run past the cap height, so they are left out)
    wide = [i for i in range(1, n) if st[i, 2] >= 0.35 * st[i, 3]]
    if len(wide) >= 3:
        hts = st[wide, cv2.CC_STAT_HEIGHT]
        comp_h = float(np.percentile(hts[hts >= 0.3 * hts.max()], 90))
        size_comp = comp_h / (0.92 if cjk else 0.74 if has_cap else 0.54)
        if size_px > 1.15 * size_comp:
            size_px = size_comp
    vertical = cjk and len(line.text) >= 2 and h > 1.8 * w
    if vertical:
        size_px = (ix1 - ix0) / 0.95
    else:   # noisy masks (textures, collage): the em can't be far outside the OCR box height
        size_px = float(np.clip(size_px, 0.55 * h, 1.1 * h))
    strong = mask & (dist >= np.percentile(dist[mask], 60))
    color = tuple(int(c) for c in np.median(crop[strong], 0))
    core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)   # glyph cores, no anti-aliasing
    palette, col_ids = _colour_columns(crop, core if core.sum() > 60 else mask, ix0, ix1)
    if palette:   # the commonest colour must be the line's text colour, else it is overlap (pins, notes)
        ids = col_ids[col_ids >= 0]
        main = palette[int(np.bincount(ids).argmax())] if len(ids) else None
        if main is None or np.linalg.norm(np.array(main, float) - color) > 60:
            palette, col_ids = None, None
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    stroke = 2 * float(np.percentile(dt[mask], 90)) / max(size_px, 1)
    full = np.zeros((H, W), bool)
    full[y0:y1, x0:x1] = mask
    return LineStyle(line.text, [x0 + ix0, y0 + iy0, ix1 - ix0, ink_h], color, size_px, stroke, vertical, full,
                     measure[iy0:iy1, ix0:ix1].copy(), palette, col_ids)


def _colour_columns(crop, strong, ix0, ix1):
    """Lines like "如果 A → x₁Bx₂" mix black, red and blue. Cluster the text colours (k-means,
    k <= 3) and say which colour each ink column has. -> (palette or None, column ids or None)."""
    px = crop[strong].astype(np.float32)
    if len(px) < 60:
        return None, None
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    lab[:, 0] *= 0.3     # hue matters, lightness much less (black vs dark-grey anti-aliasing is one colour)
    best = None
    for k in (2, 3):
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, lbl, cen = cv2.kmeans(lab, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        share = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
        sep = min(np.linalg.norm(cen[i] - cen[j]) for i in range(k) for j in range(i + 1, k))
        if share.min() >= 0.035 and sep > 30:
            best = (lbl.ravel(), k)
    if best is None:
        return None, None
    lbl, k = best
    palette = [tuple(int(c) for c in np.median(px[lbl == i], 0)) for i in range(k)]
    ys, xs = np.nonzero(strong)
    cols = np.full(ix1 - ix0, -1, int)
    for c in range(ix0, ix1):
        sel = lbl[xs == c]
        if len(sel):
            cols[c - ix0] = np.bincount(sel, minlength=k).argmax()
    return palette, cols


def _merge_row(styles):
    """OCR sometimes splits one line into pieces ("Five" + "Increase"): join pieces on the same row."""
    styles = sorted(styles, key=lambda s: s.ink[0])
    out = []
    for s in styles:
        x, y, w, h = s.ink
        for p in out:
            px, py, pw, ph = p.ink
            vov = min(y + h, py + ph) - max(y, py)
            gap = x - (px + pw)
            if (not s.vertical and not p.vertical and vov > 0.6 * min(h, ph) and -0.6 * min(w, pw) < gap < 0.8 * max(s.size_px, p.size_px)
                    and 0.75 < s.size_px / p.size_px < 1.33 and _same_colour(s, p)):
                sep = "" if CJK.search(p.text[-1:] + s.text[:1]) else " "
                old_ink, (px, py, pw, ph) = p.ink_mask, p.ink
                x0, y0 = min(px, x), min(py, y)
                x1, y1 = max(px + pw, x + w), max(py + ph, y + h)
                n0, n1 = len(p.text), len(s.text)
                add = s.text
                if gap < 0.5 * s.size_px:   # neighbouring pieces repeat characters: "Distortion (" + "(破壞..."
                    for k in range(min(len(p.text), len(add)), 0, -1):
                        if p.text.endswith(add[:k]) and (k >= 2 or not add[:1].isalnum()):
                            add = add[k:]
                            break
                p.text += (sep if add[:1] not in "),.;:!?" else "") + add
                p.ink = [x0, y0, x1 - x0, y1 - y0]
                p.size_px = (p.size_px * n0 + s.size_px * n1) / (n0 + n1)
                p.stroke = (p.stroke * n0 + s.stroke * n1) / (n0 + n1)
                p.mask = p.mask | s.mask
                im = np.zeros((y1 - y0, x1 - x0), bool)
                for q, qm in (([px, py], old_ink), (s.ink, s.ink_mask)):
                    qx, qy = q[0] - x0, q[1] - y0
                    im[qy:qy + qm.shape[0], qx:qx + qm.shape[1]] |= qm
                p.ink_mask = im
                p.palette, p.col_ids = None, None
                break
        else:
            out.append(s)
    return out


def _same_colour(a, b, tol=90.0):
    """Neighbouring captions in different colours are different blocks."""
    if a.palette or b.palette:      # multi-colour lines: colour says nothing
        return True
    return float(np.linalg.norm(np.subtract(a.color, b.color, dtype=float))) < tol


def _aligned(l, p, em):
    """Stacked lines of one paragraph share a left edge, a centre or a right edge."""
    x, _, w, _ = l.ink
    px, _, pw, _ = p.ink
    tol = 0.8 * em
    return (abs(x - px) < tol or abs((x + w / 2) - (px + pw / 2)) < tol or abs((x + w) - (px + pw)) < tol
            or (x >= px - tol and x + w <= px + pw + tol))     # a short last line inside the one above


def _group(lines):
    """Cluster lines into paragraphs: stacked, aligned, similar height and colour."""
    lines = sorted(lines, key=lambda l: (l.ink[1], l.ink[0]))
    groups = []
    for l in lines:
        x, y, w, h = l.ink
        best = None
        for g in groups:
            p = g[-1]
            px, py, pw, ph = p.ink
            em = max(p.size_px, l.size_px)
            gap = y - (py + ph)
            ov = min(x + w, px + pw) - max(x, px)
            same_size = 0.75 < l.size_px / p.size_px < 1.33 and not (l.vertical or p.vertical)
            if (-0.3 * h < gap < 0.9 * em and ov > 0.3 * min(w, pw) and same_size
                    and _aligned(l, p, em) and _same_colour(l, p)):
                best = g
                break
        if best is None:
            groups.append([l])
        else:
            best.append(l)
    return groups


def build_blocks(img, lines, dets, keep_orphans=True, max_angle=3.0, group_by="ocr", pic_conf=0.6):
    """-> list[Block].

    group_by="ocr" (default): lines are grouped into paragraphs from the OCR lines alone
    (spacing, alignment, size, colour); detector boxes only mark titles and pictures. On the
    20 labelled real slides this finds more text blocks than grouping by detector box
    (block F1 0.78 vs 0.75), because detector text boxes on real slides are often loose or merged.
    group_by="det": the older behaviour, lines inside one detector text box form one block.
    """
    text_dets = [d for d in dets if d["cls"] in ("title", "text")]
    pic_dets = [d for d in dets if d["cls"] in ("picture", "icon")]
    # tilted text (stamps, collages) stays in the picture
    styles = _merge_row([line_style(img, ln) for ln in lines if abs(ln.angle) <= max_angle])
    if group_by == "ocr":
        keep = [st for st in styles if keep_orphans or any(_center_in(st.ink, d) for d in text_dets)]
        # text inside a picture stays in the picture, but only when the detector is sure: on real
        # slides low-confidence picture/icon boxes often cover real text
        keep = [st for st in keep if any(_center_in(st.ink, d) for d in text_dets)
                or not any(_center_in(st.ink, d, pad=-2) and d["conf"] >= pic_conf for d in pic_dets)]
        blocks = []
        for g in _group(keep):
            b = Block("text", g)
            hits = [d for d in text_dets if _center_in(b.box, d)]
            if hits:
                b.det = max(hits, key=lambda d: d["conf"])
                b.cls = b.det["cls"]
            blocks.append(b)
        if not any(b.cls == "title" for b in blocks):
            pick_title(blocks, img.shape[0])
        return blocks
    by_det = {}
    for st in styles:
        inside = [d for d in text_dets if _center_in(st.ink, d)]
        if inside:
            d = min(inside, key=lambda d: (d["bbox"][2] * d["bbox"][3]) / (0.5 + d["conf"]))
            by_det.setdefault(id(d), (d, []))[1].append(st)
        elif keep_orphans and not any(_center_in(st.ink, d, pad=-2) for d in pic_dets):
            by_det.setdefault("orphan", (None, []))[1].append(st)
    blocks = []
    for d, sts in by_det.values():
        for g in _group(sts):
            blocks.append(Block(d["cls"] if d else "text", g, d))
    return blocks


def pick_title(blocks, img_h, top=0.3, ratio=1.15):
    """Without a detector: the title is the block with the biggest text that starts in the top
    part of the slide, if its text is clearly bigger than the slide's typical text."""
    if not blocks:
        return blocks
    size = lambda b: float(np.median([s.size_px for s in b.lines]))   # noqa: E731
    typical = float(np.median([size(b) for b in blocks]))
    cand = [b for b in blocks if b.box[1] < top * img_h and not any(s.vertical for s in b.lines)]
    if cand:
        best = max(cand, key=size)
        if size(best) >= ratio * typical or len(blocks) == 1:
            best.cls = "title"
    return blocks


def alignment(block):
    if len(block.lines) < 2:
        return "left"
    l = np.array([s.ink[0] for s in block.lines], float)
    r = np.array([s.ink[0] + s.ink[2] for s in block.lines], float)
    spread = {"left": np.ptp(l), "center": np.ptp((l + r) / 2), "right": np.ptp(r)}
    return min(spread, key=spread.get)
