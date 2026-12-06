"""NotebookLM-style look (--nlm-ratio): what the real test slides have and v1 slides lack.

Measured on the 20 labelled NotebookLM slides, the detector misses mostly icons and shapes,
because they look different from ours (see TRACE 2026-12-05):
- backgrounds: grid / squared paper, blueprint grids, paper and plaster textures, dark "tech"
  backdrops with glow lines. Never labelled (labelling rule 4).
- icons: line-art and flat pictograms (Phosphor / Tabler / Lucide) and Twemoji, not only Noto
  colour emoji. From assets/icons.npz (tools/fetch_assets.py on the boxseg branch).
- shapes: hand-drawn frames, sticky notes, glowing neon cards, torn paper, highlighter strokes.
  Still `shape` (labelling rule 2: a basic outline mostly filled in one flat colour, glow,
  shadows, torn edges and sketchy outlines included).
- small icons in front of a text line ("💡 Key point: ...").
- unlabelled decoration: faint watermark pictograms and ink dots in the background.
- arrows, connector lines and cycle arcs between boxes (`shape`), see arrow() at the end.

Assets are optional: without --asset-dir, icons fall back to slidegen.content.icon and textured
backgrounds to procedural noise.
"""
import glob
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_ASSETS = {}


def load_assets(asset_dir):
    """-> dict(mono_fill, mono_line, color, textures) or {}; cached per process."""
    if not asset_dir:
        return {}
    if asset_dir not in _ASSETS:
        a = {}
        p = os.path.join(asset_dir, "icons.npz")
        if os.path.exists(p):
            z = np.load(p)
            a.update({k: z[k] for k in z.files})
        a["textures"] = sorted(glob.glob(os.path.join(asset_dir, "textures", "*.jpg")))
        _ASSETS[asset_dir] = a
    return _ASSETS[asset_dir]


def _rgb(c):
    return tuple(int(v) for v in c)


def _lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


# ---------------------------------------------------------------- backgrounds
def background(rng, th, w, h, assets):
    """A full-slide RGB image. The slide's theme colours stay valid (light vs dark)."""
    bg = np.array(th["bg"], np.float32)
    kinds = (["blueprint", "tech", "texture", "grid"] if th["dark"]
             else ["grid", "grid", "texture", "texture", "plain"])
    kind = str(rng.choice(kinds))
    arr = np.ones((h, w, 3), np.float32) * bg
    if kind == "texture":
        tex = assets.get("textures") or []
        if tex:
            t = Image.open(tex[int(rng.integers(len(tex)))]).convert("L")
            s = rng.uniform(0.6, 1.6)
            t = t.resize((max(64, int(t.width * s)), max(64, int(t.height * s))))
            reps = (math.ceil(h / t.height), math.ceil(w / t.width))
            g = np.tile(np.asarray(t, np.float32), reps)[:h, :w]
        else:
            g = np.asarray(Image.fromarray(rng.normal(128, 40, (h // 4, w // 4)).astype(np.uint8))
                           .resize((w, h), Image.BICUBIC), np.float32)
        g = (g - g.mean()) / (g.std() + 1e-6)
        arr += g[..., None] * rng.uniform(5, 18)
    elif kind in ("grid", "blueprint"):
        step = int(rng.integers(18, 44))
        line = np.array(th["accent"] if rng.random() < 0.5 else (140, 170, 210), np.float32)
        a = rng.uniform(0.12, 0.3) if kind == "grid" else rng.uniform(0.15, 0.35)
        if kind == "blueprint":
            line = np.array((200, 220, 255), np.float32)
        ox, oy = int(rng.integers(step)), int(rng.integers(step))
        for x in range(ox, w, step):
            k = a * (1.8 if (x - ox) // step % 5 == 0 and rng.random() < 0.7 else 1)
            arr[:, x] = arr[:, x] * (1 - k) + line * k
        for y in range(oy, h, step):
            k = a * (1.8 if (y - oy) // step % 5 == 0 and rng.random() < 0.7 else 1)
            arr[y, :] = arr[y, :] * (1 - k) + line * k
    elif kind == "tech":
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(img, "RGBA")
        col = _rgb(th["accent"])
        for _ in range(int(rng.integers(3, 9))):
            if rng.random() < 0.5:
                r = int(rng.integers(h // 6, h))
                cx, cy = int(rng.integers(-r // 2, w + r // 2)), int(rng.integers(-r // 2, h + r // 2))
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col + (int(rng.integers(30, 90)),),
                          width=int(rng.integers(1, 4)))
            else:
                y0 = int(rng.integers(0, h))
                pts = [(0, y0)]
                x = 0
                while x < w:
                    x += int(rng.integers(40, 200))
                    y0 = int(np.clip(y0 + rng.choice([-1, 0, 1]) * rng.integers(0, 60), 0, h))
                    pts.append((x, y0))
                d.line(pts, fill=col + (int(rng.integers(30, 90)),), width=int(rng.integers(1, 3)))
        glow = img.filter(ImageFilter.GaussianBlur(rng.uniform(3, 8)))
        arr = np.maximum(np.asarray(img, np.float32), np.asarray(glow, np.float32))
    # vignette / soft light
    if rng.random() < 0.5:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)
        arr *= (1 - rng.uniform(0.05, 0.25) * r[..., None] ** 2)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    _decorate(rng, th, img, assets)
    return img


def _decorate(rng, th, img, assets):
    """Unlabelled background decoration: faint watermark pictograms, ink dots."""
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    col = _rgb(th["text"])
    if rng.random() < 0.4:
        for _ in range(int(rng.integers(3, 25))):
            r = rng.uniform(1, 5)
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            d.ellipse([x - r, y - r, x + r, y + r], fill=col + (int(rng.integers(20, 80)),))
    lines = assets.get("mono_line")
    if lines is not None and rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 4))):
            m = lines[int(rng.integers(len(lines)))]
            s = int(rng.integers(120, 320))
            alpha = Image.fromarray(m).resize((s, s), Image.BILINEAR)
            alpha = alpha.point(lambda v, k=rng.uniform(0.05, 0.12): int(v * k))
            layer = Image.new("RGBA", (s, s), col + (0,))
            layer.putalpha(alpha)
            img.paste(layer, (int(rng.integers(-s // 3, w - s // 2)), int(rng.integers(-s // 3, h - s // 2))), layer)


# ---------------------------------------------------------------- icons
def icon(rng, th, assets):
    """RGBA icon cropped to its pixels, or None if no icon assets."""
    sets = [(k, p) for k, p in (("mono_line", 0.45), ("mono_fill", 0.25), ("color", 0.3)) if k in assets]
    if not sets:
        return None
    p = np.array([s[1] for s in sets])
    kind = sets[int(rng.choice(len(sets), p=p / p.sum()))][0]
    arr = assets[kind][int(rng.integers(len(assets[kind])))]
    if kind == "color":
        im = Image.fromarray(arr, "RGBA")
    else:
        col = _rgb(th["accent"] if rng.random() < 0.6 else th["text"] if rng.random() < 0.6 else th["accent2"])
        im = Image.new("RGBA", arr.shape[::-1], col + (0,))
        a = Image.fromarray(arr)
        if kind == "mono_line" and rng.random() < 0.3:          # heavier, marker-like strokes
            a = a.filter(ImageFilter.MaxFilter(3))
        im.putalpha(a)
    if rng.random() < 0.2:                                      # soft drop shadow
        sh = Image.new("RGBA", (im.width + 8, im.height + 8), (0, 0, 0, 0))
        a = im.getchannel("A").point(lambda v: int(v * 0.35))
        blk = Image.new("RGBA", im.size, (0, 0, 0, 0))
        blk.putalpha(a)
        sh.paste(blk, (5, 5), blk)
        sh = sh.filter(ImageFilter.GaussianBlur(2))
        sh.alpha_composite(im, (0, 0))
        im = sh
    bb = im.getbbox()
    return im.crop(bb) if bb else None


# ---------------------------------------------------------------- hand-drawn shapes
def _wobble(rng, pts, amp):
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 25))
        for i in range(n):
            t = i / n
            out.append((x0 + (x1 - x0) * t + rng.normal(0, amp), y0 + (y1 - y0) * t + rng.normal(0, amp)))
    return out


def sketch_shape(rng, th, w, h, fill):
    """RGBA image exactly w x h of a NotebookLM-like card. -> (image, style)."""
    w, h = max(8, int(round(w))), max(8, int(round(h)))
    style = str(rng.choice(["sketch", "sketch", "sticky", "glow", "torn"]))
    if style == "glow" and not th["dark"]:
        style = "sketch"
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im, "RGBA")
    fill = _rgb(fill)
    if style == "sketch":
        pad = 4
        a = int(rng.integers(150, 256)) if rng.random() < 0.7 else 0
        box = [(pad, pad), (w - pad, pad), (w - pad, h - pad), (pad, h - pad)]
        if a:
            d.polygon(_wobble(rng, box, 0.8), fill=fill + (a,))
        ink = _rgb(th["text"] if rng.random() < 0.6 else th["accent"])
        for _ in range(int(rng.integers(1, 3))):
            pts = _wobble(rng, box, 1.6)
            d.line(pts + pts[:1], fill=ink + (230,), width=int(rng.integers(2, 4)), joint="curve")
    elif style == "sticky":
        pastel = [(255, 236, 140), (255, 205, 210), (200, 240, 200), (200, 225, 255), (255, 220, 170)]
        c = pastel[int(rng.integers(len(pastel)))]
        sh = 6
        d.rectangle([sh, sh, w - 1, h - 1], fill=(0, 0, 0, 50))
        im = im.filter(ImageFilter.GaussianBlur(3))
        d = ImageDraw.Draw(im, "RGBA")
        d.rectangle([0, 0, w - sh, h - sh], fill=c + (255,))
        g = Image.new("RGBA", (w, h), (0, 0, 0, 0))   # slightly darker lower part
        ImageDraw.Draw(g).rectangle([0, int((h - sh) * 0.7), w - sh, h - sh], fill=(0, 0, 0, 18))
        im.alpha_composite(g)
        if rng.random() < 0.5:                         # curled corner
            ImageDraw.Draw(im).polygon([(w - sh - 24, h - sh), (w - sh, h - sh - 24), (w - sh, h - sh)],
                                       fill=(0, 0, 0, 0))
    elif style == "glow":
        col = _rgb(th["accent"])
        pad = 10
        r = int(min(w, h) * rng.uniform(0.04, 0.15))
        d.rounded_rectangle([pad, pad, w - pad, h - pad], r, outline=col + (255,), width=3)
        glow = im.filter(ImageFilter.GaussianBlur(5))
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(im).rounded_rectangle([pad, pad, w - pad, h - pad], r, fill=fill + (200,))
        im.alpha_composite(glow)
        im.alpha_composite(glow)
        ImageDraw.Draw(im).rounded_rectangle([pad, pad, w - pad, h - pad], r, outline=col + (255,), width=2)
    else:                                              # torn paper
        c = (250, 248, 240) if rng.random() < 0.7 else fill
        pts = []
        for x in range(0, w, 6):
            pts.append((x, rng.uniform(0, 6)))
        for y in range(0, h, 6):
            pts.append((w - rng.uniform(0, 6), y))
        for x in range(w, 0, -6):
            pts.append((x, h - rng.uniform(0, 6)))
        for y in range(h, 0, -6):
            pts.append((rng.uniform(0, 6), y))
        d.polygon(pts, fill=c + (255,))
    return im, style


def highlighter(rng, w, h):
    """Semi-transparent marker stroke, w x h."""
    w, h = max(8, int(w)), max(4, int(h))
    col = [(255, 235, 59), (255, 160, 200), (150, 240, 150), (120, 210, 255)][int(rng.integers(4))]
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    top = [(x, rng.uniform(0, h * 0.25)) for x in range(0, w + 1, 12)]
    bot = [(x, h - rng.uniform(0, h * 0.25)) for x in range(w, -1, -12)]
    d.polygon(top + bot, fill=col + (int(rng.integers(110, 180)),))
    return im


# ---------------------------------------------------------------- arrows and connectors
# The real slides' most-missed shapes (TRACE 2026-12-06): arrows between steps, thin connector
# lines, cycle arcs and frames inside frames. All are labelled `shape` (labelling rule 2).
SS = 2          # supersampling, for smooth diagonal lines


def path_straight(p0, p1):
    return [tuple(p0), tuple(p1)]


def path_elbow(p0, p1, horizontal_first=True):
    (x0, y0), (x1, y1) = p0, p1
    if horizontal_first:
        xm = (x0 + x1) / 2
        return [(x0, y0), (xm, y0), (xm, y1), (x1, y1)]
    ym = (y0 + y1) / 2
    return [(x0, y0), (x0, ym), (x1, ym), (x1, y1)]


def path_curve(p0, p1, bend, n=40):
    """Quadratic bezier; bend = control-point offset perpendicular to p0-p1, in px."""
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) or 1
    cx, cy = (x0 + x1) / 2 - dy / L * bend, (y0 + y1) / 2 + dx / L * bend
    return [((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t * t * x1,
             (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t * t * y1)
            for t in np.linspace(0, 1, n)]


def path_arc(cx, cy, rx, ry, a0, a1, n=60):
    """Elliptic arc, angles in degrees (0 = right, 90 = down)."""
    return [(cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, n)]


def _dense(pts, step=6):
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(1, n + 1)]
    return out


def _head(tip, prev, size, style):
    """Arrow-head polygon (or open V) at tip, pointing away from prev."""
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    spread = math.radians(28 if style != "wide" else 40)
    l, r = ang + math.pi - spread, ang + math.pi + spread
    return [(tip[0] + size * math.cos(l), tip[1] + size * math.sin(l)), tip,
            (tip[0] + size * math.cos(r), tip[1] + size * math.sin(r))]


def _back(pts, d):
    """Point on the path about d px before its end (for a stable head direction)."""
    tip = pts[-1]
    for p in reversed(pts[:-1]):
        if math.hypot(tip[0] - p[0], tip[1] - p[1]) >= d:
            return p
    return pts[0]


def arrow(rng, th, path, color, width=3, head="tri", both=False, dashed=False, wobble=0.0,
          glow=False, head_size=None):
    """Draw a line / arrow along path (slide px). -> (RGBA image, [x, y, w, h]) or None.

    head: tri (filled triangle), open (V), wide (wide filled), none (connector line).
    The box is the tight box of what was drawn, so the label matches the pixels.
    """
    pts = [tuple(map(float, p)) for p in path]
    if wobble:
        pts = _dense(pts, 18)
        pts = [pts[0]] + [(x + rng.normal(0, wobble), y + rng.normal(0, wobble)) for x, y in pts[1:-1]] + [pts[-1]]
    hs = head_size or max(9.0, width * rng.uniform(2.5, 4.0))
    pad = hs + width + 14
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ox, oy = min(xs) - pad, min(ys) - pad
    cw, ch = int((max(xs) - ox + pad) * SS), int((max(ys) - oy + pad) * SS)
    if cw <= 0 or ch <= 0:
        return None
    im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    loc = [((x - ox) * SS, (y - oy) * SS) for x, y in pts]
    col = _rgb(color) + (255,)
    lw = max(1, int(round(width * SS)))
    # shorten the line under filled heads so the tip stays sharp
    line = list(loc)
    if head in ("tri", "wide"):
        line[-1] = _back(loc, hs * SS * 0.6)
        if both:
            line[0] = _back(loc[::-1], hs * SS * 0.6)
    if dashed:
        dense = _dense(line, 2 * SS)
        on, off = rng.uniform(5, 12) * SS, rng.uniform(4, 8) * SS
        acc, seg, drawing = 0.0, [dense[0]], True
        for p, q in zip(dense, dense[1:]):
            acc += math.hypot(q[0] - p[0], q[1] - p[1])
            seg.append(q)
            if acc >= (on if drawing else off):
                if drawing and len(seg) > 1:
                    d.line(seg, fill=col, width=lw, joint="curve")
                acc, seg, drawing = 0.0, [q], not drawing
        if drawing and len(seg) > 1:
            d.line(seg, fill=col, width=lw, joint="curve")
    else:
        d.line(line, fill=col, width=lw, joint="curve")
    ends = [(loc, False)] + ([(loc[::-1], True)] if both else [])
    if head != "none":
        for p, _ in ends:
            poly = _head(p[-1], _back(p, hs * SS * 0.8), hs * SS, head)
            if head == "open":
                d.line(poly, fill=col, width=lw, joint="curve")
            else:
                d.polygon(poly, fill=col)
    elif rng.random() < 0.4:                       # connector with dot ends
        r = width * SS * rng.uniform(1.5, 2.5)
        for x, y in (loc[0], loc[-1]):
            d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    if glow:
        g = im.filter(ImageFilter.GaussianBlur(5 * SS))
        base = Image.new("RGBA", im.size, (0, 0, 0, 0))
        base.alpha_composite(g)
        base.alpha_composite(g)
        base.alpha_composite(im)
        im = base
    im = im.resize((max(1, cw // SS), max(1, ch // SS)), Image.LANCZOS)
    a = np.array(im)[..., 3]
    ys_, xs_ = np.nonzero(a > 40)
    if len(xs_) == 0:
        return None
    x0, x1, y0, y1 = xs_.min(), xs_.max() + 1, ys_.min(), ys_.max() + 1
    return im.crop((x0, y0, x1, y1)), [ox + x0, oy + y0, float(x1 - x0), float(y1 - y0)]


def block_arrow(rng, th, w, h, direction, fill):
    """Fat block arrow filling a w x h box, pointing r / l / u / d. -> RGBA image (w x h)."""
    w, h = max(8, int(round(w))), max(8, int(round(h)))
    L, T = (w, h) if direction in "rl" else (h, w)        # length along / thickness across
    shaft = T * rng.uniform(0.35, 0.6)
    hl = min(L * 0.5, T * rng.uniform(0.6, 1.0))
    a, b = (T - shaft) / 2, (T + shaft) / 2
    poly = [(0, a), (L - hl, a), (L - hl, 0), (L, T / 2), (L - hl, T), (L - hl, b), (0, b)]
    if rng.random() < 0.3:                                # notched tail
        poly.append((hl * 0.5, T / 2))
    if direction == "l":
        poly = [(L - x, y) for x, y in poly]
    elif direction == "d":
        poly = [(y, x) for x, y in poly]
    elif direction == "u":
        poly = [(y, L - x) for x, y in poly]
    im = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    poly = [(x * SS, y * SS) for x, y in poly]
    if rng.random() < 0.25:                               # outline-only
        d.line(poly + poly[:1], fill=_rgb(fill) + (255,), width=3 * SS, joint="curve")
    else:
        d.polygon(poly, fill=_rgb(fill) + (int(rng.integers(200, 256)),))
    return im.resize((w, h), Image.LANCZOS)


def random_arrow(rng, th, p0, p1, color=None, kinds=None):
    """A NotebookLM-like arrow from p0 to p1 in one of several styles. -> (img, box, style)."""
    kinds = kinds or ["line", "line", "curve", "elbow", "dashed", "double", "connector"]
    kind = str(rng.choice(kinds))
    color = color if color is not None else (th["accent"] if rng.random() < 0.6 else th["muted"]
                                              if rng.random() < 0.5 else th["text"])
    width = float(rng.choice([1.5, 2, 2.5, 3, 4, 5]))
    head = str(rng.choice(["tri", "tri", "open", "wide"]))
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if kind == "curve":
        path = path_curve(p0, p1, rng.uniform(0.15, 0.4) * dist * rng.choice([-1, 1]))
    elif kind == "elbow":
        path = path_elbow(p0, p1, bool(rng.random() < 0.5))
    else:
        path = path_straight(p0, p1)
    r = arrow(rng, th, path, color, width,
              head="none" if kind == "connector" else head, both=kind == "double",
              dashed=kind == "dashed" or (kind == "connector" and rng.random() < 0.4),
              wobble=rng.uniform(0.5, 1.5) if rng.random() < 0.25 else 0.0,
              glow=th["dark"] and rng.random() < 0.4)
    return (None, None, kind) if r is None else (r[0], r[1], "arrow_" + kind)
