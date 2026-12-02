"""Font recognition: which font (and weight) a text line was set in.

Every candidate is a font PowerPoint on Windows has, so the .pptx opens with the right
look. To compare, each candidate needs a font file: the real one from C:\\Windows\\Fonts
when it is there, otherwise a stand-in with the same design (Liberation Sans = Arial
metrics, Carlito = Calibri metrics, Noto Sans CJK TC for Microsoft JhengHei, ...).

Matching: render the line's text in each candidate, scale it to the ink box measured
on the slide, and score how well the two text masks overlap, plus how close their
width/height ratios are (the width ratio is what separates Arial from Calibri, the overlap
and ink density separate regular from bold and sans from serif).
"""
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIN_FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


@dataclass(frozen=True)
class Candidate:
    name: str          # typeface written into the .pptx
    script: str        # "latin" or "cjk"
    style: str         # sans / serif / kai / hand / mono (for reporting)
    win: tuple         # (regular, bold or None) file names in C:\Windows\Fonts; "x.ttc#k" = face k
    proxy: tuple       # (regular, bold) fontconfig patterns for Linux / Colab


CANDIDATES = [
    Candidate("Microsoft JhengHei", "cjk", "sans", ("msjh.ttc", "msjhbd.ttc"),
              ("Noto Sans CJK TC", "Noto Sans CJK TC:bold")),
    Candidate("PMingLiU", "cjk", "serif", ("mingliu.ttc#1", None),
              ("Noto Serif CJK TC", "Noto Serif CJK TC:bold")),
    Candidate("DFKai-SB", "cjk", "kai", ("kaiu.ttf", None), ("AR PL UKai TW", None)),
    Candidate("Arial", "latin", "sans", ("arial.ttf", "arialbd.ttf"), ("Liberation Sans", "Liberation Sans:bold")),
    Candidate("Calibri", "latin", "sans", ("calibri.ttf", "calibrib.ttf"), ("Carlito", "Carlito:bold")),
    Candidate("Segoe UI", "latin", "sans", ("segoeui.ttf", "segoeuib.ttf"), (None, None)),
    Candidate("Times New Roman", "latin", "serif", ("times.ttf", "timesbd.ttf"),
              ("Liberation Serif", "Liberation Serif:bold")),
    Candidate("Georgia", "latin", "serif", ("georgia.ttf", "georgiab.ttf"), (None, None)),
    Candidate("Comic Sans MS", "latin", "hand", ("comic.ttf", "comicbd.ttf"), ("Comic Neue", "Comic Neue:bold")),
    Candidate("Consolas", "latin", "mono", ("consola.ttf", "consolab.ttf"), ("Liberation Mono", "Liberation Mono:bold")),
]


def _fc_file(pattern):
    """fontconfig pattern -> (file, index) if that family is really installed."""
    try:
        out = subprocess.check_output(["fc-match", "-f", "%{family}|%{file}|%{index}", pattern],
                                      stderr=subprocess.DEVNULL).decode()
    except (OSError, subprocess.CalledProcessError):
        return None
    fams, path, idx = out.split("|")
    want = pattern.split(":")[0]
    return (path, int(idx or 0)) if want in fams.split(",") else None


@lru_cache(None)
def font_file(cand, bold):
    """-> (path, ttc index, synthetic_bold) or None if neither the real font nor a stand-in exists."""
    reg, bd = cand.win
    f = bd if bold else reg
    if f:
        name, _, idx = f.partition("#")
        if os.path.exists(os.path.join(WIN_FONTS, name)):
            return os.path.join(WIN_FONTS, name), int(idx or 0), False
    p_reg, p_bd = cand.proxy
    p = p_bd if bold else p_reg
    hit = _fc_file(p) if p else None
    if hit:
        return hit[0], hit[1], False
    if bold:   # no bold face: embolden the regular one (PowerPoint does the same)
        r = font_file(cand, False)
        return (r[0], r[1], True) if r else None
    return None


def available(script):
    return [c for c in CANDIDATES if c.script == script and font_file(c, False)]


@lru_cache(4096)
def _pil(path, index, size):
    return ImageFont.truetype(path, size, index=index)


def render_mask(text, cand, bold, size=64):
    """Binary mask of the text's ink, tightly cropped."""
    path, index, fake_bold = font_file(cand, bold)
    f = _pil(path, index, size)
    l, t, r, b = f.getbbox(text)
    W, H = int(r - l) + 8, int(b - t) + 8
    if W <= 8 or H <= 8:
        return None
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text((4 - l, 4 - t), text, font=f, fill=255,
                            stroke_width=max(1, size // 30) if fake_bold else 0, stroke_fill=255)
    a = np.array(im) > 127
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def ink_width(text, cand, bold, size_px):
    """Width in pixels of the text's ink when set at an em of size_px."""
    m = render_mask(text, cand, bold, 64)
    return None if m is None else m.shape[1] * size_px / 64.0


def ink_above_baseline(text, cand, bold, size_px):
    """How far the text's ink reaches above its baseline, in pixels at an em of size_px."""
    path, index, _ = font_file(cand, bold)
    top = _pil(path, index, 64).getbbox(text, anchor="ls")[1]
    return -top * size_px / 64.0


def _score(target, text, cand, bold):
    m = render_mask(text, cand, bold, 64)
    if m is None:
        return -9.0
    th, tw = target.shape
    aspect = np.log((m.shape[1] / m.shape[0]) / (tw / th))
    r = cv2.resize(m.astype(np.uint8), (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    t = target.astype(np.float32)
    k = max(3, (th // 10) | 1)
    rb, tb = cv2.GaussianBlur(r, (k, k), 0), cv2.GaussianBlur(t, (k, k), 0)
    iou = float(np.minimum(rb, tb).sum() / max(1e-6, np.maximum(rb, tb).sum()))
    density = abs(r.mean() - t.mean()) / max(1e-6, t.mean())
    return iou - 1.5 * abs(aspect) - 0.5 * density


# NotebookLM-style slides are nearly always set in one sans family: the other styles must
# win clearly, not by noise on a textured background
STYLE_PRIOR = {"sans": 0.0, "serif": -0.03, "mono": -0.08, "kai": -0.08, "hand": -0.06}


def scores(samples, script):
    """-> {(Candidate, bold): score} for one text block (higher is better)."""
    out = {}
    n = max(1, sum(len(t) for t, _ in samples))
    for c in available(script):
        for bold in (False, True):
            if font_file(c, bold):
                out[(c, bold)] = sum(len(t) * _score(m, t, c, bold) for t, m in samples) / n + STYLE_PRIOR[c.style]
    return out


def match(samples, script):
    """samples: list of (text, ink mask) for one text block.
    -> (Candidate, bold, score) for the best (font, weight), or None."""
    s = scores(samples, script)
    if not s:
        return None
    (c, b), v = max(s.items(), key=lambda kv: kv[1])
    return c, b, v


def pick_consistent(block_scores, weights, margin=0.04):
    """Blocks of one slide usually share a family. Choose the slide's main family per script by
    summed scores, and keep a block's own best only if it beats that family by `margin`.
    block_scores: list of dicts from scores() (or None); weights: chars per block.
    -> list of (Candidate, bold) or None per block."""
    total = {}
    for s, w in zip(block_scores, weights):
        if not s:
            continue
        for (c, b), v in s.items():
            total[c] = total.get(c, 0.0) + w * v / 2
    main = {}
    for c, v in total.items():
        if c.script not in main or v > total[main[c.script]]:
            main[c.script] = c
    out = []
    for s in block_scores:
        if not s:
            out.append(main)    # no own evidence: the caller picks main[script]
            continue
        (c, b), v = max(s.items(), key=lambda kv: kv[1])
        m = main.get(c.script)
        if m is not None and m != c:
            mb = max((False, True), key=lambda bb: s.get((m, bb), -9))
            if v - s.get((m, mb), -9) < margin:
                c, b = m, mb
        out.append((c, b))
    return out
