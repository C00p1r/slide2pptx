"""Torch datasets. Scenes are generated on the fly, so every batch is new data."""
import glob

import cv2
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .synth import scene


def _rng(seed):
    wi = get_worker_info()
    return np.random.default_rng([seed, wi.id if wi else 0, np.random.SeedSequence().entropy % 2**32])


def to_tensor(img):
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255


class SegStream(IterableDataset):
    """(image, inside, edge, edge_weight) for Level 1. edge_weight boosts box/box boundaries."""

    def __init__(self, W=512, H=288, exclude=(), bg_dir=None, seed=0, inner_weight=5.0, extras=True, strokes=True,
                 assets=None):
        self.W, self.H, self.exclude, self.seed = W, H, tuple(exclude), seed
        self.inner_weight, self.extras, self.strokes, self.assets = inner_weight, extras, strokes, assets
        self.bg = sorted(glob.glob(f"{bg_dir}/*.png") + glob.glob(f"{bg_dir}/*.jpg")) if bg_dir else []

    def __iter__(self):
        rng = _rng(self.seed)
        while True:
            s = scene(rng, self.W, self.H, self.exclude, self.bg, extras=self.extras, strokes=self.strokes,
                      assets=self.assets)
            e = torch.from_numpy(s["edge"])
            yield (to_tensor(s["image"]), torch.from_numpy(s["inside"]).float(),
                   (e > 0).float(), 1 + self.inner_weight * (e == 2).float(),
                   torch.from_numpy(s["text"]).float(), torch.from_numpy(s["stroke"]).float())


# ------------------------------------------------------------------ Level 2 pairs

PAIR_SIZE = 64


def candidate_pairs(boxes, W, H):
    """Pairs of boxes close enough that grouping them is a real question."""
    if len(boxes) < 2:
        return []
    b = np.asarray(boxes, np.float32).reshape(len(boxes), -1)[:, :4]
    out = []
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            gx = max(0, max(b[i, 0], b[j, 0]) - min(b[i, 2], b[j, 2]))
            gy = max(0, max(b[i, 1], b[j, 1]) - min(b[i, 3], b[j, 3]))
            if np.hypot(gx, gy) < 0.12 * W:
                out.append((i, j))
    return out


def pair_input(img, a, b, size=PAIR_SIZE):
    """5-channel crop (RGB + mask A + mask B) around two boxes, plus 8 geometry numbers."""
    H, W = img.shape[:2]
    a, b = np.asarray(a[:4], np.float32), np.asarray(b[:4], np.float32)
    u = np.array([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])
    m = 0.15 * max(u[2] - u[0], u[3] - u[1]) + 4
    x0, y0 = int(max(0, u[0] - m)), int(max(0, u[1] - m))
    x1, y1 = int(min(W, u[2] + m)), int(min(H, u[3] + m))
    crop = cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    sx, sy = size / max(1, x1 - x0), size / max(1, y1 - y0)
    masks = np.zeros((2, size, size), np.float32)
    for k, r in enumerate((a, b)):
        masks[k, int((r[1] - y0) * sy):int(np.ceil((r[3] - y0) * sy)),
              int((r[0] - x0) * sx):int(np.ceil((r[2] - x0) * sx))] = 1
    x = np.concatenate([crop.transpose(2, 0, 1), masks], 0)

    area = lambda r: max(1.0, (r[2] - r[0]) * (r[3] - r[1]))
    sa, sb = np.sqrt(area(a)), np.sqrt(area(b))
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    gx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    gy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    geo = np.array([
        ((b[0] + b[2]) - (a[0] + a[2])) / 2 / sa, ((b[1] + b[3]) - (a[1] + a[3])) / 2 / sa,
        np.log(sb / sa), inter / area(a), inter / area(b), np.hypot(gx, gy) / min(sa, sb),
        np.log(sa / W * 10), np.log(sb / W * 10)], np.float32)
    return x, geo


def jitter(rng, box, f=0.03):
    w, h = box[2] - box[0], box[3] - box[1]
    return [box[0] + rng.normal(0, f) * w, box[1] + rng.normal(0, f) * h,
            box[2] + rng.normal(0, f) * w, box[3] + rng.normal(0, f) * h]


class PairStream(IterableDataset):
    """(crop, geo, label) for Level 2, from ground-truth boxes with small jitter.

    three_way (v3): label 0 = unrelated, 1 = same object (parts of one icon),
    2 = same group but different objects (card + its text). Text blocks take part too.
    Otherwise (v2): label 1.0 = same group.
    """

    def __init__(self, W=512, H=288, exclude=(), seed=1, per_scene=16, three_way=True, assets=None):
        self.W, self.H, self.exclude, self.seed, self.k = W, H, tuple(exclude), seed, per_scene
        self.three_way, self.assets = three_way, assets

    def __iter__(self):
        rng = _rng(self.seed)
        while True:
            s = scene(rng, self.W, self.H, self.exclude, extras=self.three_way, assets=self.assets)
            bx = s["boxes"] + (s["texts"] + s["strokes"] if self.three_way else [])
            pairs = candidate_pairs([b["box"] for b in bx], self.W, self.H)
            if not pairs:
                continue

            def label(p):
                a, b = bx[p[0]], bx[p[1]]
                if not self.three_way:
                    return int(a["group"] == b["group"])
                return 1 if a["obj"] == b["obj"] else (2 if a["group"] == b["group"] else 0)
            by = {}
            for p in pairs:
                by.setdefault(label(p), []).append(p)
            pick = []                                       # roughly balanced classes
            for lst in by.values():
                pick += [lst[i] for i in rng.choice(len(lst), min(len(lst), self.k // len(by)), replace=False)]
            for p in pick:
                i, j = p if rng.random() < 0.5 else p[::-1]
                x, geo = pair_input(s["image"], jitter(rng, bx[i]["box"]), jitter(rng, bx[j]["box"]))
                lab = label(p)
                yield (torch.from_numpy(x), torch.from_numpy(geo),
                       torch.tensor(lab) if self.three_way else torch.tensor(float(lab)))


# ------------------------------------------------------------------ object classifier

OBJ_SIZE = 96


def obj_input(img, box, size=OBJ_SIZE, ctx=2.0):
    """4-channel context crop (RGB + object mask), ctx times the object's size, + 6 geometry numbers.
    96 px so that the object itself still covers ~48 px: textures (photo vs flat fill) stay visible."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0, 8) * ctx / 2                  # square crop, keeps the shape's aspect
    X0, Y0, X1, Y1 = cx - s, cy - s, cx + s, cy + s
    pad = int(np.ceil(max(0, -X0, -Y0, X1 - W, Y1 - H))) + 1
    im = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = im[int(Y0) + pad:int(Y1) + pad, int(X0) + pad:int(X1) + pad]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    m = np.zeros((size, size), np.float32)
    k = size / (2 * s)
    m[int((y0 - Y0) * k):int(np.ceil((y1 - Y0) * k)), int((x0 - X0) * k):int(np.ceil((x1 - X0) * k))] = 1
    x = np.concatenate([crop.transpose(2, 0, 1), m[None]], 0)
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    geo = np.array([w / W, h / H, np.log(w / h), cx / W, cy / H, np.log(w * h / (W * H))], np.float32)
    return x, geo


def objects(s):
    """Ground-truth objects of a scene: (union box, class id) per object id."""
    from .model import OBJ_CLASSES
    by = {}
    for b in s["boxes"] + s["texts"] + s.get("strokes", []):
        o = by.setdefault(b["obj"], [list(b["box"]), b["cls"]])
        o[0] = [min(o[0][0], b["box"][0]), min(o[0][1], b["box"][1]),
                max(o[0][2], b["box"][2]), max(o[0][3], b["box"][3])]
    return [(box, OBJ_CLASSES.index(c)) for box, c in by.values()]


class ObjStream(IterableDataset):
    """(crop, geo, class) for the object classifier, from ground-truth objects with jitter."""

    def __init__(self, W=512, H=288, exclude=(), seed=2, per_scene=12, assets=None):
        self.W, self.H, self.exclude, self.seed, self.k = W, H, tuple(exclude), seed, per_scene
        self.assets = assets

    def __iter__(self):
        rng = _rng(self.seed)
        while True:
            s = scene(rng, self.W, self.H, self.exclude, assets=self.assets)
            obs = objects(s)
            by = {}
            for o in obs:
                by.setdefault(o[1], []).append(o)
            pick = []                     # same count per class present (rare classes repeat, with new jitter)
            for lst in by.values():
                k = max(1, self.k // len(by))
                pick += [lst[i] for i in rng.choice(len(lst), k, replace=len(lst) < k)]
            for box, c in pick:
                x, geo = obj_input(s["image"], jitter(rng, box, 0.05))
                yield torch.from_numpy(x), torch.from_numpy(geo), torch.tensor(c)
