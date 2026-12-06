"""Second stage for shapes, pictures and icons: classify the image-processing proposals.

detector/proposals.py finds boxes without learning (no sim-to-real gap there) but does not
say what they are. This module trains a small CNN on crops of synthetic slides to label each
proposal as background / shape / picture / icon, then combines the result with the
detector's title and text boxes.

    # 1. crops from synthetic slides (GT text boxes are masked out, like OCR lines on real slides)
    python -m detector.objcls build data/pools/pool_tpl data/pools/pool_rand --out data/objcls
    # 2. train (GPU: a few minutes; --arch small = our CNN, resnet18 = ImageNet-pretrained)
    python -m detector.objcls train data/objcls --arch small --out runs/objcls/small
    # 3. predict real slides -> JSON in detector.predict format (YOLO JSON gives title/text)
    python -m detector.objcls predict runs/objcls/small/best.pt data/real/yolo/images/test \\
        --yolo results/pred_eval/r0.50 --out results/pred_eval/objcls_small
    # 4. AP@0.5 for shape / picture / icon against the hand labels
    python -m detector.objcls eval data/real/yolo --pred results/pred_eval/r0.50 results/pred_eval/objcls_small

Each crop is the proposal box plus 15 % context on every side, resized to 64x64, with 6
geometry numbers (centre, size, log aspect, log area), since "small and square" is most of
what separates an icon from a picture.
"""
import argparse
import glob
import json
import math
import os

import numpy as np

CLASSES = ["background", "shape", "picture", "icon"]
YOLO_CLASSES = ["title", "text", "shape", "picture", "icon"]
OBJ = {"shape", "picture", "icon"}
SIZE = 64
PAD = 0.15
EXT = (".png", ".jpg", ".jpeg", ".webp")


# ---------------------------------------------------------------- crops and geometry
def crop(img, box, size=SIZE, pad=PAD):
    import cv2
    H, W = img.shape[:2]
    x, y, w, h = box
    px, py = pad * w, pad * h
    x0, y0 = int(round(x - px)), int(round(y - py))
    x1, y1 = int(round(x + w + px)), int(round(y + h + py))
    out = np.zeros((max(1, y1 - y0), max(1, x1 - x0), 3), np.uint8)
    out[:] = np.median(img[::8, ::8].reshape(-1, 3), 0)          # outside the slide: slide colour
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def geometry(box, W, H):
    x, y, w, h = box
    return np.array([(x + w / 2) / W, (y + h / 2) / H, w / W, h / H,
                     math.log(max(w, 1) / max(h, 1)), math.log(max(w * h, 1) / (W * H))], np.float32)


def read_labels(path, W, H):
    out = []
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) == 5:
                k, cx, cy, w, h = int(p[0]), *map(float, p[1:])
                out.append((YOLO_CLASSES[k], [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H]))
    return out


# ---------------------------------------------------------------- 1. build
def build(a):
    import cv2
    from .proposals import iou, propose

    rng = np.random.default_rng(a.seed)
    for split in ("train", "val"):
        X, G, Y = [], [], []
        files = []
        for pool in a.pools:
            fs = sorted(f for f in glob.glob(os.path.join(pool, "images", split, "*")) if f.lower().endswith(EXT))
            files += fs[:a.max_per_pool] if a.max_per_pool else fs
        for i, f in enumerate(files):
            img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            lab = f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
            gt = read_labels(lab, W, H)
            if split == "train":
                img = degrade(img, rng)
            text = [b for c, b in gt if c in ("title", "text")]
            objs = [(c, b) for c, b in gt if c in OBJ]
            pos, neg = [], []
            for p in propose(img, text):
                best = max(((iou(p, b), c) for c, b in objs), default=(0.0, None))
                if best[0] >= 0.5:
                    pos.append((p, CLASSES.index(best[1])))
                elif best[0] < 0.3:
                    neg.append((p, 0))
            for c, b in objs:                        # the true boxes too, slightly moved
                for _ in range(a.gt_copies):
                    j = rng.normal(0, 0.04, 4) * [b[2], b[3], b[2], b[3]]
                    pos.append(([b[0] + j[0], b[1] + j[1], max(4, b[2] + j[2]), max(4, b[3] + j[3])], CLASSES.index(c)))
            for _ in range(a.rand_neg):                # random boxes: plain background and parts of things
                w = W * rng.uniform(0.02, 0.4)
                h = min(H * 0.9, w * rng.uniform(0.3, 3.0))
                r = [rng.uniform(0, W - w), rng.uniform(0, H - h), w, h]
                if all(iou(r, b) < 0.3 for _, b in objs):
                    neg.append((r, 0))
            rng.shuffle(neg)
            neg = neg[:max(a.min_neg, a.neg_ratio * len(pos))]
            for box, k in pos + neg:
                X.append(crop(img, box))
                G.append(geometry(box, W, H))
                Y.append(k)
            if (i + 1) % 200 == 0:
                print(f"{split}: {i + 1}/{len(files)} slides, {len(Y)} crops", flush=True)
        os.makedirs(a.out, exist_ok=True)
        Y = np.array(Y, np.int64)
        np.savez(os.path.join(a.out, f"{split}.npz"), x=np.stack(X), g=np.stack(G), y=Y)
        print(f"{split}: {len(Y)} crops from {len(files)} slides, per class "
              + ", ".join(f"{c} {int((Y == k).sum())}" for k, c in enumerate(CLASSES)))


# ---------------------------------------------------------------- 2. model + train
def make_model(arch, pretrained=True):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if arch == "small":                    # our CNN: 4 conv stages, 64 -> 4x4, ~0.4 M weights
                def stage(i, o):
                    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                         nn.MaxPool2d(2))
                self.body = nn.Sequential(stage(3, 32), stage(32, 64), stage(64, 128), stage(128, 192),
                                          nn.AdaptiveAvgPool2d(1), nn.Flatten())
                feat = 192
            elif arch == "resnet18":
                import torchvision
                m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
                m.fc = nn.Identity()
                self.body, feat = m, 512
            else:
                raise ValueError(arch)
            self.geo = nn.Sequential(nn.Linear(6, 32), nn.ReLU(True))
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat + 32, 128), nn.ReLU(True),
                                      nn.Linear(128, len(CLASSES)))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x, g):                   # x: uint8 or float in [0, 1], N x 3 x 64 x 64
            if x.dtype == torch.uint8:
                x = x.float() / 255
            x = (x - self.mean) / self.std
            return self.head(torch.cat([self.body(x), self.geo(g)], 1))

    return Net()


def augment(x):
    """Sim-to-real on a batch of crops (N x 3 x H x W, uint8, any device), all tensor ops so it runs
    on the GPU: brightness, contrast, saturation, channel shuffle, grey, blur, noise. (JPEG and
    downscaling are applied to whole slides in `build`.)"""
    import torch
    import torch.nn.functional as F
    x = x.float() / 255
    n, dev = len(x), x.device
    r = lambda lo, hi: torch.empty(n, 1, 1, 1, device=dev).uniform_(lo, hi)   # noqa: E731
    x = x * r(0.7, 1.3)                                                     # brightness
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * r(0.7, 1.3) + m                                           # contrast
    g = x.mean(1, keepdim=True)
    x = (x - g) * r(0.4, 1.6) + g                                           # saturation
    perm = torch.rand(n, device=dev) < 0.3                                  # hue-ish: swap colour channels
    if perm.any():
        x[perm] = x[perm][:, torch.randperm(3, device=dev)]
    grey = torch.rand(n, device=dev) < 0.05
    x[grey] = x[grey].mean(1, keepdim=True).expand(-1, 3, -1, -1)
    blur = torch.rand(n, device=dev) < 0.25
    if blur.any():
        k = torch.tensor([1.0, 2.0, 1.0], device=dev)
        k = (k[:, None] * k[None, :] / 16).expand(3, 1, 3, 3)
        x[blur] = F.conv2d(F.pad(x[blur], (1, 1, 1, 1), mode="replicate"), k, groups=3)
    x = x + 0.03 * torch.rand(n, 1, 1, 1, device=dev) * torch.randn_like(x)
    return x.clamp(0, 1)


def degrade(img, rng):
    """Whole-slide JPEG + downscale, like real exported slides."""
    import cv2
    H, W = img.shape[:2]
    if rng.random() < 0.4:
        s = rng.uniform(0.45, 0.9)
        img = cv2.resize(cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA), (W, H))
    if rng.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 95))])
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return img


def train(a):
    import torch
    import torch.nn as nn

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    tr, va = np.load(os.path.join(a.data, "train.npz")), np.load(os.path.join(a.data, "val.npz"))
    Xtr, Gtr, Ytr = torch.from_numpy(tr["x"]).permute(0, 3, 1, 2), torch.from_numpy(tr["g"]), torch.from_numpy(tr["y"])
    Xva, Gva, Yva = torch.from_numpy(va["x"]).permute(0, 3, 1, 2), torch.from_numpy(va["g"]), torch.from_numpy(va["y"])
    model = make_model(a.arch).to(dev)
    counts = torch.bincount(Ytr, minlength=len(CLASSES)).float()
    w = (counts.sum() / (len(CLASSES) * counts.clamp(min=1))) ** 0.5     # soften the class imbalance
    loss_fn = nn.CrossEntropyLoss(weight=w.to(dev), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * math.ceil(len(Ytr) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    os.makedirs(a.out, exist_ok=True)
    best, log = -1.0, []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Ytr))
        tot = 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            x = augment(Xtr[idx].to(dev))
            out = model(x, Gtr[idx].to(dev))
            loss = loss_fn(out, Ytr[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        acc, per = evaluate_crops(model, Xva, Gva, Yva, dev)
        log.append(dict(epoch=ep + 1, loss=tot / len(Ytr), val_acc=acc, val_recall=per))
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / len(Ytr):.3f} val acc {acc:.3f} "
              + " ".join(f"{c} {r:.2f}" for c, r in zip(CLASSES, per)), flush=True)
        score = float(np.mean(per))                # balanced accuracy picks the checkpoint
        torch.save(dict(arch=a.arch, state=model.state_dict()), os.path.join(a.out, "last.pt"))
        if score > best:
            best = score
            torch.save(dict(arch=a.arch, state=model.state_dict()), os.path.join(a.out, "best.pt"))
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)


def evaluate_crops(model, X, G, Y, dev, batch=1024):
    import torch
    model.eval()
    pred = []
    with torch.no_grad():
        for i in range(0, len(Y), batch):
            pred.append(model(X[i:i + batch].to(dev), G[i:i + batch].to(dev)).argmax(1).cpu())
    pred = torch.cat(pred)
    per = [float((pred[Y == k] == k).float().mean()) if (Y == k).any() else float("nan") for k in range(len(CLASSES))]
    return float((pred == Y).float().mean()), per


# ---------------------------------------------------------------- 3. predict
class ObjectClassifier:
    def __init__(self, weights, device=None):
        import torch
        self.torch = torch
        ck = torch.load(weights, map_location="cpu")
        self.model = make_model(ck["arch"], pretrained=False)
        self.model.load_state_dict(ck["state"])
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.dev).eval()

    def __call__(self, img, boxes):
        """-> (N x 4 probabilities) for boxes [x, y, w, h] on img (RGB)."""
        torch = self.torch
        if not boxes:
            return np.zeros((0, len(CLASSES)), np.float32)
        H, W = img.shape[:2]
        x = torch.from_numpy(np.stack([crop(img, b) for b in boxes])).permute(0, 3, 1, 2).to(self.dev)
        g = torch.from_numpy(np.stack([geometry(b, W, H) for b in boxes])).to(self.dev)
        with torch.no_grad():
            return torch.softmax(self.model(x, g), 1).cpu().numpy()


def nms(dets, thr=0.5):
    from .proposals import iou
    keep = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if all(k["cls"] != d["cls"] or iou(k["bbox"], d["bbox"]) < thr for k in keep):
            keep.append(d)
    return keep


# Per-class floor and cross-class clean-up for the final boxes (chosen on the 20 real slides,
# results/shape_fp.md). Shape F1 0.53 -> 0.60: most wrong shapes were low-confidence boxes or a
# second, "shape" box on an icon / picture that is already detected.
CLASS_CONF = {"shape": 0.5}
XCLASS_IOU = 0.3


def tidy(dets, class_conf=CLASS_CONF, xclass_iou=XCLASS_IOU, xclass_conf=0.25):
    """Drop boxes below their class floor, then shapes that overlap an icon or picture box
    (only icon / picture boxes at conf >= xclass_conf count, so low-conf eval runs stay fair)."""
    from .proposals import iou
    dets = [d for d in dets if d["conf"] >= class_conf.get(d["cls"], 0.0)]
    objs = [d["bbox"] for d in dets if d["cls"] in ("icon", "picture") and d["conf"] >= xclass_conf]
    return [d for d in dets if d["cls"] != "shape" or all(iou(d["bbox"], b) < xclass_iou for b in objs)]


def drop_grid_cells(boxes, min_group=8, tol=0.15):
    """Drop boxes that come in a run of >= min_group of the same size: cells of a table or
    grid drawing (each cell is a closed contour), not icons. Real slides rarely repeat one
    icon size 8 times."""
    keep = []
    for b in boxes:
        same = sum(abs(c[2] - b[2]) <= tol * b[2] and abs(c[3] - b[3]) <= tol * b[3] for c in boxes)
        if same < min_group:
            keep.append(b)
    return keep


def objects(img, text_boxes, clf, min_conf=0.3):
    from .proposals import propose
    boxes = drop_grid_cells(propose(img, text_boxes))
    probs = clf(img, boxes)
    dets = []
    for b, p in zip(boxes, probs):
        k = int(p[1:].argmax()) + 1
        if p[k] >= min_conf and p[k] > p[0]:
            dets.append(dict(cls=CLASSES[k], conf=round(float(p[k]), 3), bbox=[round(v, 1) for v in b]))
    return nms(dets)


def predict(a):
    import cv2
    from rebuild.ocr import Ocr

    clf, ocr = ObjectClassifier(a.weights, a.device), Ocr()
    files = [a.src] if os.path.isfile(a.src) else sorted(
        f for f in glob.glob(os.path.join(a.src, "*")) if f.lower().endswith(EXT))
    if not files:
        raise SystemExit(f"no images in {a.src}")
    os.makedirs(a.out, exist_ok=True)
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        img = cv2.cvtColor(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        dets = [d for d in objects(img, [l.box for l in ocr(img)], clf, a.conf) if d["cls"] in a.classes.split(",")]
        if a.yolo:
            y = json.load(open(os.path.join(a.yolo, stem + ".json"), encoding="utf-8"))["detections"]
            keep = ("title", "text") if a.mode == "replace" else tuple(YOLO_CLASSES)
            dets = nms([d for d in y if d["cls"] in keep and d["conf"] >= a.yolo_conf] + dets)
        if a.tidy:
            dets = tidy(dets, class_conf={} if a.tidy == "xclass" else CLASS_CONF)
        with open(os.path.join(a.out, stem + ".json"), "w", encoding="utf-8") as fh:
            json.dump(dict(image=f, detections=dets), fh, indent=1)
        print(f"{stem}: {len(dets)} boxes", flush=True)


# ---------------------------------------------------------------- 4. eval
def ap50(dets, gts):
    """dets: list of (image, conf, box); gts: dict image -> list of boxes. VOC all-point AP."""
    from .proposals import iou
    n = sum(len(v) for v in gts.values())
    if n == 0:
        return float("nan"), float("nan")
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp = []
    for im, _, b in sorted(dets, key=lambda d: -d[1]):
        best, j = 0.0, -1
        for i, g in enumerate(gts.get(im, [])):
            o = iou(b, g)
            if o > best and not used[im][i]:
                best, j = o, i
        if best >= 0.5:
            used[im][j] = True
            tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp, float)
    if not len(tp):
        return 0.0, 0.0
    ctp = np.cumsum(tp)
    rec, prec = ctp / n, ctp / np.arange(1, len(tp) + 1)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), float(rec[-1])


def evaluate(a):
    from PIL import Image
    imgs = sorted(f for f in glob.glob(os.path.join(a.real, "images", "test", "*")) if f.lower().endswith(EXT))
    if not imgs:
        raise SystemExit(f"no images in {a.real}/images/test: copy the labelled set (data/real/yolo) there first")
    gts = {c: {} for c in YOLO_CLASSES}
    for f in imgs:
        stem = os.path.splitext(os.path.basename(f))[0]
        W, H = Image.open(f).size
        for c, b in read_labels(os.path.join(a.real, "labels", "test", stem + ".txt"), W, H):
            gts[c].setdefault(stem, []).append(b)
    rows = ["| predictions | " + " | ".join(f"{c} AP50 / R" for c in YOLO_CLASSES) + " | mean AP50 |",
            "|---|" + "---|" * (len(YOLO_CLASSES) + 1)]
    for p in a.pred:
        dets = {c: [] for c in YOLO_CLASSES}
        for f in imgs:
            stem = os.path.splitext(os.path.basename(f))[0]
            path = os.path.join(p, stem + ".json")
            if os.path.exists(path):
                for d in json.load(open(path, encoding="utf-8"))["detections"]:
                    dets[d["cls"]].append((stem, d["conf"], d["bbox"]))
        res = [ap50(dets[c], gts[c]) for c in YOLO_CLASSES]
        rows.append(f"| {p} | " + " | ".join(f"{ap:.3f} / {r:.2f}" for ap, r in res)
                    + f" | {np.nanmean([ap for ap, _ in res]):.3f} |")
    text = "\n".join(rows) + "\n"
    print(text)
    if a.out:
        open(a.out, "w").write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("pools", nargs="+", help="slidegen datasets (images/{train,val}, labels/{train,val})")
    b.add_argument("--out", default="data/objcls")
    b.add_argument("--max-per-pool", type=int, default=0, help="0 = all slides")
    b.add_argument("--gt-copies", type=int, default=1)
    b.add_argument("--neg-ratio", type=int, default=2)
    b.add_argument("--min-neg", type=int, default=6)
    b.add_argument("--rand-neg", type=int, default=6, help="random background boxes per slide")
    b.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("data")
    t.add_argument("--arch", default="small", choices=["small", "resnet18"])
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--device", default=None)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="runs/objcls/small")
    p = sub.add_parser("predict")
    p.add_argument("weights")
    p.add_argument("src", help="image or folder")
    p.add_argument("--out", required=True)
    p.add_argument("--yolo", help="detector.predict JSON folder for title/text (and, with --mode union, objects)")
    p.add_argument("--mode", default="union", choices=["replace", "union"],
                   help="replace: objects only from proposals; union: also keep the detector's objects")
    p.add_argument("--yolo-conf", type=float, default=0.0)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--classes", default="shape,icon",
                   help="classes to take from the proposals (pictures: 12 real labels, proposals hurt them)")
    p.add_argument("--device", default=None)
    p.add_argument("--tidy", nargs="?", const="all", choices=["all", "xclass"],
                   help="apply tidy(): shape floor 0.5 + drop shapes on icons/pictures ('xclass': only the latter)")
    e = sub.add_parser("eval")
    e.add_argument("real", help="data/real/yolo (images/test, labels/test)")
    e.add_argument("--pred", nargs="+", required=True, help="JSON folders")
    e.add_argument("--out")
    a = ap.parse_args()
    dict(build=build, train=train, predict=predict, eval=evaluate)[a.cmd](a)


if __name__ == "__main__":
    main()
