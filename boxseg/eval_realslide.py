"""Evaluate YOLO and the boxseg pipeline on RealSlide (NerdyVisky/RealSlide, MIT, 1,041 lecture slides).

    python -m boxseg.eval_realslide --root data/realslide --yolo runs/ratio/r0.50/weights/last.pt \
        --boxseg v4=runs/boxseg/seg_v4.pt,runs/boxseg/group_v4.pt,runs/boxseg/cls_v4.pt --n 400

RealSlide's 16 classes do not match ours one to one, so the comparison uses:
    title                                        -> title
    text, enumeration, heading, url, code, equation,
    figure_caption, table_caption, footer_element, slideNr -> text
    natural_image                                -> picture
    logo                                         -> icon
    diagram, chart, table                        -> ignore regions
`shape` cannot be scored (RealSlide boxes whole diagrams, we box their parts), and predictions
whose centre falls inside an ignore region are dropped before matching, so the parts of a
diagram are neither rewarded nor punished. AP@0.5 per class, VOC style (boxseg.boxes.ap_per_class).
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from .boxes import ap_per_class
from .model import OBJ_CLASSES

MAP = dict(title="title", text="text", enumeration="text", heading="text", url="text", code="text",
           equation="text", figure_caption="text", table_caption="text", footer_element="text",
           slideNr="text", natural_image="picture", logo="icon")
IGNORE = {"diagram", "chart", "table"}


def load(root, n, seed):
    items = []
    for split in ("real_val", "real_train"):
        c = json.load(open(os.path.join(root, "Slide_Element_Detection_Annotations", f"{split}.json")))
        cats = {x["id"]: x["name"] for x in c["categories"]}
        anns = {}
        for a in c["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        for im in c["images"]:
            gt, gc, ign = [], [], []
            for a in anns.get(im["id"], []):
                x, y, w, h = a["bbox"]
                name = cats[a["category_id"]]
                if name in IGNORE:
                    ign.append([x, y, x + w, y + h])
                elif name in MAP:
                    gt.append([x, y, x + w, y + h])
                    gc.append(OBJ_CLASSES.index(MAP[name]))
            items.append((os.path.join(root, split, im["file_name"]), im["width"], im["height"],
                          np.array(gt, np.float32).reshape(-1, 4), np.array(gc, int),
                          np.array(ign, np.float32).reshape(-1, 4)))
    rng = np.random.default_rng(seed)
    if n and n < len(items):
        items = [items[i] for i in sorted(rng.choice(len(items), n, replace=False))]
    return items


def drop_ignored(pb, pc, ps, ign):
    if len(ign) == 0 or len(pb) == 0:
        return pb, pc, ps
    cx, cy = (pb[:, 0] + pb[:, 2]) / 2, (pb[:, 1] + pb[:, 3]) / 2
    inside = ((cx[:, None] > ign[None, :, 0]) & (cx[:, None] < ign[None, :, 2]) &
              (cy[:, None] > ign[None, :, 1]) & (cy[:, None] < ign[None, :, 3])).any(1)
    return pb[~inside], pc[~inside], ps[~inside]


def run_yolo(weights, items, imgsz=1280):
    from ultralytics import YOLO
    m = YOLO(weights)
    out = []
    for f, W, H, *_ in items:
        r = m.predict(f, imgsz=imgsz, conf=0.001, verbose=False, device="cpu")[0]
        b = r.boxes
        out.append((b.xyxy.numpy().astype(np.float32), b.cls.numpy().astype(int), b.conf.numpy().astype(np.float32)))
    return out


def run_boxseg(paths, items, size=(768, 432), **kw):
    from .evaluate import load_pairnet, load_unet
    from .pipeline import load_clsnet, run
    seg, grp, cls = paths
    unet, _ = load_unet(seg, "cpu")
    pair, clsnet = load_pairnet(grp, "cpu"), load_clsnet(cls, "cpu")
    W, H = size
    out = []
    for f, w0, h0, *_ in items:
        img = np.array(Image.open(f).convert("RGB").resize((W, H), Image.BILINEAR))
        res = run(img, unet, pair, clsnet, "cpu", min_side=int(8 * W / 512), **kw)
        b = np.array([r["box"] for r in res], np.float32).reshape(-1, 4) * [w0 / W, h0 / H, w0 / W, h0 / H]
        out.append((b.astype(np.float32), np.array([OBJ_CLASSES.index(r["cls"]) for r in res], int),
                    np.array([r["score"] for r in res], np.float32)))
    return out


def score(preds, items):
    per = []
    for (pb, pc, ps), (_, _, _, gt, gc, ign) in zip(preds, items):
        per.append((*drop_ignored(pb, pc, ps, ign), gt, gc))
    return ap_per_class(per, len(OBJ_CLASSES))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--yolo", nargs="*", default=[], help="name=weights.pt")
    ap.add_argument("--boxseg", nargs="*", default=[], help="name=seg.pt,group.pt,cls.pt")
    ap.add_argument("--n", type=int, default=0, help="random subset (0 = all 1,041)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=None, help="folder for per-model predictions (.npz)")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    items = load(a.root, a.n, a.seed)
    n_gt = [int(sum((it[4] == c).sum() for it in items)) for c in range(len(OBJ_CLASSES))]
    rows = {}
    for spec, fn in [(s, "yolo") for s in a.yolo] + [(s, "boxseg") for s in a.boxseg]:
        name, path = spec.split("=", 1)
        cache = a.cache and os.path.join(a.cache, f"{name}_{a.n}_{a.seed}.npz")
        if cache and os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            preds = list(z["preds"])
        else:
            preds = run_yolo(path, items) if fn == "yolo" else run_boxseg(path.split(","), items)
            if cache:
                os.makedirs(a.cache, exist_ok=True)
                np.savez(cache, preds=np.array(preds, dtype=object))
        rows[name] = score(preds, items)
        print(name, " ".join(f"{v:.3f}" for v in rows[name]), flush=True)
    used = [c for c in range(len(OBJ_CLASSES)) if n_gt[c] > 0]
    lines = [f"### RealSlide, {len(items)} slides (AP@0.5; diagram / chart / table = ignore regions)", "",
             "| model | " + " | ".join(f"{OBJ_CLASSES[c]} ({n_gt[c]})" for c in used) + " | mean |",
             "|---" * (len(used) + 2) + "|"]
    for name, aps in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{aps[c]:.3f}" for c in used) +
                     f" | **{np.mean([aps[c] for c in used]):.3f}** |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.report:
        with open(a.report, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
