"""Where does the v3 pipeline lose on real slides? Splits the error by stage.

    python -m boxseg.diagnose --seg seg_v3.pt --group group_v3.pt --cls cls.pt --real data/real/yolo --size 768x432

Per ground-truth class:
  region   best IoU >= 0.5 with any raw U-Net region / text block (Level 1 found it)
  object   matched by a final object after merging (grouping kept it intact)
  cls_ok   the matched object got the right class
  oracle   classifier accuracy when given the ground-truth box itself
plus a confusion matrix of the classifier on ground-truth boxes.
"""
import argparse
import glob

import numpy as np
import torch
from PIL import Image

from .boxes import iou_matrix, masks_to_boxes, text_to_boxes
from .data import obj_input
from .evaluate import load_pairnet, load_unet, predict_maps
from .model import OBJ_CLASSES
from .pipeline import load_clsnet, run


def load_real(folder, W, H):
    out = []
    for f in sorted(glob.glob(f"{folder}/images/test/*.png")):
        lab = np.loadtxt(f.replace("images", "labels").rsplit(".", 1)[0] + ".txt", ndmin=2)
        gt = np.stack([(lab[:, 1] - lab[:, 3] / 2) * W, (lab[:, 2] - lab[:, 4] / 2) * H,
                       (lab[:, 1] + lab[:, 3] / 2) * W, (lab[:, 2] + lab[:, 4] / 2) * H], 1)
        img = np.array(Image.open(f).convert("RGB").resize((W, H), Image.BILINEAR))
        out.append((f, img, gt, lab[:, 0].astype(int)))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--cls", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--size", default="768x432")
    a = ap.parse_args()
    W, H = map(int, a.size.split("x"))
    dev = "cpu"
    unet, _ = load_unet(a.seg, dev)
    pairnet, clsnet = load_pairnet(a.group, dev), load_clsnet(a.cls, dev)
    K = len(OBJ_CLASSES)
    st = {k: np.zeros(K) for k in ("n", "region", "object", "cls_ok", "oracle")}
    conf = np.zeros((K, K), int)
    n_pred = 0
    for f, img, gt, gc in load_real(a.real, W, H):
        inside, edge, text = predict_maps(unet, img, dev, with_text=True)
        raw = np.concatenate([masks_to_boxes(inside, edge, min_side=int(8 * W / 512)), text_to_boxes(text)], 0)
        res = run(img, unet, pairnet, clsnet, dev, min_side=int(8 * W / 512))
        n_pred += len(res)
        pb = np.array([r["box"] for r in res], np.float32).reshape(-1, 4)
        pc = np.array([OBJ_CLASSES.index(r["cls"]) for r in res], int)
        ir, io = iou_matrix(gt, raw), iou_matrix(gt, pb)
        xs, gs = zip(*[obj_input(img, b) for b in gt])
        oc = clsnet(torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(gs))).argmax(1).numpy()
        for k, c in enumerate(gc):
            st["n"][c] += 1
            st["region"][c] += ir.shape[1] > 0 and ir[k].max() >= 0.5
            if io.shape[1] and io[k].max() >= 0.5:
                st["object"][c] += 1
                st["cls_ok"][c] += pc[io[k].argmax()] == c
            st["oracle"][c] += oc[k] == c
            conf[c, oc[k]] += 1
    print(f"| class | n | region found | object kept | right class (of kept) | classifier on GT box |")
    print("|---|---|---|---|---|---|")
    for c, name in enumerate(OBJ_CLASSES):
        n = st["n"][c]
        print(f"| {name} | {int(n)} | {st['region'][c] / n:.2f} | {st['object'][c] / n:.2f} | "
              f"{st['cls_ok'][c] / max(1, st['object'][c]):.2f} | {st['oracle'][c] / n:.2f} |")
    print(f"\npredicted objects: {n_pred}, labelled: {int(st['n'].sum())}\n")
    print("classifier on GT boxes (rows = truth, cols = predicted):\n")
    print("| | " + " | ".join(OBJ_CLASSES) + " |\n|---" * (K + 1) + "|")
    for c, name in enumerate(OBJ_CLASSES):
        print(f"| {name} | " + " | ".join(str(v) for v in conf[c]) + " |")


if __name__ == "__main__":
    main()
