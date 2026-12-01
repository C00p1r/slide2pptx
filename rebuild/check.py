"""Render a rebuilt .pptx with LibreOffice and compare it with the input images.

    python -m rebuild.check results/rebuilt.pptx SRC --out results/rebuild_check

Writes <name>_cmp.jpg (input | rebuilt render) per slide and summary.md with SSIM
(grey, 1 = identical) between each input and its render. Needs LibreOffice + pdftoppm.
"""
import argparse
import glob
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from .run import load_images


def ssim(a, b):
    a, b = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float64) for x in (a, b)]
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    return float((((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean())


def render(pptx, width):
    tmp = tempfile.mkdtemp()
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, pptx],
                   check=True, capture_output=True)
    pdf = glob.glob(os.path.join(tmp, "*.pdf"))[0]
    subprocess.run(["pdftoppm", "-png", "-scale-to-x", str(width), "-scale-to-y", "-1", pdf,
                    os.path.join(tmp, "p")], check=True)
    pages = [np.array(Image.open(f).convert("RGB")) for f in sorted(glob.glob(os.path.join(tmp, "p*.png")))]
    shutil.rmtree(tmp)
    return pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pptx")
    ap.add_argument("src", help="the images the .pptx was built from (same SRC as rebuild.run)")
    ap.add_argument("--out", default="results/rebuild_check")
    a = ap.parse_args()
    imgs = load_images(a.src)
    pages = render(a.pptx, imgs[0][1].shape[1])
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for (name, img), page in zip(imgs, pages):
        page = cv2.resize(page, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        s = ssim(img, page)
        rows.append((name, s))
        gap = np.full((img.shape[0], 8, 3), 255, np.uint8)
        Image.fromarray(np.hstack([img, gap, page])).save(os.path.join(a.out, f"{name}_cmp.jpg"), quality=85)
        print(f"{name}: SSIM {s:.3f}")
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Rebuild check: `{os.path.basename(a.pptx)}`\n\n| slide | SSIM |\n|---|---|\n")
        fh.writelines(f"| {n} | {s:.3f} |\n" for n, s in rows)
        fh.write(f"| **mean** | **{np.mean([s for _, s in rows]):.3f}** |\n")


if __name__ == "__main__":
    main()
