"""Download openly licensed assets for the v5 generator (boxseg/synth.py --assets).

    python tools/fetch_assets.py --out assets            # icons + photos + textures
    python tools/fetch_assets.py --out assets --only icons

Sources (all fetched over plain HTTPS, no npm needed):
    icons     npm tarballs: Phosphor (MIT), Tabler (MIT), Lucide (ISC), Twemoji SVG
              (graphics CC BY 4.0, Twitter / X; credit it in the report). Rendered with cairosvg to
              96x96 and stored in icons.npz: mono_fill / mono_line (alpha masks, coloured at paste
              time) and color (RGBA emoji).
    photos    picsum.photos (Unsplash photos, Unsplash licence), random 400-800 px images.
    textures  ambientCG (CC0) colour maps of paper, fabric, wood, metal, plaster, concrete:
              backgrounds and unlabelled distractor patches.

Every source is optional: what fails is skipped and the generator falls back to its
procedural drawing for that part.
"""
import argparse
import io
import json
import os
import tarfile
import urllib.request
import zipfile

import numpy as np
from PIL import Image

NPM = {  # package -> (style rule)
    "@phosphor-icons/core": "phosphor",
    "@tabler/icons": "tabler",
    "lucide-static": "lucide",
    "@twemoji/svg": "twemoji",
}
SIZE = 96
UA = {"User-Agent": "boxseg-asset-fetch/1.0"}


def get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def npm_tarball(pkg):
    meta = json.loads(get(f"https://registry.npmjs.org/{pkg}/latest"))
    return tarfile.open(fileobj=io.BytesIO(get(meta["dist"]["tarball"], 300)))


def render(svg, size=SIZE):
    import cairosvg
    png = cairosvg.svg2png(bytestring=svg, output_width=size, output_height=size)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def fetch_icons(out, per_set, rng):
    mono_fill, mono_line, color = [], [], []
    for pkg, kind in NPM.items():
        try:
            tf = npm_tarball(pkg)
        except Exception as e:                       # noqa: BLE001
            print("skip", pkg, e)
            continue
        names = [m for m in tf.getmembers() if m.name.endswith(".svg")]
        if kind == "phosphor":                       # assets/<weight>/<name>.svg
            fill = [m for m in names if "/assets/fill/" in m.name]
            line = [m for m in names if "/assets/regular/" in m.name or "/assets/light/" in m.name]
            groups = [(fill, mono_fill), (line, mono_line)]
        elif kind == "tabler":                       # icons/outline, icons/filled
            groups = [([m for m in names if "/icons/filled/" in m.name], mono_fill),
                      ([m for m in names if "/icons/outline/" in m.name], mono_line)]
        elif kind == "lucide":
            groups = [([m for m in names if "/icons/" in m.name], mono_line)]
        else:
            groups = [(names, color)]
        for members, dst in groups:
            if not members:
                continue
            pick = rng.choice(len(members), min(per_set, len(members)), replace=False)
            n0 = len(dst)
            for i in pick:
                svg = tf.extractfile(members[i]).read()
                if kind in ("tabler", "lucide"):     # currentColor strokes -> black
                    svg = svg.replace(b"currentColor", b"#000")
                try:
                    a = render(svg)
                except Exception:                    # noqa: BLE001
                    continue
                if a[..., 3].max() < 128:
                    continue
                dst.append(a if dst is color else a[..., 3])
            print(f"{pkg}: {len(dst) - n0} icons")
    if not (mono_fill or mono_line or color):
        return
    z = lambda l, shp: np.stack(l) if l else np.zeros((0,) + shp, np.uint8)
    np.savez_compressed(os.path.join(out, "icons.npz"), mono_fill=z(mono_fill, (SIZE, SIZE)),
                        mono_line=z(mono_line, (SIZE, SIZE)), color=z(color, (SIZE, SIZE, 4)))
    print("icons.npz:", len(mono_fill), "filled,", len(mono_line), "line,", len(color), "colour")


def fetch_photos(out, n, rng):
    d = os.path.join(out, "photos")
    os.makedirs(d, exist_ok=True)
    ok = 0
    for i in range(n):
        w, h = int(rng.integers(400, 800)), int(rng.integers(300, 700))
        try:
            data = get(f"https://picsum.photos/{w}/{h}?random={i}", 30)
            Image.open(io.BytesIO(data)).convert("RGB").save(os.path.join(d, f"p{i:04d}.jpg"), quality=88)
            ok += 1
        except Exception as e:                       # noqa: BLE001
            print("photo", i, e)
            if ok == 0 and i >= 3:
                break
    print("photos:", ok)


TEXTURE_QUERIES = ["paper", "fabric", "wood", "metal", "plaster", "concrete", "leather", "cardboard"]


def fetch_textures(out, per_query):
    d = os.path.join(out, "textures")
    os.makedirs(d, exist_ok=True)
    ok = 0
    for q in TEXTURE_QUERIES:
        try:
            meta = json.loads(get("https://ambientcg.com/api/v2/full_json?type=Material&include=downloadData"
                                  f"&limit={per_query}&q={q}"))
        except Exception as e:                       # noqa: BLE001
            print("textures", q, e)
            continue
        for asset in meta.get("foundAssets", []):
            dl = [f for c in asset.get("downloadFolders", {}).values()
                  for cat in c.get("downloadFiletypeCategories", {}).values()
                  for f in cat.get("downloads", []) if f.get("attribute") == "1K-JPG"]
            if not dl:
                continue
            try:
                zf = zipfile.ZipFile(io.BytesIO(get(dl[0]["downloadLink"], 120)))
                col = [n for n in zf.namelist() if "Color" in n and n.lower().endswith(".jpg")]
                if col:
                    Image.open(zf.open(col[0])).convert("RGB").resize((512, 512)).save(
                        os.path.join(d, f"{asset['assetId']}.jpg"), quality=88)
                    ok += 1
            except Exception as e:                   # noqa: BLE001
                print("texture", asset.get("assetId"), e)
    print("textures:", ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="assets")
    ap.add_argument("--only", nargs="*", default=["icons", "photos", "textures"])
    ap.add_argument("--icons-per-set", type=int, default=1500)
    ap.add_argument("--photos", type=int, default=400)
    ap.add_argument("--textures-per-query", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    if "icons" in a.only:
        fetch_icons(a.out, a.icons_per_set, rng)
    if "photos" in a.only:
        fetch_photos(a.out, a.photos, rng)
    if "textures" in a.only:
        fetch_textures(a.out, a.textures_per_query)


if __name__ == "__main__":
    main()
