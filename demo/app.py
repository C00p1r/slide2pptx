"""Gradio demo: upload slide images (or a NotebookLM .pptx), download an editable .pptx.

    python -m demo.app --weights runs/ratio/r0.50/weights/last.pt
    python -m demo.app --weights path/to/two_stage_dets_folder      # any detector JSON works too
"""
import argparse
import os
import tempfile

from PIL import Image, ImageDraw

from detector.predict import COLORS
from rebuild.build import Rebuilder
from rebuild.detect import load_detector
from rebuild.ocr import Ocr
from rebuild.run import convert, load_images


def make_app(detector, rebuilder):
    import gradio as gr

    def run(files, native_shapes, orphan_text):
        if not files:
            raise gr.Error("Upload slide images or a .pptx first.")
        rebuilder.native_shapes, rebuilder.keep_orphans = native_shapes, orphan_text
        images = []
        for f in files:
            path = f if isinstance(f, str) else f.name
            images += load_images(path)
        log, previews = [], []
        out = os.path.join(tempfile.mkdtemp(), "slides_editable.pptx")
        convert(images, detector, rebuilder, out, log=log.append)
        for name, img in images[:12]:
            vis = Image.fromarray(img)
            d = ImageDraw.Draw(vis)
            for det in detector(name, img):
                x, y, w, h = det["bbox"]
                d.rectangle([x, y, x + w, y + h], outline=COLORS.get(det["cls"], (0, 0, 0)), width=3)
            previews.append((vis, name))
        return out, previews, "\n".join(log)

    with gr.Blocks(title="slide2pptx") as app:
        gr.Markdown("# slide2pptx\nSlide image → editable PowerPoint. "
                    "Boxes: red title, blue text, green shape, orange picture, purple icon.")
        with gr.Row():
            with gr.Column():
                files = gr.File(file_count="multiple", file_types=["image", ".pptx"], label="Slide images or NotebookLM .pptx")
                native = gr.Checkbox(True, label="Flat shapes as native PowerPoint shapes")
                orphan = gr.Checkbox(True, label="Keep text the detector missed (OCR only)")
                btn = gr.Button("Convert", variant="primary")
            with gr.Column():
                out = gr.File(label="Editable .pptx")
                log = gr.Textbox(label="Log", lines=6)
        gallery = gr.Gallery(label="Detections", columns=3, height="auto")
        btn.click(run, [files, native, orphan], [out, gallery, log])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="detector .pt, or a detector JSON folder")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--ocr-dir")
    ap.add_argument("--objcls", help="object classifier weights (detector/objcls.py): add proposal shapes and icons")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    det = load_detector(a.weights, objcls=a.objcls,
                        **({} if a.weights.endswith(".json") or os.path.isdir(a.weights) else {"conf": a.conf}))
    make_app(det, Rebuilder(Ocr(a.ocr_dir))).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
