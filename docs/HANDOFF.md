# Handoff (2026-12-06)

Branch `claude/project-thread-k00g43`, draft [PR #12](https://github.com/C00p1r/slide2pptx/pull/12).
Code freeze 2026-12-10, due 2026-12-15. History and reasons: `TRACE.md` (newest on top).

## Where things stand

On the 20 hand-labelled NotebookLM slides (`data/real/yolo`, IoU ≥ 0.5):

| part | best setup | result |
|---|---|---|
| text blocks | OCR line grouping + YOLO classes (`rebuild/text.py`, `group_by="ocr"`) | F1 0.779, titles 15/17 |
| objects | YOLO NotebookLM v2 ∪ CV proposals + small CNN (`detector/objcls.py --mode union`) | mean AP50 0.543 |

Per class (best setup), AP50 / recall: title 0.81 / 0.82, text 0.69 / 0.75, shape 0.59 / 0.73,
picture 0.19 / 0.25, icon 0.44 / 0.65. Details: `results/nlm2_real.md`, `results/objcls/real20.md`.

All thresholds were chosen on these same 20 slides, so the numbers are a bit optimistic.

## Files and weights

| what | where |
|---|---|
| best YOLO (NotebookLM v2) | Drive `slide2pptx/runs/nlm2/r0.50/weights/last.pt` |
| earlier YOLO models | Drive `runs/ratio/r0.50` (plain), `runs/nlm/r0.50` (v1) |
| object classifier (small CNN, 700 CPU slides) | project files `slide2pptx/runs/objcls_cpu700/best.pt`; Colab ones in Drive `runs/objcls/` |
| training pools | Drive `data/pools/pool_nlm2_tpl`, `pool_nlm2_rand` (2,500 each) |
| real labelled set | laptop `data/real/yolo`, Drive `data/real/yolo` |
| Colab notebooks | `notebooks/train_nlm2.ipynb` (YOLO v2), `train_objcls.ipynb` (classifier) |

Run the full pipeline:
```
python -m rebuild.run IMAGE --weights runs/nlm2/r0.50/weights/last.pt --objcls runs/objcls_cpu700/best.pt
```

## Update (thread 2, 2026-12-06)
- `rebuild.check` runs in the cloud now (Noto CJK + LibreOffice): mean SSIM 0.795 on the 10 demo slides.
- v2 YOLO + objcls is the default in `rebuild.run` / `demo.app` (`--no-objcls`, `--no-tidy` to turn off).
- Shapes: `detector.objcls.tidy` (floor 0.5, drop shapes on icons/pictures): precision 0.47 -> 0.68,
  F1 0.53 -> 0.61. Grid cells no longer become icons. Picture-from-plain-model: tested, not adopted.
  Details: `results/shape_fp.md`.

## To do, in order

**Before the code freeze (12/10)**
1. Run `python -m rebuild.check` on the laptop. It could not run in the cloud container
   because it has no CJK fonts. If it passes, merge PR #12.
2. Make the v2 YOLO + `--objcls` the default in `rebuild/run.py` and `demo/app.py`; copy the
   weights from Drive into `runs/`.
3. Shape false positives: shape precision fell from 0.89 (v1) to 0.48 (v2). Look at
   `results/detector/nlm2_r0.50_real/val_batch*_pred.jpg` on Drive. Likely fixes: a higher
   per-class confidence for shape, or drop shape boxes that sit almost entirely inside text.
4. Pictures got worse (recall 0.50 → 0.25 in the union). Quick fix: take picture boxes from the
   plain `runs/ratio/r0.50` model and everything else from v2.

**If there is time**
5. Label 10–30 more real slides as a held-out test set, since everything was tuned on the 20.
   The plan called for 30–50. Labelling rules: `docs/labelling.md`.
6. Icons still miss illustration-style pictures (recall 0.65). Add illustration-style icon
   assets to `slidegen/nlm.py` and retrain with `train_nlm2.ipynb` (new pool names and seeds).
7. Retrain the object classifier on the v2 pools (`train_objcls.ipynb`, point it at
   `pool_nlm2_*`). The current one has seen only 700 old-style slides.
8. Try yolo11s or more epochs on the v2 data (about 1.5 h on a T4).

**Ideas discussed, not started**
- Class-agnostic "object" mode: YOLO ∪ CV objectness reached recall 0.74 without classes.
- SAM masks from boxes, for non-rectangular objects (export as freeform or cropped picture).

## Gotchas
- RapidOCR downloads its models from modelscope; if that is blocked, copy
  `ch_PP-OCRv5_det/rec_mobile.onnx` from a working `.venv` into rapidocr's `models/`.
- `slidegen.generate --nlm-ratio 0` reproduces old datasets byte for byte; keep new generator
  features behind `b.nlm` so this stays true.
- `objcls eval` needs `data/real/yolo/images/test` present, otherwise it stops with an error.
