# Shape false positives and the picture fix (20 real slides)

Setup: NotebookLM v2 YOLO (`runs/nlm2/r0.50`) ∪ proposals + small CNN (`runs/objcls_cpu700`),
evaluated on the 20 hand-labelled slides at IoU ≥ 0.5.

## Where the wrong shapes come from

At the rebuild's operating point (YOLO conf 0.25), v2 YOLO gives 116 shape boxes, 57 wrong:

| kind of wrong shape box | count |
|---|---|
| the same object is labelled **icon** (IoU ≥ 0.5) | 19 |
| a bigger box around a labelled shape, or part of one | 9 |
| right object, loose box (IoU 0.3–0.5) | 4 |
| on text / picture | 4 |
| on nothing labelled (decorations, frames, glow) | 21 |

Only 1 sits inside a text box, so "drop shapes inside text" would not help. The wrong boxes
have lower confidence (median 0.48–0.65 vs 0.89 for correct ones), and the icon mix-ups are
square (aspect 1.06 vs 2.27).

## Fix: `detector.objcls.tidy` (on by default in `rebuild.run` and `demo.app`)

1. shape boxes need conf ≥ 0.5 (F1 is flat from 0.45 to 0.7, so 0.5 is not a knife-edge pick);
2. a shape box with IoU ≥ 0.3 to an icon / picture box (conf ≥ 0.25) is dropped.

Precision / recall / F1 at the operating point:

| setup | shape | picture | icon |
|---|---|---|---|
| v2 + objcls (before) | 0.47 / 0.61 / 0.53 | 0.67 / 0.17 / 0.27 | 0.36 / 0.60 / 0.45 |
| + shape floor 0.5 | 0.59 / 0.59 / 0.59 | same | same |
| **+ drop shapes on icons/pictures** | **0.68 / 0.55 / 0.61** | same | same |

AP50 (all thresholds, `objcls eval`) is not the right score for this: a floor only removes
the low-confidence tail, so shape AP50 goes 0.587 → 0.504 while the boxes the rebuilder
actually uses get cleaner. Report the detector as mean AP50 **0.544** (no tidy) and tidy as
rebuild post-processing. `objcls predict --tidy` / `--tidy xclass` reproduce both.

## Grid cells as icons

A table or grid drawing gave dozens of proposal "icons", one per cell (Camera_Models_08:
64 icons, grid punched full of holes in the rebuilt slide). `drop_grid_cells` drops proposal
boxes that come in a run of ≥ 8 of the same size. Mean AP50 0.543 → 0.544, Camera_08 now
rebuilds with the grid intact.

## Picture boxes from the plain model: not adopted

The handoff suggested taking picture boxes from `runs/ratio/r0.50`. At the operating point it
is worse, not better (12 labelled pictures, so every row is 1–3 boxes):

| picture source | P / R / F1 |
|---|---|
| v2 (kept) | 0.67 / 0.17 / 0.27 |
| plain only | 0.33 / 0.08 / 0.13 |
| v2 ∪ plain | 0.50 / 0.25 / 0.33 |

v2 ∪ plain finds one more picture but adds two wrong ones; not worth a second YOLO pass.
More labelled pictures are needed before anything about pictures can be concluded.

## Rebuild check (10 demo slides, cloud with Noto CJK fonts + LibreOffice)

| setup | mean SSIM |
|---|---|
| plain YOLO, no objcls (old default) | 0.793 |
| v2 + objcls, no tidy | 0.792 |
| v2 + objcls + tidy + grid fix (new default) | 0.795 |

SSIM barely moves (it mostly sees the background), but `rebuild.check` runs end to end.
All thresholds were picked on the same 20 slides: a held-out set is still needed.
