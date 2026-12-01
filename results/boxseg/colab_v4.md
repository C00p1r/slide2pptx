# boxseg v4 (arrows and line icons as labelled objects): Colab run 2026-11-30

Every stage continued from its v3 weights: seg_v4 2500 steps (U-Net head grows a 4th "stroke"
channel), group_v4 3000, cls_v4 3000. Real-slide numbers computed on CPU from the 20 labelled
slides (768x432), with the tuned text post-processing.

### boxseg pipeline on 300 synthetic scenes, 512x288

| class | instances | AP@0.5 |
|---|---|---|
| title | 215 | 0.601 |
| text | 2298 | 0.351 |
| shape | 3231 | 0.746 |
| picture | 111 | 0.900 |
| icon | 269 | 0.468 |
| **all** | 6124 | **0.613** |

(Synthetic scenes now contain arrows and line icons, so this is a harder test than v3's 0.666.)

### boxseg pipeline on /mnt/user-data/uploads/pptx2slide/slide2pptx/data/real/yolo (real), 768x432

| class | instances | AP@0.5 |
|---|---|---|
| title | 17 | 0.562 |
| text | 189 | 0.465 |
| shape | 106 | 0.369 |
| picture | 12 | 0.104 |
| icon | 68 | 0.082 |
| **all** | 392 | **0.316** |

## Stage by stage on the real slides (`python -m boxseg.diagnose`)

| class | n | Level 1 box (regions + text) | object kept (incl. strokes) | right class (of kept) | classifier on GT box |
|---|---|---|---|---|---|
| title | 17 | 0.71 | 0.71 | 0.92 | 0.94 |
| text | 189 | 0.76 | 0.78 | 0.78 | 0.79 |
| shape | 106 | 0.65 | 0.78 | 0.82 | 0.75 |
| picture | 12 | 0.67 | 0.67 | 0.25 | 0.42 |
| icon | 68 | 0.35 | 0.65 | 0.57 | 0.56 |

Recall went up a lot (shape kept 0.65 -> 0.78, icon 0.34 -> 0.65), but predictions went from
612 to 1056 for 392 labels. The stroke map finds the arrows well (cycle arrows, connectors)
but also fires on paper texture, push pins and parts of illustrations: 486 stroke boxes,
only ~40 match a label. Dropping stroke/region boxes under 20 px gives mAP 0.331 (picked on
the same 20 slides, so optimistic).

## Progress on the real slides (mAP@0.5)

| model | real data in training | real mAP@0.5 |
|---|---|---|
| YOLO R=0.00 | no | 0.251 |
| boxseg v3 | no | 0.249 |
| boxseg v3 + text post-processing | no (2 params tuned on the 20) | 0.291 |
| **boxseg v4** | no (same) | **0.316** |
| YOLO R=0.50 (best) | yes | 0.454 |
