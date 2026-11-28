# boxseg v3 (group first, then classify): Colab run 2026-11-28

Pipeline: U-Net (inside/edge/text) -> 3-way pair CNN (unrelated / same object / same group)
-> merge objects -> context classifier CNN (title/text/shape/picture/icon).
Trained on synthetic data only: seg_v3 3000 steps (init from v2 seg.pt), group_v3 4000, cls 4000.
Final losses: group 0.128, cls 0.090.

### boxseg pipeline on 300 synthetic scenes, 512x288

| class | instances | AP@0.5 |
|---|---|---|
| title | 209 | 0.704 |
| text | 2154 | 0.396 |
| shape | 2520 | 0.869 |
| picture | 98 | 0.879 |
| icon | 111 | 0.483 |
| **all** | 5092 | **0.666** |

### boxseg pipeline on /mnt/user-data/uploads/pptx2slide/slide2pptx/data/real/yolo (real), 768x432

| class | instances | AP@0.5 |
|---|---|---|
| title | 17 | 0.427 |
| text | 189 | 0.365 |
| shape | 106 | 0.356 |
| picture | 12 | 0.088 |
| icon | 68 | 0.010 |
| **all** | 392 | **0.249** |

## Comparison with YOLO on the same 20 real slides (mAP@0.5)

| model | training data | real mAP@0.5 |
|---|---|---|
| YOLO, R=0.00 | synthetic only | 0.251 |
| **boxseg v3** | synthetic only | **0.249** |
| YOLO, R=0.50 (best) | synthetic + real | 0.454 |

With the same kind of training data the two-level CNN pipeline is level with YOLO.
Weak points on real slides: icons (AP 0.01) and pictures (0.09); text blocks are
split or merged differently from the labels (0.37).
