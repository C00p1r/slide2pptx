# NotebookLM-style generator v2 (arrows, connectors, frames in frames) on the 20 real slides

All three YOLO models: yolo11n, 1280, 30 epochs, R = 0.5. Only the training slides differ.
ultralytics `detector.evaluate`, mAP@0.5:

| run | all | title | text | shape | picture | icon |
|---|---|---|---|---|---|---|
| plain (`runs/ratio/r0.50`) | 0.454 | 0.779 | 0.641 | 0.298 | 0.225 | 0.327 |
| NotebookLM v1 (`runs/nlm/r0.50`) | 0.441 | 0.743 | 0.641 | 0.316 | 0.196 | 0.307 |
| NotebookLM v2 (`runs/nlm2/r0.50`) | **0.507** | 0.802 | 0.685 | **0.579** | 0.156 | 0.314 |

Recall / precision per class:

| run | title | text | shape | picture | icon |
|---|---|---|---|---|---|
| plain | 0.76 / 0.69 | 0.62 / 0.73 | 0.23 / 0.70 | 0.25 / 0.36 | 0.37 / 0.48 |
| v1 | 0.76 / 0.78 | 0.58 / 0.82 | 0.22 / 0.89 | 0.17 / 0.61 | 0.32 / 0.67 |
| v2 | 0.68 / 0.92 | 0.66 / 0.82 | **0.58** / 0.48 | 0.15 / 0.63 | 0.35 / 0.43 |

With CV proposals + small CNN (`objcls predict --mode union`, CPU700 weights), own VOC AP50 / recall:

| predictions | title | text | shape | picture | icon | mean |
|---|---|---|---|---|---|---|
| plain YOLO ∪ proposals (before) | 0.765 / 0.82 | 0.681 / 0.71 | 0.331 / 0.47 | 0.240 / 0.50 | 0.496 / 0.71 | 0.503 |
| v1 YOLO ∪ proposals | 0.755 / 0.82 | 0.657 / 0.71 | 0.391 / 0.47 | 0.252 / 0.50 | 0.418 / 0.63 | 0.495 |
| v2 YOLO alone | 0.812 / 0.82 | 0.692 / 0.75 | 0.566 / 0.70 | 0.189 / 0.25 | 0.286 / 0.46 | 0.509 |
| v2 YOLO ∪ proposals | 0.812 / 0.82 | 0.693 / 0.75 | **0.587 / 0.73** | 0.189 / 0.25 | 0.436 / 0.65 | **0.543** |

Shape recall goes from 0.47 to 0.73: the arrows and connectors the earlier models missed.
Pictures get worse (12 labels only, so 0.25 → 0.15 recall is 1–2 boxes).
