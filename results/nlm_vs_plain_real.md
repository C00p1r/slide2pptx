#### mAP@0.5

| run | all | title | text | shape | picture | icon |
|---|---|---|---|---|---|---|
| ratio_r0.50_real | 0.454 | 0.779 | 0.641 | 0.298 | 0.225 | 0.327 |
| nlm_r0.50_real | 0.441 | 0.743 | 0.641 | 0.316 | 0.196 | 0.307 |

#### mAP@0.5:0.95

| run | all | title | text | shape | picture | icon |
|---|---|---|---|---|---|---|
| ratio_r0.50_real | 0.317 | 0.528 | 0.496 | 0.212 | 0.068 | 0.278 |
| nlm_r0.50_real | 0.309 | 0.524 | 0.451 | 0.218 | 0.127 | 0.226 |

#### Per class P / R (ultralytics val, conf 0.001 curve, 20 real slides)

| | P | R |
|---|---|---|
| ratio_r0.50 (plain) | 0.593 | 0.447 |
| nlm_r0.50 (60 % NotebookLM style) | 0.752 | 0.412 |

#### With the rest of the pipeline (`detector.objcls eval`, AP50 / recall)

| predictions | shape | picture | icon | mean AP50 (5 classes) |
|---|---|---|---|---|
| plain YOLO | 0.281 / 0.39 | 0.239 / 0.50 | 0.330 / 0.50 | 0.459 |
| NotebookLM-style YOLO | 0.328 / 0.41 | 0.247 / 0.50 | 0.335 / 0.47 | 0.464 |
| plain YOLO + proposals (Colab small CNN) | 0.343 / 0.44 | 0.240 / 0.50 | 0.432 / 0.68 | 0.492 |
| NotebookLM-style YOLO + proposals (Colab small CNN) | 0.391 / 0.47 | 0.252 / 0.50 | 0.418 / 0.63 | 0.495 |

Text blocks (`tools/eval_text_blocks.py`, OCR grouping + detector classes): F1 0.779 -> 0.778,
titles right 13/17 -> 15/17.

**Reading:** a tie overall (differences under 0.02 are noise on 20 slides). The style makes the
detector more careful (precision 0.59 -> 0.75: fewer boxes on textures and decoration) but it
does not find more objects (recall 0.45 -> 0.41). Shapes and titles gain a little, icons and
text lose a little. What is still missed is not explained by background style alone.
