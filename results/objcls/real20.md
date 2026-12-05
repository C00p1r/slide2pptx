# Proposals + CNN classifier on the 20 labelled NotebookLM slides

First run, on CPU: 700 synthetic slides (`slidegen.generate --n 700 --random-ratio 0.5 --seed 3`),
9,529 training crops, our small CNN (`--arch small`), 15 epochs. Synthetic val accuracy 0.98
(background 0.98, shape 0.99, picture 0.96, icon 1.00).

AP@0.5 / recall per class (`python -m detector.objcls eval`), YOLO = ratio-sweep R=0.5 last.pt:

| predictions | title | text | shape | picture | icon | mean AP50 |
|---|---|---|---|---|---|---|
| YOLO R=0.5 | 0.764 / 0.82 | 0.680 / 0.71 | 0.281 / 0.39 | 0.239 / 0.50 | 0.330 / 0.50 | 0.459 |
| YOLO title/text + proposals only (`--mode replace`) | 0.765 / 0.82 | 0.681 / 0.71 | 0.141 / 0.20 | 0.000 / 0.00 | 0.356 / 0.50 | 0.389 |
| **YOLO + proposal shapes and icons (`--mode union`, default)** | 0.765 / 0.82 | 0.681 / 0.71 | **0.331 / 0.47** | 0.240 / 0.50 | **0.496 / 0.71** | **0.503** |

- The proposals on their own are weaker than YOLO for shapes: the classifier still learned
  from synthetic crops only. Added to YOLO's boxes they find things YOLO misses:
  icon recall 0.50 -> 0.71, shape 0.39 -> 0.47.
- Proposal pictures are left out (`--classes shape,icon`): with them picture AP fell from
  0.24 to 0.12, and there are only 12 labelled pictures.
- Union mode, the class list and the 0.3 threshold were chosen on these 20 slides, so the
  gain is slightly optimistic. The Colab run (`notebooks/train_objcls.ipynb`, 5,000 slides,
  small CNN and ImageNet-pretrained ResNet-18) is the one to report.

## Colab run (2 x 2,500 pool slides, 20 epochs)

Synthetic val accuracy 0.995 for both models. Same 20 real slides (`--mode union` unless noted):

| predictions | shape | picture | icon | mean AP50 |
|---|---|---|---|---|
| YOLO R=0.5 | 0.281 / 0.39 | 0.239 / 0.50 | 0.330 / 0.50 | 0.459 |
| + small CNN (CPU, 700 slides) | 0.331 / 0.47 | 0.240 / 0.50 | 0.496 / 0.71 | 0.503 |
| + small CNN (Colab, 5,000 slides) | 0.343 / 0.44 | 0.240 / 0.50 | 0.432 / 0.68 | 0.492 |
| + ResNet-18 pretrained (Colab) | 0.341 / 0.48 | 0.240 / 0.50 | 0.432 / 0.66 | 0.492 |
| small CNN, proposals only (`replace`) | 0.151 / 0.17 | 0.000 / 0.00 | 0.273 / 0.40 | 0.374 |
| ResNet-18, proposals only (`replace`) | 0.168 / 0.21 | 0.000 / 0.00 | 0.300 / 0.40 | 0.383 |

7x more synthetic data and ImageNet pretraining do not help on real slides (0.492 vs 0.503,
within noise for 20 slides): the classifier is limited by how synthetic crops look, not by
data size or model size. The gain over YOLO (+0.03 to +0.04 mean AP50, icon +0.10 to +0.17)
holds for every model.
