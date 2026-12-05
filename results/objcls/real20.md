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
