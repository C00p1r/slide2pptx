# RealSlide: a second, larger real test set (1,041 lecture slides)

`python -m boxseg.eval_realslide` on NerdyVisky/RealSlide (MIT; Maniyar et al. 2025, arXiv 2506.23605),
train + val, all 1,041 slides at 640x360. Class mapping: title -> title; text, enumeration, heading,
url, code, equation, captions, footer, slide number -> text; natural_image -> picture; logo -> icon.
Diagram / chart / table boxes are ignore regions (RealSlide boxes a whole diagram, we box its parts),
so `shape` cannot be scored here. All four models were trained on synthetic slides only.

| model | title (1021) | text (3074) | picture (22) | icon / logo (112) | mean |
|---|---|---|---|---|---|
| YOLO R=0.00 | **0.843** | **0.599** | 0.129 | 0.342 | 0.478 |
| YOLO R=0.50 | 0.842 | 0.517 | 0.272 | **0.386** | **0.504** |
| boxseg v4 | 0.604 | 0.149 | 0.349 | 0.042 | 0.286 |
| boxseg v5 | 0.593 | 0.118 | **0.492** | 0.218 | 0.355 |

Bootstrap over slides (150 resamples, 95% CI of the difference in mean AP):

| comparison | difference |
|---|---|
| v5 - v4 | +0.067 [+0.019, +0.124] |
| YOLO R=0.5 - v5 | +0.155 [+0.087, +0.220] |
| YOLO R=0.5 - YOLO R=0 | +0.021 [-0.023, +0.069] |

Reading:
- With 1,041 slides the comparisons separate: **v5 is better than v4** (the real icons help:
  icon 0.04 -> 0.22, picture 0.35 -> 0.49), which the 20-slide set could not show.
- **YOLO is clearly better overall**, mainly on text and titles. boxseg's text boxes are one per
  line (tuned to the NotebookLM labels), while RealSlide boxes whole paragraphs and bullet
  lists, so most boxseg text boxes fail IoU 0.5 here. boxseg is better on pictures (22 only).
- Caveat: RealSlide is university lecture slides, not NotebookLM; the 20 labelled NotebookLM
  slides stay the target-domain test set.
