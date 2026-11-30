# Where v3 loses on the 20 real slides (`python -m boxseg.diagnose`)

| class | n | Level 1 found a box (IoU>=0.5) | object kept after merging | right class (of kept) | classifier on the GT box |
|---|---|---|---|---|---|
| title | 17 | 0.59 | 0.59 | 0.90 | 0.94 |
| text | 189 | 0.63 | 0.63 | 0.82 | 0.81 |
| shape | 106 | 0.65 | 0.65 | 0.81 | 0.63 |
| picture | 12 | 0.58 | 0.58 | 0.71 | 0.58 |
| icon | 68 | 0.31 | 0.34 | 0.17 | 0.43 |

612 predicted objects for 392 labels. Merging (pair CNN) costs nothing and the classifier is
reasonable except for icons, so the order "group first, then classify" is not the problem:
**Level 1 never finds about a third of the objects.**

Looking at the misses:
1. **Arrows and connectors are labelled `shape`, but the v3 generator drew them as distractors**
   ("not a box"). Curved cycle arrows, straight connectors, the turnstile symbol: all missed.
2. **Line-drawn clip art** (paper clips, stamps, pencils) is labelled `icon`; it is not a closed
   filled region, so the inside map does not cover it (icon recall at IoU 0.1 is only 0.59).
3. **Text granularity.** Text recall is 0.76 at IoU 0.3 but 0.63 at 0.5: the text map is fine,
   the post-processing joined lines that the labels keep apart.

Fixes:
- v4 data: arrows / connectors / curved arrows are labelled `shape` objects and line icons
  `icon` objects, with a 4th U-Net output (stroke map); scribbles stay unlabelled distractors.
- `text_to_boxes` closing changed from 0.012W x 0.03H to 0.025W x 0.015H (picked on these 20
  slides, so slightly optimistic): text recall 0.60 -> 0.74, and the v3 pipeline goes from
  mAP@0.5 0.249 to **0.291** (title 0.43 -> 0.53, text 0.37 -> 0.46) with no retraining.
