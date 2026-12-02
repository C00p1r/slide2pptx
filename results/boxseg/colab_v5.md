# boxseg v5 (real icons, photos, textures in the generator): Colab run 2026-12-01

Assets on Drive: icons.npz (Phosphor / Tabler / Lucide / Twemoji), 400 photos, 80 CC0 textures.
seg_v5 3500 steps from seg_v4 (final loss 0.747 vs v4 0.680 on harder data), group_v5 2000,
cls_v5 2500.

### boxseg pipeline on 300 synthetic scenes, 512x288

| class | instances | AP@0.5 |
|---|---|---|
| title | 215 | 0.615 |
| text | 2298 | 0.351 |
| shape | 3231 | 0.755 |
| picture | 111 | 0.889 |
| icon | 269 | 0.461 |
| **all** | 6124 | **0.614** |

(The synthetic test scenes are drawn without assets, so this is the v4 test, not the v5 data.)

### boxseg pipeline on /mnt/user-data/uploads/pptx2slide/slide2pptx/data/real/yolo (real), 768x432

| class | instances | AP@0.5 |
|---|---|---|
| title | 17 | 0.424 |
| text | 189 | 0.535 |
| shape | 106 | 0.338 |
| picture | 12 | 0.106 |
| icon | 68 | 0.050 |
| **all** | 392 | **0.290** |

## Stage by stage on the real slides

| class | n | Level 1 box | object kept | right class (of kept) | classifier on GT box |
|---|---|---|---|---|---|
| title | 17 | 0.59 | 0.59 | 0.90 | 0.94 |
| text | 189 | 0.77 | 0.80 | 0.82 | 0.78 |
| shape | 106 | 0.63 | 0.76 | 0.75 | 0.67 |
| picture | 12 | 0.33 | 0.33 | 0.75 | 0.50 |
| icon | 68 | 0.32 | 0.47 | 0.53 | 0.51 |

817 predicted objects (v4: 1056). Fewer false positives and better text, but icon and picture
recall fell (icon kept 0.65 -> 0.47, picture 0.67 -> 0.33).

## Is v5 different from v4? Not measurably

Bootstrap over the 20 slides (300 resamples): mAP(v5) - mAP(v4) = -0.020, 95% CI [-0.102, 0.048],
v5 better in 31% of resamples. With 17 titles and 12 pictures, one box moves a class AP by
several points; the test set is too small to rank versions that are this close.
