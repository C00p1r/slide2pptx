# Trace log

A dated record of progress, problems we hit, and how we solved them.
Newest entries at the top. Format: **Done** / **Issues & fixes** / **Next**.

---

## 2026-12-06 (night) — Cleaner shapes, v2 + objcls as default, rebuild.check in the cloud

**Done**
- Wrong shape boxes analysed (`results/shape_fp.md`): a third are icons labelled as shape, the
  rest mostly low-confidence decorations; almost none sit inside text.
- `detector.objcls.tidy`: shape conf ≥ 0.5 and no shape on top of an icon / picture box. Shape
  precision 0.47 → 0.68, F1 0.53 → 0.61 at the rebuild's operating point.
- `drop_grid_cells`: proposals that repeat one size ≥ 8 times (table / grid cells) are dropped.
- `rebuild.run` and `demo.app` default to v2 YOLO + objcls + tidy.

**Issues & fixes**
- Picture boxes from the plain model (handoff item 4) were worse at the operating point
  (F1 0.13 vs 0.27); not adopted. Only 12 labelled pictures.
- `rebuild.check` needed CJK fonts: `apt-get install fonts-noto-cjk` in the container fixes it.

**Next**
- Held-out real test set; icon precision (0.36) is now the weakest object score.

---

## 2026-12-06 (evening) — Generator v2: arrows, connectors, frames in frames

**Done**
- On the 20 real slides, NotebookLM-style YOLO ∪ CV proposals still missed 49 of 106 shapes,
  mostly arrows, thin connectors and frames inside frames. The generator had almost none.
- `slidegen/nlm.py`: `arrow()` draws along any path (straight, elbow, bezier curve, elliptic
  arc), with filled / open / wide heads, double heads, dashes, dot-ended connectors, hand-drawn
  wobble and glow on dark themes; the box is the tight box of the drawn pixels.
  `block_arrow()` draws fat block arrows (filled or outline, notched tail).
- `slidegen/layout.py`, on nlm slides only (all labelled `shape`):
  - `t_cards`: arrows or connectors across wider gaps (45 %), coloured header bands (30 %),
    2–3 small boxes stacked inside each card (25 %), one frame around all cards (25 %);
  - `t_process`: arrows between ovals / rounded steps (60 %);
  - `t_random`: an `arrow` element kind;
  - new `flow` layout (30 % of nlm template slides): a row of boxes with arrows and an optional
    cycle arc back to the start, a cycle of boxes joined by arcs, hub-and-spoke, or a column of
    steps; sometimes framed.
- Old datasets still reproduce: with `--nlm-ratio 0` the labels are byte-identical to before.
- `notebooks/train_nlm2.ipynb`: same recipe as `train_nlm.ipynb` with new pools
  (`pool_nlm2_*`, seeds 12/13) into `runs/nlm2`, compared with plain and NotebookLM v1.
  Samples: `docs/img/nlm2_samples.jpg`.

**Result** (`results/nlm2_real.md`, 20 real slides): shape AP50 0.32 → 0.58 and recall
0.22 → 0.58 against v1; mAP50 over all classes 0.441 → 0.507, best so far. With the CV
proposals, shape recall 0.47 → 0.73 and mean AP50 0.503 → 0.543. Pictures got worse
(12 labels, 1–2 boxes).

## 2026-12-06 — NotebookLM-style generator (`--nlm-ratio`)

**Done**
- `slidegen/nlm.py`, used by `slidegen.generate --nlm-ratio R --asset-dir assets`: a share R of
  slides get grid / blueprint / paper-texture / dark "tech" backgrounds, line-art and flat
  icons (Phosphor, Tabler, Lucide, Twemoji from `assets/icons.npz`), hand-drawn frames, sticky
  notes, glowing cards and torn paper as `shape`, marker strokes behind titles (`shape`), small
  icons in front of text lines, and unlabelled watermark pictograms and ink dots. Assets are
  optional. `--nlm-ratio 0` (default) reproduces earlier datasets exactly.
  Samples: `docs/img/nlm_samples.png`.
- `notebooks/train_nlm.ipynb`: renders two pools (2 x 2,500, 60 % NotebookLM style) and trains the
  same yolo11n R = 0.5 model as the ratio sweep, so the real-slide change is the effect of the
  style alone.
- The 20 labelled real slides are now also on Drive (`data/real/yolo`), so Colab notebooks can
  evaluate on them (the objcls notebook printed nan because they were missing).

---

## 2026-12-05 — Why real-slide detection is weak; text grouping from OCR

**Done**
- Diagnosis (thread "Diagnose poor detection on real slides"): not too few steps (synthetic val
  mAP50-95 0.946 at epoch 20, 0.963 at 30), not missing preprocessing (YOLO letterboxes; train and
  test both 1280). The sim2real augmentation covers pixel-level differences, not content: synthetic
  icons are 80 % colour emoji, NotebookLM icons are line art and illustrations. Real recall is the
  loss (0.45): 27 icons, 41 shapes and 51 text blocks are never detected at conf 0.25.
- Text blocks now come from the OCR lines (`build_blocks(group_by="ocr")`, the new default):
  lines are grouped by spacing, alignment, size and colour; the detector only marks titles and
  pictures (picture/icon boxes hide text only at conf >= 0.6); without a detector title box the
  biggest block in the top 30 % becomes the title. `_merge_row` no longer joins pieces of
  different colour (neighbouring captions).
- `tools/eval_text_blocks.py`: block recall / precision / F1 on the 20 labelled slides
  (IoU >= 0.5 against the label boxes).

| text blocks (20 real slides, 206 title+text labels) | R | P | F1 | titles right |
|---|---|---|---|---|
| before: grouping by YOLO R=0.5 box | 0.714 | 0.758 | 0.735 | 12/17 |
| after: same, with alignment + colour rules | 0.743 | 0.757 | 0.750 | 12/17 |
| after: OCR grouping, no detector | 0.796 | 0.759 | 0.777 | 11/17 |
| after: OCR grouping + YOLO classes (default) | 0.777 | 0.780 | **0.779** | 13/17 |

For comparison, YOLO's own text boxes find 0.60 of text blocks and 0.71 of titles.
The rules were tuned on these same 20 slides, so the numbers are slightly optimistic.

- **Proposals + CNN classifier for shapes and icons** (`detector/proposals.py`,
  `detector/objcls.py`, `notebooks/train_objcls.ipynb`). Boxes come from plain image
  processing (colour distance to a median-blurred background with Otsu, plus Canny edges, OCR
  text masked out, contours); a small CNN trained on crops of synthetic slides labels each one
  background / shape / picture / icon. Proposals cover 0.62 of real icons and 0.54 of shapes
  (YOLO 0.34 / 0.25). Added to YOLO's boxes, on the 20 real slides: icon AP50 0.33 -> 0.50,
  shape 0.28 -> 0.33, mean AP50 0.459 -> 0.503 (`results/objcls/real20.md`; first CPU run on
  700 slides). `rebuild.run` and the demo take `--objcls weights.pt` to use it.

**Issues & fixes**
- Remaining misses: tilted lines (kept in the image by design), single glyphs inside diagrams
  (OCR drops lone characters below 0.9 confidence), icons inside the first line's ink box.

---

## 2026-12-02 — Rebuilder v3: Camera_08 / CFG_03 / NPDA_09 fixes

Cooper pointed at three v2 comparisons that still looked wrong.

**Done**
- Lines with several colours (CFG red/blue symbols) are split into coloured runs: the
  ink is clustered in Lab, each column gets a colour, characters map to columns by
  their advance in the chosen font.
- Font size taken from the p90 height of the glyph components, so subscripts and
  superscripts no longer make a line look bigger.
- Hollow decorations (hand-drawn red circles) are left in the background instead of
  being erased and counted as text; horizontal underline bars touching a word are
  removed with a morphological opening, so the "(" attached to Camera_08's underline
  survives and is not duplicated.
- Lines that would need strongly negative character spacing are shrunk instead.
- OCR text: ASCII `,:;?!` after Chinese become full-width; "((" / "))" collapsed.
- Real slides SSIM 0.792 → 0.796 (Camera 0.791, CFG 0.829, NPDA 0.752).

**Issues & fixes**
- Padding crops vertically broke NPDA's header boxes → horizontal padding only, by
  0.2·min(h, w) so vertical text is not hurt.

**Next**
- OCR flattens math subscripts into plain text; some short labels judged bold.

---

## 2026-12-02 — Rebuilder v2: font recognition, width fitting, icon cut-outs

Cooper's review of the first .pptx: (1) every text used the same font, (2) some text did
not fit its original box, (3) icons were cut as rectangles, taking background with them.

**Done**
- **Font recognition** (`rebuild/fonts.py`). Candidates are fonts PowerPoint on Windows
  has (Microsoft JhengHei, PMingLiU, DFKai-SB, Arial, Calibri, Segoe UI, Times New Roman,
  Georgia, Comic Sans MS, Consolas), regular and bold. Each block's longest lines are
  rendered in every candidate, scaled to the measured ink box and scored on mask overlap,
  width/height ratio and ink density. On Windows the real font files are used, on Linux
  metric-compatible stand-ins. On 40 synthetic slides with known fonts: family exact
  100 % (Latin) / 84 % (Chinese), sans vs serif 93 % / 91 %, bold 97 % / 100 %.
- **Width fitting and placement.** With the font known, each line is measured in that
  font; character spacing makes it as long as on the slide, and the first baseline is
  placed where the slide's is.
- **Icon / picture cut-outs.** The element is separated from its box (colour distance
  when the surroundings are flat, GrabCut when textured), saved as a transparent PNG, and
  only its own pixels are painted out of the background.
- Result: SSIM on the 10 real slides 0.770 → 0.792, on synthetic slides 0.889 → 0.926
  (`results/rebuild_check.md`).

**Issues & fixes**
- *Noisy matches on real slides* (Consolas, DFKai-SB on plain sans titles). **Fix:** a
  small prior against rare styles, one main family per slide that a block must beat
  clearly to differ, and no matching on tiny text (< 14 px).
- *Squeezed lines* when OCR dropped a space or punctuation. **Fix:** spacing may shrink
  at most 0.06 em per character.

---

## 2026-12-01 — End to end: slide image → editable .pptx

**Done**
- **`rebuild/`**, the back end. Takes any detector's boxes (`--weights` for a YOLO .pt,
  `--dets` for JSON in the `detector.predict` format, e.g. the two-stage model) and
  writes an editable .pptx: inpainted background, native flat shapes, cropped pictures
  and icons, and real text boxes with size, colour, bold, alignment and line spacing.
  Input can be images or a NotebookLM .pptx export directly.
- **`demo/app.py`**: Gradio page, upload slides, download the .pptx, see the boxes.
- **`rebuild/check.py`**: renders the result with LibreOffice and scores SSIM against the
  input. With the YOLO R=0.5 model on 10 real slides (one per deck): mean SSIM 0.77;
  synthetic slides with true boxes: 0.89 (`results/rebuild_check.md`).
- Font size and bold estimators checked against the generator's known values on 40
  synthetic slides: size within ±10 % on 93 % (Latin) / 97 % (Chinese) of lines; bold
  94 % / 82 %.

**Issues & fixes**
- *OCR turned Traditional Chinese into Simplified* ("例题示二", "读什就塞什麾入") with
  the RapidOCR default (PP-OCRv4). **Fix:** PP-OCRv5, which reads Traditional,
  Simplified and English in one model; the same line now reads "讀什麼就塞什麼入".
- *Detector boxes are loose, doubled, or missing on real slides.* **Fix:** boxes only
  decide the class and which text belongs to a picture; text-box geometry comes from
  the OCR lines, and lines no box covers are kept as text.
- *Huge wrong font sizes.* Measuring ink height picked up frame lines, the next line's
  ascenders and i-dots. **Fix:** drop blobs that touch the crop edge or sit wholly
  outside the line's main band (they are still painted out), clamp to the OCR box
  height, and cap multi-line blocks by their line pitch.
- *Tilted text (stamps, collages) and vertical Chinese titles came out as giant
  horizontal text.* **Fix:** tilted lines (> 3°) stay in the image; vertical lines are
  rebuilt one character per line.
- *Native shapes looked wrong on real slides* (chevrons turned into rectangles, a slice of
  a gradient bar became a flat red box). **Fix:** only boxes that are one flat colour,
  fully filled, and end where the object ends become native shapes; the rest stay in
  the background picture. On real NotebookLM slides that means almost none.

**Next**
- Plug in the newest detector weights (YOLO or two-stage) and rerun `rebuild.check`.
- Optional: font-attribute CNN to replace the hand-tuned bold rule for Chinese.

---

## 2026-11-26 (night) — Labelling rules settled, few-shot experiment started

**Done**
- **Labelling workflow.** Started with CVAT (pre-labels as a zip), but uploading,
  exporting and the class setup took too long. Replaced it with `tools/labeler.py`:
  a local page (Python standard library only) that opens each slide with the
  R=0.5 model's boxes already drawn. Fixing a slide takes key presses (`1`-`5` class,
  `Del`, `D` save + next) instead of drawing every box. 20 slides, 392 boxes took
  Cooper about 1.5 h (21:05-22:30), including settling the rules below.
- **Choosing which slides to label.** `--sample 20` takes slides round-robin over the 19
  decks with a fixed seed, so the test set covers every deck and is reproducible.
- **Ranking models without labels.** Before any labels existed, `detector/compare_preds.py`
  ran all 5 models on the 237 slides and measured how well they agree with each other
  (F1 0.44-0.63) plus side-by-side images. The low agreement was the first sign of a
  large sim-to-real gap, and the reason to hand-label at all.
- **Labelling rules decided while labelling** (full text in `docs/labelling.md`):
  1. Text first: every text block must be right, since it becomes editable text.
  2. One test for `shape`: a basic outline (rectangle, circle, bar, line, arrow) filled
     mostly in one flat colour. Glow, transparency, shadows, torn edges and sketchy
     hand-drawn outlines still count (neon rings, sticky notes, highlighter strokes,
     hand-drawn frames). Text on top does not change the class.
  3. Hatching, shading or several colours inside fail that test: small -> `icon`
     (paper clip, brush-stroke arrow, lightbulb), large -> `picture` (photo, record
     illustration). Nothing inside a picture is boxed, including words printed on it.
  4. No box for backdrops and textures (grunge wall, open book behind notes, grid
     paper, circuit pattern) or for regions too layered to rebuild.
  5. Anything you can type is `text`, even large or stylised (`A → aV*`, `⊢`).
- **Cooper chose few-shot over generator changes** to close the gap.
  `detector/fewshot.py` splits the 20 slides into 2 folds **by deck**. Each fold
  fine-tunes the R=0.5 model on the other ~10 slides and tests on its own. It compares
  `base` (no fine-tune), `real` (real slides only) and `mix` (real + an equal number of
  synthetic slides, against forgetting) on the same held-out slides. Settings: backbone
  frozen, AdamW lr 5e-4, 20 epochs, real slides repeated to ~40 per epoch.
  First number: fold 0 base = mAP@0.5 0.516 / mAP@0.5:0.95 0.421. Run in progress.

**Issues & fixes**
- *Hand-drawn frames were first labelled `icon`.* `icon` in the synthetic data means
  small square pictograms, so the mismatch would count as detector error. **Fix:**
  rule 2 above. A check lists icons wider than 10% of the slide: 28 found, 3 clearly
  wrong (Edgerunners_05, OS_12), sent back for fixing.
- *An earlier rule ("a drawn diagram is one picture") hid the diagram's text*,
  against text-first. **Fix:** diagrams made of basic shapes are labelled part by part;
  only painted illustrations are one `picture`.
- *Colab Pro has no background execution.* The runtime survived Chrome sleeping, but
  the page lost its connection, and reloading it discarded unsaved outputs. Later,
  reconnecting found no free T4 ("no backend with GPU available"). **Fix:** run long
  jobs from the Colab terminal so they don't depend on the page. Smaller jobs
  (evaluation, few-shot) run on Cooper's laptop.
- *The laptop had the slides but not the repo.* **Fix:** cloned it next to the decks,
  rebuilt the 237 images with `tools/extract_slides.py` (same names as on Colab), and
  copied predictions and weights from Google Drive for desktop (`G:\我的雲端硬碟`).
  Packages go in a `.venv` in the clone, so the global Python stays unchanged.
- *The laptop venv has CPU-only torch* (about 45 s per epoch for 10 slides at 1280).
  It has an RTX 3050 4 GB, so installing CUDA torch would speed up later runs.

**Next**
- Finish the few-shot run and report base vs real vs mix.
- Fix the 3 oversized icon labels and re-run the real-slide evaluation.
- Label more slides from unseen decks if the few-shot gain is promising, since ~10
  test slides per fold is noisy.

---

## 2026-11-26 — First real-slide mAP (20 hand-labelled NotebookLM slides)

**Done**
- Cooper labelled 20 slides spread over the 19 decks with `tools/labeler.py`
  (392 boxes: title 17, text 189, shape 106, picture 12, icon 68).
- Evaluated the 5 ratio-sweep models (last.pt, 1280 px) on them, on CPU on Cooper's PC.

| R | real mAP@0.5 | real mAP@0.5:0.95 | text mAP@0.5:0.95 | shape | icon |
|---|---|---|---|---|---|
| 0.00 | 0.251 | 0.160 | 0.276 | 0.077 | 0.079 |
| 0.20 | 0.286 | 0.199 | 0.370 | 0.114 | 0.103 |
| 0.50 | **0.454** | **0.317** | **0.496** | **0.212** | **0.278** |
| 0.80 | 0.259 | 0.170 | 0.317 | 0.099 | 0.150 |
| 1.00 | 0.227 | 0.144 | 0.249 | 0.050 | 0.184 |

- R=0.5 is best on every class. Synthetic scores are ~0.95+, so the sim-to-real gap is large.
- Main loss is **recall**: text R=0.62 at best, shape 0.07-0.23. Precision is 0.5-0.8.

**Issues & fixes**
- 28 icon boxes are wider than 10% of the slide. At least 3 (Edgerunners_05, OS_12) look
  like picture/shape. To review, then re-run the evaluation.
- Only 12 pictures in the set, so picture numbers are noise.

**Next**
- Make synthetic slides look more like NotebookLM: hand-drawn and glowing shapes, sticky
  notes, highlighter strokes, dark textured backgrounds, illustrated objects.
- Retrain at R=0.5 and compare on these 20 slides.

---

## 2026-11-26 — Sweep trained on Colab, real slides checked, labelling tool

**Done**
- Ran the full ratio sweep on Colab (yolo11n, 1280 px, 30 epochs, 2,500 slides per pool).
  mAP@0.5:0.95 template / random: R=0 0.960 / 0.756, R=0.2 0.960 / 0.962,
  R=0.5 0.955 / 0.970, R=0.8 0.952 / 0.975, R=1 0.701 / 0.975.
- Ran all 5 models on 237 unlabelled NotebookLM slides (19 decks).
  `detector/compare_preds.py` reports boxes per slide, confidence and how much the
  models agree with each other, plus side-by-side images.
- `tools/labeler.py`: a local box editor that starts from predictions and writes YOLO txt
  for `real_labels.py build`. It replaces CVAT as the default in `docs/labelling.md`.
- Labelling rules for NotebookLM slides: a drawn diagram is one `picture`; a region too
  complex to rebuild gets no box (background); text blocks matter most.

**Issues & fixes**
- *Real slides look very different from synthetic ones*: only 7-11 boxes per slide, and
  the models agree on just 44-63% of boxes (F1), while all score above 0.95 mAP on synthetic data.
  Small text inside drawn diagrams is mostly missed. **Fix:** hand-label 20 slides for a
  real mAP. The diagram rule above settles what counts as a box.
- *Ultralytics nested relative run paths* (`runs/detect/runs/...`). **Fix:** absolute `project` paths.

**Next**
- Label 20 slides, build `data/real/yolo`, evaluate all 5 models on real slides.

---

## 2026-11-19 — Random-ratio experiment set up

**Done**
- Plan in `docs/experiments.md`: train the same model with R ∈ {0, 0.2, 0.5, 0.8, 1}
  share of random-layout slides and test on template, random and real slides.
- `detector/mix.py` builds every R from two generated pools (templates only, random
  only), so all sets have the same size and only the mix changes.
- `detector/sweep.py` writes the results table and the mAP-vs-R plot.
- Notebook section E1–E6 (+ Phase 2) replaces the earlier three-set cells. It skips
  finished runs and resumes interrupted ones, so it survives Colab disconnects.
- Tested the whole section here on tiny pools (60 slides, 1 epoch, CPU): mixing,
  training, skip-on-rerun, evaluation, table and plot all work.

**Issues & fixes**
- *`--random-ratio` flips a coin per slide*, so a generated set is only roughly R and
  each R would need its own render. **Fix:** mix two pools by file list (exact R, one
  render pass).
- *Pools with the same seed share themes slide by slide* (theme is drawn first from the
  per-slide seed). **Fix:** seed 0 for templates, seed 1 for random.
- *Early stopping and best.pt use each set's own synthetic val*, which differs by R.
  **Fix:** `--patience 0` and evaluate `last.pt`.

**Next**
- Generate pools and run the sweep on Colab; add real results once labels exist.

---

## 2026-11-18 (afternoon) — More icons, random-layout option

**Done**
- New `iconlist` layout (rows of icon + heading + text, common in AI decks).
- Icons added to stats (50% of slides), process steps (40%, replacing the
  number) and bullet slides (decorative icon in free space); cards now have
  icons 85% of the time instead of 60%.

- `--random-ratio R`: a share R of slides use a new `random` layout that scatters
  every element type at random positions without overlaps (domain
  randomisation). Default 0, which reproduces earlier datasets exactly.
  Planned experiment: train on templates only vs random only vs 80/20 mix and
  compare scores on the real NotebookLM slides. Samples:
  `docs/img/random_layout_samples.png`.

**Issues & fixes**
- *Too few icons to measure icon accuracy* (reported by the YOLO thread): in 300
  slides icons were 81 of 2201 boxes (3.7%), only 6 in the test split.
  **Fix:** the changes above. Same 300-slide check now gives 329 of 2633 boxes
  (12.5%), 30 in the test split.
- *Big numbers like "$157M" split across two lines.* The text-fit check only
  counted wrapped lines, so a single word wider than its box "fit", and
  PowerPoint then broke it mid-word. **Fix:** a line wider than the box now
  counts as not fitting, so the font shrinks or the text is dropped.

---

## 2026-11-18 — Element detector (YOLO): training and evaluation code

**Done**
- `detector/`: `train.py` (slide-tuned YOLO training), `augment.py` (sim-to-real
  augmentation), `evaluate.py` (per-class mAP@0.5 and mAP@0.5:0.95 table as .md/.json),
  `predict.py` (drawn previews + JSON boxes for the later pipeline steps).
- `notebooks/train_yolo.ipynb`: Colab T4 training, resume, synthetic and real evaluation,
  and the no-augmentation ablation.
- Real test set labelling: `docs/labelling.md` (rules that match the generator, CVAT
  workflow) and `tools/real_labels.py` (pre-labels from the detector, then builds
  `data/real/yolo/` from the CVAT export).
- Smoke test on CPU: 300 synthetic slides, yolo11n, imgsz 640, 3 epochs →
  mAP@0.5 0.83 / mAP@0.5:0.95 0.64 on the 30-slide test split. This only shows the
  pipeline works end to end; real numbers come from the Colab run.
- `detector/compare.py` and a notebook section for the training-set experiment:
  templates only vs random layouts only (`--random-ratio 1`) vs 80/20 mix (`0.2`),
  same size and settings, compared on the real slides in one table.
- Round-trip test of the labelling tool: synthetic labels exported with a shuffled
  class order and rebuilt are byte-identical to the originals.

**Issues & fixes**
- *data.yaml has an absolute path*, so it breaks when the dataset moves to Drive or
  `/content`. **Fix:** train/evaluate write `data.local.yaml` next to it with the
  current folder, and check the class names match.
- *Runs saved to `runs/detect/runs/detect/...`*: Ultralytics prefixes a relative
  `project` with its own runs folder. **Fix:** pass an absolute path.
- *Flips and rotation make no sense for slides* (text has a direction, layout is upright).
  **Fix:** fliplr/degrees/shear off, mosaic 0.2 and closed for the last 15 epochs,
  stronger hue/saturation jitter for varied themes.
- *Synthetic renders are too clean* compared with NotebookLM images (upscaled,
  JPEG). **Fix:** extra Albumentations: JPEG quality 35–95, downscale, blur, noise,
  brightness/contrast. `--no-sim2real` turns it off for the ablation.
- *Labelling tools order classes differently.* **Fix:** `real_labels.py build` remaps
  class ids by name and stops on unknown names.
- *Icons are rare*: 81 of 2201 boxes (3.7%) in a 300-slide sample, so icon AP will be
  noisy. Flagged to the generator side.
- *Colab RAM*: `--cache ram` for 5k slides at 1280 needs ~11 GB, more than free
  Colab has. **Fix:** not cached; dataset is copied from Drive to local disk instead.

**Next**
- Generate 5k slides, train yolo11s at 1280 on Colab T4, report synthetic test mAP.
- Label the 30–50 NotebookLM slides in CVAT, report real mAP, then run the ablation.

---

## 2026-11-18 — Topic chosen, synthetic slide generator v1

**Done**
- Chose the project after comparing several ideas (sports ball tracking, video
  style transfer, virtual try-on, soccer analytics). Picked slide image → editable
  PPTX: original, unlimited free labelled data, fits free Colab + RTX 3050.
- Wrote `PLAN.md` (4-week plan, due 2026-12-15).
- Built `slidegen/`, the synthetic slide generator:
  - 8 layout templates: title, bullets, text + picture, cards, hero, gallery,
    stats, process.
  - Random themes (light/dark, accent colours, fonts), English and Traditional
    Chinese text, emoji icons, procedural pictures and matplotlib charts.
  - Renders with LibreOffice → PDF → PNG at 1280×720.
  - Outputs YOLO labels, full JSON metadata (text, font, size, colour, lines),
    per-pixel instance masks, and a text-free "clean" version of every slide.
- Tested on 48 slides: labels line up with rendered elements (see
  `docs/img/synthetic_samples.png`). Speed ≈ 1.1 slides/s with 2 workers.

**Issues & fixes**
- *Tight text boxes.* The box we place a text frame in is bigger than the text
  LibreOffice actually draws, so frame boxes would be loose labels. **Fix:** render
  a third "id-map" deck where every element is a flat unique colour on black,
  rendered with anti-aliasing off, so every pixel maps exactly to one element.
  Tight boxes, text-line boxes, and segmentation masks all come from it.
- *Wrong backgrounds on some slides (dark background behind dark text).* Picture
  files were named using Python's `id()` of a builder object; after an object was
  freed, the next slide could reuse the same id and overwrite the earlier slide's
  images. **Fix:** name asset files with `uuid4`.
- *Rounded cards looked unnatural* (python-pptx default corner radius is huge).
  **Fix:** random radius between 3% and 15%.
- *Cards much taller than their text.* **Fix:** in single-row card layouts,
  shrink all cards to the tallest content 60% of the time.

- *NotebookLM only exports PDF or PPTX.* The PPTX holds each slide as one
  full-size picture. **Fix:** `tools/extract_slides.py` pulls those pictures out at
  original resolution and starts a tagging CSV.

**Next**
- Push the repo and run the Colab setup notebook end to end.
- Generate ~5k slides to Google Drive.
- Collect 30–50 NotebookLM slides for the real test set.
