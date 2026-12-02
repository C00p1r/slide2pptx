# Rebuild check

Each slide image → `rebuild.run` → .pptx → rendered back with LibreOffice → SSIM against
the input (grey, 1 = identical). Made with `python -m rebuild.check`.

- **v1** (2026-12-01): one default font (Arial / Microsoft JhengHei), size from ink height,
  pictures and icons cut as rectangles.
- **v2** (2026-12-02): font family and weight matched per text block (`rebuild/fonts.py`),
  each line's width fitted with character spacing and its baseline placed, pictures and
  icons cut out along their outline (transparent PNG) with only that outline painted
  out of the background.
- **v3** (2026-12-02): multi-colour lines written as coloured runs, sub/superscripts no
  longer inflate the size, underline bars and decorations (circles) next to text kept
  out of the text mask, long lines shrunk instead of squeezed, full-width punctuation
  after Chinese, duplicated OCR brackets removed. Synthetic mean 0.921 (v2 0.926).
- **v4** (2026-12-02): runs tagged `zh-TW` so renderers draw Traditional glyph forms
  (centred `：，`); stray Simplified characters from OCR converted with OpenCC.

Rendered on Linux with stand-in fonts (Noto Sans/Serif CJK TC, Liberation, Carlito, Comic
Neue; see `rebuild/fonts.py`), so these numbers are a lower bound for PowerPoint on Windows.

## Real NotebookLM slides (10, one per deck), YOLO R=0.5 boxes

| slide | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| CFG_文法轉換與_CYK_演算法_03 | 0.801 | 0.815 | 0.829 | 0.830 |
| Camera_Models_and_Geometry_08 | 0.780 | 0.792 | 0.791 | 0.792 |
| Context-Free_Grammars_and_Parsing_Essentials_13 | 0.651 | 0.662 | 0.679 | 0.678 |
| NPDA_Complete_Guide_09 | 0.721 | 0.743 | 0.752 | 0.754 |
| OS_期末考總複習指南_01 | 0.657 | 0.663 | 0.663 | 0.663 |
| Taiwan_Travelogue_Deconstructed_08 | 0.890 | 0.941 | 0.937 | 0.940 |
| 律動與反叛_09 | 0.755 | 0.769 | 0.774 | 0.774 |
| 深度學習網絡設計大補帖_02 | 0.849 | 0.873 | 0.872 | 0.872 |
| 計算機視覺與深度學習考前衝刺筆記_01 | 0.802 | 0.827 | 0.832 | 0.833 |
| 賽博龐克心理學解構_06 | 0.791 | 0.831 | 0.833 | 0.834 |
| **mean** | **0.770** | **0.792** | **0.796** | **0.797** |

## Synthetic slides (6), ground-truth boxes

| slide | v1 | v2 |
|---|---|---|
| 000000 | 0.963 | 0.978 |
| 000001 | 0.908 | 0.942 |
| 000002 | 0.914 | 0.925 |
| 000003 | 0.914 | 0.951 |
| 000004 | 0.758 | 0.835 |
| 000005 | 0.880 | 0.925 |
| **mean** | **0.889** | **0.926** |

## Font size, family and weight vs the generator's known values

Font size (40 synthetic slides, 627 OCR lines): estimate / true median 1.03 (Latin), 1.01
(Chinese); within ±10 % on 93 % / 97 % of lines.

Font family and weight (40 more synthetic slides with Noto CJK fonts installed, 236 text
blocks). "Exact" counts blocks whose true font has a stand-in in the font set
(Liberation Sans → Arial, Carlito → Calibri, Liberation Serif → Times New Roman,
Noto Sans CJK TC → Microsoft JhengHei, Noto Serif CJK TC → PMingLiU):

| | blocks | sans vs serif | exact family | bold |
|---|---|---|---|---|
| Latin | 167 | 93 % | 100 % (30) | 97 % |
| Chinese | 69 | 91 % | 84 % (37) | 100 % |
