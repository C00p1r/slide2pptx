# Rebuild check (2026-12-01)

Each slide image → `rebuild.run` → .pptx → rendered back with LibreOffice → SSIM against
the input (grey, 1 = identical). Made with `python -m rebuild.check`.

Caveat: rendered on Linux, where Microsoft JhengHei / Arial are replaced by WenQuanYi Zen Hei /
Liberation Sans. Those fonts are wider, so text lines run longer than in PowerPoint on
Windows; these numbers are a lower bound.

## Real NotebookLM slides (10, one per deck), YOLO R=0.5 boxes

| slide | SSIM |
|---|---|
| CFG_文法轉換與_CYK_演算法_03 | 0.801 |
| Camera_Models_and_Geometry_08 | 0.780 |
| Context-Free_Grammars_and_Parsing_Essentials_13 | 0.651 |
| NPDA_Complete_Guide_09 | 0.721 |
| OS_期末考總複習指南_01 | 0.657 |
| Taiwan_Travelogue_Deconstructed_08 | 0.890 |
| 律動與反叛_09 | 0.755 |
| 深度學習網絡設計大補帖_02 | 0.849 |
| 計算機視覺與深度學習考前衝刺筆記_01 | 0.802 |
| 賽博龐克心理學解構_06 | 0.791 |
| **mean** | **0.770** |

## Synthetic slides (6), ground-truth boxes

| slide | SSIM |
|---|---|
| 000000 | 0.963 |
| 000001 | 0.908 |
| 000002 | 0.914 |
| 000003 | 0.914 |
| 000004 | 0.758 |
| 000005 | 0.880 |
| **mean** | **0.890** |

## Font size and bold vs the generator's known values (40 synthetic slides, 627 OCR lines)

| | lines | size estimate / true (median) | within ±10 % | bold accuracy |
|---|---|---|---|---|
| Latin | 536 | 1.03 | 93 % | 94 % |
| Chinese | 91 | 1.01 | 97 % | 82 % |
