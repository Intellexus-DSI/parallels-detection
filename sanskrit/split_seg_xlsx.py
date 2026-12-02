#!/usr/bin/env python
"""Split Segmentation_Grammar_Abhidharma_v4 into a grammar and an Abhidharma workbook
(the combined 18.7 MB file is too large to e-mail together with the parallels)."""
import os
import sys
from openpyxl import load_workbook

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data  # noqa: E402

D = data("skt_v4_rerun_2026-12-01/deliverables") + "/"
SRC = D + "Segmentation_Grammar_Abhidharma_v4_2026-12-01.xlsx"
G1, G2, AB = ("Segmentation_Grammar_1_KV_MBh_v4_2026-12-01.xlsx",
              "Segmentation_Grammar_2_Ny_PM_v4_2026-12-01.xlsx",
              "Segmentation_Abhidharma_v4_2026-12-01.xlsx")
# each file must stay under the 10 MB attachment limit, so the grammar texts are in two files
PARTS = {
    "abhidharma": (["Abhidharmakośabhāṣya", "Sphuṭārthā", "Tattvārthā ch. 1"], AB,
                   f"{G1} and {G2}",
                   "the Abhidharma texts (Abhidharmakośabhāṣya, Sphuṭārthā, Tattvārthā ch. 1)"),
    "grammar1": (["Kāśikāvṛtti", "Mahābhāṣya"], G1, f"{G2} and {AB}",
                 "the Kāśikāvṛtti and the Mahābhāṣya"),
    "grammar2": (["Nyāsa", "Padamañjarī"], G2, f"{G1} and {AB}",
                 "the Nyāsa and the Padamañjarī"),
}
part = sys.argv[1]
keep, out, other, desc = PARTS[part]
wb = load_workbook(SRC)
for ws in list(wb.worksheets):
    if ws.title in ("Rules", "Summary"):
        continue
    if not any(ws.title.endswith(" " + k) for k in keep):
        wb.remove(ws)
sm = wb["Summary"]
for r in range(sm.max_row, 1, -1):
    if sm.cell(r, 1).value not in keep:
        sm.delete_rows(r)
ru = wb["Rules"]
for r in range(1, ru.max_row + 1):
    if ru.cell(r, 1).value == "Texts":
        ru.cell(r, 2).value = (f"the seven e-texts sent by Shanshan Jia on 19 Oct.; this file has {desc}, "
                               f"the others are in {other}. The rules are the same for both.")
wb.save(D + out)
print(out, [ws.title for ws in wb.worksheets])
