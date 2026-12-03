# People

Who uses the output, what they receive, and how their feedback comes back. As of 2026-12-02.
Contact details are not kept in the repo; the email threads named here have them. Open
items per person are in
[OPEN_ISSUES.md](OPEN_ISSUES.md#waiting-on-people).

## Tibetan side

| Who | Role | Receives | Feedback loop |
|---|---|---|---|
| **Orna** | Tibetologist; leads the Tibetan scholar team's review; main reviewer of both channels | Pair deliverables (Word / xlsx, document order, zone and row files), the platform, one-off studies (bam po / śloka) | Marks rows in the Word files (colour scheme below) or sends notes by email / WhatsApp. Reports missed stock phrases, which go into `stock_phrase_prefixes.txt`. Her notes led to `row_recut.py`, the merged rows, the near-quote channel and the surface rule. |
| **Dorji** | Tibetan scholar; reviews with Orna | Same files as Orna | Co-reviewed D1127 ↔ D2644 (Oct 2026); marked 200 stock-phrase candidates (files marked "DW"). |
| **Jingyi** | Tibetan scholar | D829 ↔ D106 material | Made the 46-pair gold sheet (a Google Sheet she keeps), judged 40 regions, reviewed the D829 ↔ D106 rows line by line, and made the multi-witness comparative sheet. |
| **Dibhya** (Dibhya Prakash) | PhD student working with Orna; keeps the split texts | – | Keeps the "Kangyur txt split" / "Tengyur txt split" Drive folders, the source of the platform's split texts (`build_platform_corpus.py`, DATA.md §1). Corrections go into those folders only (agreed 2026-12-03). |
| **Tib team** | The scholars using the platform | The platform | Sent a 25-point platform review (2026-12-01): the matching points are ours, the UI points are the platform team's. |

**Colour scheme of the Word reviews** (Oct 2026); keep it when asking for new reviews, so
returned files can be scored the same way:

- Red highlight, or EE0000 shading: wrong. A whole red cell means the row is wrong.
- Yellow: a missed correspondence.
- Non-black font: the partner sits in a neighbouring row.

## Platform

| Who | Role | Receives |
|---|---|---|
| **Nimrod** | Builds the platform ("Parallels Version 1") | Corpus-run outputs as zips on Google Drive: ids and char offsets, no text, with a README per delivery. Agrees any format change first (open: the merged layer). |

## Sanskrit side

All four are on the email thread "UHH-RUNI Sanskrit". Each gets workbooks (xlsx) per text set:
a segmentation workbook and a parallels workbook with S / Q / T / N label columns. They
return labelled workbooks, which go into the scholar-labels register (see
[DATA.md](DATA.md#scholar-labels)).

| Who | Texts | Returned so far |
|---|---|---|
| **Harunaga Isaacson** | Jñānaśrīmitra × Ratnākaraśānti (4 texts). Reviewed the v4 segmentation over four rounds. | segmentation comments; parallels labels pending |
| **Shanshan Jia** | Grammar (Kāśikā, Mahābhāṣya, Nyāsa, Padamañjarī) and Abhidharma (AKBh, AKVy, Tattvārthā). Most interested in grammar × Abhidharma parallels. | 15 Abhidharma + 45 grammar labels |
| **Yadi Qu** | 8 Vajrayāna siddhi texts | 30 labels |
| **Kfir** | Copied on the thread | – |

## Other

- **IED (Intellectual Ecosystem Database)**: `derge_split_4digit_share/` was made in Aug 2026 so
  the corpus could be linked to IED numbers.
- **Server colleagues**: other people's jobs run on the same GPUs. See [SERVER.md](SERVER.md).
