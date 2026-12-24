# Open issues

Known problems, open promises and ideas not yet tried, as of 2026-12-02 (Goody's handover).
Settled questions are in [DECISIONS.md](DECISIONS.md); people are in [PEOPLE.md](PEOPLE.md).

## Waiting on people

What was promised or sent and is still open. Check the status of each with the person
named before acting on it. The email drafts named here are in Goody's Gmail account; if they
were not sent or forwarded before Goody left, ask the person for the thread.

| What | With | State on 2026-12-02 |
|---|---|---|
| Reply to the Tibetan team's 25-point platform review (thread "Database - various") | Orna, Tib team | Goody answers the matching points (5, 7, 8, 9, 11, 22, 24, 25); the reply is a Gmail draft, not sent. It promises the four items in the next table. |
| Tib team's feedback on the semantic matches (17 Dec 2026, thread "Database - various") | Orna, Tib team, Nimrod | Added 2026-12-17. Built in `platform_flags_2026-12-17/` (README inside): stock-phrase / mantra flags on the semantic rows, re-flagged surface layer, rebuilt merged layer. **Not delivered: the decision on 17 Dec was to answer the email only, so these files wait for the next data update. The reply is a Gmail draft.** Open with the team: a default "strong passages only" filter (`zone_tier` A) instead of a 75% minimum, and the 200 stock-phrase candidates to mark. |
| Precise alignment, and long surface matches that were not marked (24 Dec 2026, same thread) | Orna, Nimrod | Added 2026-12-24. Built in `platform_align_2026-12-24/` (README inside); it includes and replaces `platform_flags_2026-12-17/`. **Not delivered.** Orna's own example of the unmarked chunk still has to be checked in it. |
| Platform delivery of 2026-12-02 (new semantic layer, re-flagged surface layer, merged layer) | Nimrod | Uploaded to Drive and shared. The covering email is a draft. **Nimrod has to agree on the merged-layer format** before it goes on the platform. |
| Sanskrit v4 segmentation + parallels workbooks (thread "UHH-RUNI Sanskrit") | Harunaga, Shanshan, Yadi, Kfir | One email with 7 attachments plus 2 Drive links, drafted 2026-12-01, not sent (the tools cap each attachment at 10 MB). |
| J × R parallels labels | Harunaga | Workbook sent 2026-11-30; no labels back yet. |
| Bam po / śloka study follow-up | Orna | Study sent 2026-11-12. Orna will send questions after the team's weekly meeting. Open question in the study: did the cataloguers count Tibetan syllables or copy Indian figures? |
| Pad dkar commentary vs Kangyur / Tengyur / NyGB | Orna (for a student of Dorji) | Deliverables ready in `kunjing_pad_dkar_2026-11-02/deliverables`; not sent. |
| D1184 ↔ D1190 rows rebuilt with merged rows (2026-11-02) | Orna | Built; not sent. |

### Promised to the platform team (not built)

1. **Identity-% surface score** and syllable lengths for surface matches. The score now is
   Smith–Waterman over syllables (+1 match, −1.2 mismatch), so it grows with length.
2. **Root-text exclusion flag**: mark matches between a commentary and its own root text.
   This needs a commentary → root list, which does not exist yet.
3. **Re-run one corrected text against the corpus.** There is no turnkey path:
   `run_corpus.sh FILES=` runs a subset all-vs-all, not one-vs-all.
   `scripts/tools/query_vs_corpus_detect.py` is the closest starting point. Its last use was
   `kunjing_pad_dkar_2026-11-02`, whose scripts are templates.
4. Jingyi's examples for point 25 (bad semantic ranking).

## Known problems

### Corpus

- **Split-text corrections pending (Dec 2026).** Dibhya is correcting the "Kangyur/Tengyur txt
  split" Drive folders: D505a (a short mantra at 286a6–7, still inside D505) has no part file, and
  Orna saw a stray `??` after D4419b (the 2026-10-05 copy is clean). None of this is in the corpus
  run. When the team says they are done: rebuild with `build_platform_corpus.py` (DATA.md §1), then
  re-run sequence matching and the corpus.
- **Results computed before 2026-07-30 are incomplete for about 90 texts.** The volume → text
  split dropped continuation volumes. It also glued the catalogue volumes onto D845 and D4464, and
  hid unmarked texts (D2306–D2312 and 15 others) inside their neighbours. This
  affects the old Kangyur–Tengyur all-vs-all CSV and the score ≥ 30 subset loaded into
  ArangoDB (`intellexus-presentation`). Neither has been re-run.
- **D8 (Prajñāpāramitā): ~11% of segments have no char offsets.** Its repeated passages make
  the offset pins lock onto the wrong copy. Corpus-wide, 29,321 rows (0.28%) have no spans and are
  left out of the merged layer.

### Detection

- **6% of query segments fill all 2048 search slots** in the corpus run (2048 is the GPU
  FAISS maximum), so some of their matches may be missing. The run logs count them
  (`_count_saturated` in `detection/src/batched_pipeline.py`). Not investigated.
- **The encoder ignores negation on short segments**: pairs of opposite polarity score up to 0.86.
- **Corpus-wide semantic-only precision is about 0.3** in the 0.75–0.80 band, which holds 70% of the
  volume. No gate tested moves it (see DECISIONS, "Tried and rejected").
- **Root text ↔ commentary pairs stay low** (semantic-only P 0.12–0.13): commentaries
  quote and discuss rather than paraphrase. The quotes land in the surface and near-quote channels.

### Post chain

- **One-sided matches between duplicate translations.** For D3319 vs D3454, about half of the
  one-sided semantic matches have an equally close partner (cos ≥ 0.75) in the other translation,
  but no zone formed there: a zone needs ≥ 3 matches. This is a threshold cliff, not a
  content difference.
- **The row_refine thresholds were tuned on the same rows they were scored on**
  (the October reviews). Check them against the next scholar review round before tightening.
- **Template runs chain into big zones** (dang-enumerations, sādhana sequences), so zones
  with 4+ matches are not always better than small ones.

### Bugs fixed, with older results affected

| Bug | Fixed | Affected |
|---|---|---|
| Duplicate rows across overlapping zones (a row and a merged row covering the same segments) | 2026-11-30 | pair deliverables built 2026-11-02 to 11-30 (D1184 ↔ D1190: 66 of 3,500); probably the Sanskrit runs of that period (not measured) |
| Identity check dropped Tibetan vowel signs and subjoined letters (སྐུ == སུ) | 2026-11-30 | near-verbatim pairs only; not measured |
| Char offsets: an apparatus `{` paired with a `}` pages later, masking whole texts | 2026-10-08 | offset lookups built before that date |
| Offsets cut mid-syllable | 2026-12-01 (e034e85) | platform data before the December run |

### Sanskrit

- **Precision on commentary corpora is low.** On Shanshan Jia's 15 labelled Abhidharma rows, about
  1 is a genuine semantic parallel. Three things cause it:
  - pratīkas (commentary lemmata) slip under the near-quote gates;
  - rows that `zone_align` adds inside zones were 0 for 9 genuine there;
  - many units are 1–4 words long, too short to judge.

  Next levers: drop or flag zone-added rows in Sanskrit deliverables, and merge short units before
  alignment. The `is_pratika` gate in `skt_lex.py` catches some of the pratīkas, not all.
- **The post-chain thresholds are Tibetan-calibrated** and not validated on Sanskrit gold.
- **The older driver `sanskrit_detect.py` still uses the old token/char lexical gates**, not `skt_lex`. These let the same near-quotes through.
- **In the older drivers, the pair order must be alphabetical** (e.g. AKVy before KV), or the
  surface channel's authority silently does not apply. `run_jr.py` / `pipeline.py` are not affected.
- **Some workbook builders read openpyxl's `ws.max_row` inside a row loop**, which makes them
  quadratic (`make_jr_xlsx.py`, `make_seg_xlsx.py`, `make_review_xlsx.py`). That is slow at 100k rows;
  `skt_workbook.py` shows the fix.
- **Four sūtra 3.4.21 pairs cannot be found by any embedding signal** (P015, P018, P024, P025):
  keep them as manual entries in the workbook.

## Ideas not yet tried

Roughly in order of expected value:

1. **Propagate matches across known duplicate translations.** If text A has two Tibetan
   translations, a parallel found for one is a candidate for the other. Agreement between
   the two would also be a robustness signal.
2. **Coverage as a duplicate-translation score.** D3319 ↔ D3454 reaches 98% / 100% pair coverage (any
   match), far above unrelated pairs. It could flag unknown duplicate translations
   corpus-wide.
3. **A human-labelled set for semantic vs formulaic**, with a written rubric. Every precision figure so far rests on
   LLM-judged labels that drift between batches; ~180 labels at the operating point give
   ±0.17.
4. **A scholar-confirmed frame list** through the stock-phrase discovery loop
   (`sequence-matching/scripts/discover_stock_phrases.py`). Doctrinal commonplaces are the main formulaic noise and
   no phrase list catches them yet.
5. **A per-segment overall cap at corpus scale.** `matches_per_file_pair: 10` gives ~275M
   pairs.
6. **Zone-internal re-alignment with Bertalign / vecalign** (the MITRA-parallel step).
7. **Mutual proximity with an f-norm**: mixed result in September (P at 35–50% recall
   0.31 → 0.39–0.42, CIs overlap).
8. **Probe another encoder** (`buddhist-nlp/gemma-2-mitra-e`) on the D829 ↔ D106 gold before
   any corpus embedding.

Declined as policy, not on evidence: LLM judging or re-ranking of output; fine-tuning the
encoder on judged pairs (see DECISIONS, "Standing rules").

## Code not in the repo

One-off scripts of finished studies stay in the `code/` folders of their run directories on the
data disk (for example `bampo_study_2026-11-11`, `pairs_2026-11-16/d3319_d3454/deliverables/build_xlsx.py`, now generalised as `scripts/deliverables/make_pair_xlsx.py`;
`orna_2026-11-30`). They document how each deliverable was made, but they are not maintained.
`~/skt_segmentation` (local git only) is history; the live Sanskrit code is `sanskrit/`.
