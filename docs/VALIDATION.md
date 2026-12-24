# Validation record

Why each post-chain rule and threshold has its value: the measurements behind them, newest
last. Moved here from the scripts' docstrings (2026-12-02), which now describe only what
the code does. The settings file (`configs/production.yaml`) keeps its own
measurements next to each value.

**Read the numbers with care.** Most come from one or two text pairs. "Semantic-only P" is
precision when only genuine paraphrase counts as a positive (formulaic, lexical and
unrelated pairs are negatives); since 2026-09-30 it is the metric, together with the
scholar gold sheet. Several precision figures rest on LLM-judged labels (eval600,
eval2) and drift between labeling batches; the scholar labels (gold sheet, row reviews)
are the reliable ones. The label data itself is not in the repo (see `docs/DATA.md`).

Text pairs used throughout:

| Pair | What | Scholar material |
|---|---|---|
| D829 ↔ D106 | two translations of one passage (ch. 45 / ch. 10) | 46-row gold alignment sheet (Jingyi); row review 2026-10-02 |
| D1127 ↔ D2644 | translation pair | row reviews 2026-10-02 (Orna + Dorji) and 2026-10-04 (Orna) |
| D1184 ↔ D1190 | translation pair | Orna's review of the rows, 2026-11-02 |
| D3319 ↔ D3454 | short pair | Orna's note 2026-11-16 (one-sided marking) |
| D106 ↔ D4033, D106 ↔ D3981 | root text ↔ commentary, held out | none (LLM-judged) |

## anchored_zones.py (zones)

**Pass parameters, 2026-08-24**, tuned on the D829 ↔ D106 gold sheet and Jingyi's 40
labeled regions: `zone_min 3, anchor 0.75, gap 8, slack 40` gives gold-row recall 37/46,
better than the unfiltered baseline (33/46, same clustering), shipping 31 zones instead of
4,000+ pairs, with 5 of 6 scholar-genuine regions kept and 3 of 33 scholar-rejected ones.
`zone_min 2` doubles the false zones for +1 gold row; `anchor 0.72` adds false zones and
loses a genuine one; `slack` past ~48 starts admitting junk.

**Strength tiers, 2026-09-30**, fitted on D829 ↔ D106 (31 zones): the four gold-bearing,
scholar-genuine zones score 0.27–0.28, rejected ones ≤ 0.24, hence Tibetan cuts A ≥ 0.25,
B ≥ 0.20. The Sanskrit cuts (0.45 / 0.30, `sanskrit/zones.py`) would put every Tibetan
zone in C. Provisional: one text pair.

The hub filter (`scripts/legacy/hub_filter.py` as a standalone step) runs only inside this script; as a standalone step before
zones it cut D829 ↔ D106 gold 29 → 19/46.

## zone_align.py (in-order alignment inside zones)

**Runs may be reordered**: D829 reworks D106 in re-ordered blocks; a single global order
drops the gold chapter from 37 to 11 of 46 gold rows.

**Admitting rows below the detection floor, 2026-09-30**, on the 31 D829 ↔ D106 zones at
tau 0.65: 409 rows (vs 969 zone pairs), row-level gold 32/46 (vs 29), rows hitting gold
21% (vs 6%), eval600-labeled precision 0.80 semantic+formulaic / 0.56 semantic
(vs 0.67 / 0.36; n = 32 labeled rows). One text pair.

**Precision rules 1–7, 2026-09-30**, judged on ~1,700 rows over 6 text pairs (two
held-out commentary pairs; LLM-judged semantic-only precision):

| Pair | before | after |
|---|---|---|
| D1127 ↔ D2644 | 0.84 | 0.94 |
| D829 ↔ D106 | 0.14 | 0.76 (gold 29/30 kept) |
| D1184 ↔ D1190 | 0.27 | 0.50 |
| D106 ↔ D4033 (held out) | 0.07 | 0.13 |
| D106 ↔ D3981 (held out) | 0.05 | 0.12 |

Root-text ↔ commentary pairs stay low: commentaries quote and discuss rather than
paraphrase their root text.

**Rule 7, local one-to-one, scholar review 2026-10-02**: both fully wrong D829 rows were a
segment re-used by rows whose partners lie a few segments apart; 3 rows dropped there,
33 of 4,307 on D1184.

**Gates route instead of drop, 2026-11-02** (`--gate-mode route`): what the string,
quoted-lemma and vocabulary gates still catch after the surface stage are near-quotes with
variation that scholars want to see (745 on D1184 ↔ D1190 that the surface channel
misses); they become the near-quote channel.

**Merged rows, 2026-11-02**: in Orna's review of the D1184 ↔ D1190 rows, three of her five
missed passages fell where the two texts' segment boundaries are out of phase, so each
half scored below the floor. The extend and fill passes recover them; D1184 ↔ D1190 rows
3,304 → 3,478, 24 lost. `--merge-mode dp` was tried and rejected (re-cuts rows).

**Cross-zone duplicates, fixed 2026-11-30**: since the merged rows (2026-11-02) a row and a
merged row from an overlapping zone could cover the same segments (D1184 ↔ D1190: 66
duplicate pairs among 3,500 semantic rows). Now deduplicated (larger row > stronger zone >
cosine).

## row_refine.py (line-level cores, links, completion)

Calibrated on scholar markup of the v2 rows (Orna + Dorji, 2026-10-02: D1127 ↔ D2644
15 rows, D829 ↔ D106 49 rows; character level, links scored as correct only when shown
against their partner row), core_trim2 → row_refine:

| Pair | precision | recall |
|---|---|---|
| D1127 ↔ D2644 | 0.88 → 0.90 | 0.79 → 0.92 |
| D829 ↔ D106 (with zone_align's local one-to-one rule) | 0.75 → 0.89 | 0.92 → 0.88 |

The same rows were used to set the thresholds: confirm on new review rounds before
tightening further.

## trim_spans.py (marked spans)

Same scholar line marks as above, on the rows of the corpus run of 2026-12-02 that match a
reviewed row (63 of 80 reviewed rows; two rounds reviewed some rows twice). Character level,
text of a neighbouring row (LINK) counted as wrong:

| Pair | precision, whole segments → trimmed | recall |
|---|---|---|
| D829 ↔ D106 (prose) | 0.65 → 0.70 | 0.99 → 0.96 |
| D1127 ↔ D2644 (verse, not trimmed) | 0.90 | 0.96 |

Without the two guards (a side keeps 7 syllables; a cut that leaves one side more than twice as
long as the other is undone) D829 ↔ D106 reaches 0.74 / 0.94, but on the corpus the share of rows
with one side over twice as long as the other rises (2,122-row sample: 11.6% untrimmed, 19.6%
without guards, 9.2% with them). Trimming the verse pair as well gave 0.91 / 0.92, hence the verse exemption. The clause states come
from thresholds set on these same rows, so this is not an independent test.

## row_recut.py (row boundaries)

Added 2026-11-16 after Orna's note on D3319 ↔ D3454: where segment boundaries are out of
phase, one side of a row marked text the other side did not. Moving the cut to the clause
where both texts break fixes it; rows are never added or dropped. On the 3-text fixture
(`tests/fixture`) 49 boundaries move, 79 of 147 rows are re-cut.

## Surface channel (sequence matching)

**Coverage rule, 2026-11-01**, D1184 ↔ D1190: 2,419 of 4,918 semantic rows touch a surface
match on both sides; 66% of those have at least half of each side inside surface matches.
`coverage 0.5` routes those; `coverage 0` (any overlap) is what the 2026-10-09 corpus run
and the platform used, and it removed most of the D3319 / D3454 opening.

## Reference results (regression checks)

| Run | Result |
|---|---|
| D3319 ↔ D3454: pair study (`pairs_2026-11-16`, re-run 2026-11-30 and by a fresh install 2026-12-02), corpus run (2026-12-02) and the 3-text fixture | 10 semantic / 8 near-quote / 29 surface rows (`tests/test_smoke.py`) |
| D1184 ↔ D1190, pair run 2026-11-02 | 3,500 semantic / 1,048 near-quote / 4,939 surface rows |
| Corpus run 2026-11-30 → 2026-12-02 (4,556 Derge texts) | rows 10,608,201; near-quote 1,251,422; surface 882,290; merged parallels 10,621,174 |
