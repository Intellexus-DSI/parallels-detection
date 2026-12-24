# Decisions

The rules the project runs by, and why. Each one was a deliberate choice, usually after a
measurement or a scholar's review. Change one only for a reason at least as strong, and
record the new reason here. The numbers behind the post-chain thresholds are in
[VALIDATION.md](VALIDATION.md); words like *zone*, *row* and *near-quote* are explained in
[GLOSSARY.md](GLOSSARY.md).

## What the project is for

Finding passages in the canon that say the same thing **in different words**:
translations of one passage, paraphrase, adaptation. Verbatim reuse is already found by
sequence matching (the surface channel). The semantic pipeline exists for the parallels that
string matching cannot see. Everything below follows from that goal.

## Standing rules

| Rule | Since | Why |
|---|---|---|
| **No LLM anywhere between corpus and scholar.** Encoders, string measures and corpus statistics only. LLM judges were used during development to compare settings, never at runtime. A local *encoder* is fine (Qwen3-Embedding-8B for Sanskrit); a generative model in the pipeline is not. | 2026-09-07 | Reproducibility, cost at corpus scale, and the scholars' trust: every row must be explainable by a score. Considered and declined twice: LLM judging of the output (Aug 2026) and fine-tuning the encoder on judged pairs. |
| **The surface stage always runs.** Whatever sequence matching finds is surface-level and leaves the semantic set. A row is surface-level when **at least half of each side** lies inside surface matches (`coverage: 0.5`). | 2026-11-01 | Scholars read the semantic files as "independent wording"; shared-wording rows there read as errors (Orna, Aug and Oct 2026). The October platform used `coverage 0` (any overlap), which removed real semantic rows such as the D3319/D3454 opening. |
| **Near-quotes are routed, not dropped.** Rows that the string, quoted-lemma or vocabulary gates catch go to the near-quote file. | 2026-11-02 | They are close quotations with variation (a word swapped, a gloss inserted) that sequence matching misses and scholars want to see. Dropping them lost every one of them. |
| **Judge changes on semantic-only precision/recall and scholar gold only.** "Semantic + formulaic" precision does not count. | 2026-09-30 | Formulaic overlap (shared stock frames, doctrinal commonplaces) is a non-match for the scholars. A change that only raises sem+form precision (e.g. the ranker's top-20% cut) does not help. |
| **Deliverables are in document order** (position in the first text, then the second), with the strength columns kept so readers can re-sort. | 2026-08-11 | Scholars read along the text; score order scatters passages from all over the work. |
| **The delivery unit is the zone and its rows**, not isolated pairs. | 2026-10 (regions from 2026-09-07) | Genuine engagement forms runs; isolated pairs are where the noise is. Orna found flat pair lists ~85% non-matches. |
| **Stock-phrase removal applies to prose only**; verse sides are exempt in both pipelines. | 2026-08-11 | A formula inside a metrical line is composed text, not boilerplate. Pairs where both sides are stock were 100% positive in the August audit. |
| **Always use the fast ranker** (`scripts/post/fast_pair_rank.py`), also for Sanskrit. | 2026-09-15 | Same results as the exact `pair_rank.py` (Spearman 0.996, 100% band agreement on D829 ↔ D106), 28× faster. |
| **No core trim in Sanskrit runs**: deliverables carry full segments. | 2026-09-15 | Goody's call for the Sanskrit scholars: full units are easier to judge than trimmed cores. |
| **Each corpus run re-segments and re-embeds**; no store is reused. | 2026-11-30 | Stores from older runs had other segmentations; mixing them breaks offsets and ids. |

## The models

- **Tibetan: `Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2`** (revision pinned in `run_pipeline.py`).
  Alternatives were tested on the D829 ↔ D106 gold sheet and lost:
  - Qwen3-Embedding-8B found 7 of the 46 gold pairs, against 29 for Tib-Bi-Dharma, at the same depth.
  - The Tib ModernBERT listwise v3 encoder found 17–24 of 46, even after re-calibrating every threshold. It is a slightly better re-ranker, not a better retriever.
- **Sanskrit: `Qwen/Qwen3-Embedding-8B`**, threshold 0.72. Its cosines sit on another scale
  from Tib-Bi's, so never copy a Tibetan threshold across without checking it.
- Use the trained `model.encode()` output only. The dual-layer "lexical / semantic layers"
  idea was measured and removed in July 2026: random pairs score 0.89 there.

## Detection and the post chain

- **Threshold 0.75 for detection.** Zone alignment then admits rows down to 0.65 inside a zone.
  - Semantic-only, the 0.75–0.80 band is *more* semantic than ≥ 0.80 (0.30 vs 0.23 on the corpus
    audit): high cosines are mostly near-verbatim. 0.80 would lose 92% of the semantic pairs.
  - Counting formulaic overlap as positive (the old grain, D829 ↔ D106), the bands look
    different: 0.70–0.75 ~47%, 0.75–0.80 75%, ≥ 0.80 97%. That is the metric this project no
    longer uses (see "Standing rules"), so it does not argue for 0.80.
  - The paraphrases this project wants sit at 0.70–0.80.
  - Gold pairs have a median cosine of 0.75, and only 2 of the 46 reach 0.85.
- **Text-pair studies use the same values** (0.75, chain 0.73; `configs/production.yaml`). The
  August 2026 "arm B" recipe (0.70, chain 0.68) raised D829 gold 30 → 32 but semantic-only
  precision 0.78 → 0.56, and is superseded.
- **The match cap is per text pair** (`matches_per_file_pair: 10`), not global. With a global cap of 10 per segment, three
  huge commentaries crowded D106 out of D829's lists, and gold recall fell to 4/46.
  At corpus scale this gives ~275M detected pairs, which the sharded corpus path handles.
- **Zones + in-order alignment are a text-pair tool.** On known related pairs they raise
  precision a lot (D829 ↔ D106: semantic-only P 0.78, gold 30/46). On a random 300-text subset
  they did not beat raw pairs. So the corpus run delivers them, but the precision
  claims hold only for related pairs.
- **Alignment may run in reordered blocks**: D829 reworks D106 in reordered blocks, and a
  single global order drops the gold chapter from 37 to 11 rows.
- **Merged rows extend; they never re-cut.** Two other designs were tried: a DP over all merge sizes, and merging only where single segments score below 0.75. Both lost good rows.
- **The hub filter runs only inside `anchored_zones.py`.** As a standalone step before zones, it cut gold from 29 to 19/46.
- **The row re-cut moves cuts only to clause boundaries** (shad or converb), within ±10
  syllables. It never adds or drops rows.

## Sequence matching

- Syllable mode, k = 5, max gap 10, min score 10. A surface match keeps its closing shad
  (`/`, `//`), as Orna asked.
- **OCR'd e-texts need character mode** (`preprocessing.token_mode: char`, `seeding.k: 25`). Use it when under ~85% of a text's syllables appear in the Derge vocabulary.
  - On BDRC OCR the best match score rose 20–50×, while unrelated controls stayed at 0.
  - Lowering syllable k instead does not work: seeds explode.
- **Marked spans end at aligned clauses** (`scripts/post/trim_spans.py`, stage `trim`, 2026-12-24). The export used to mark whole segments although `row_refine.py` knew which clauses have no counterpart. Now unmatched clauses at the edges are cut; inner ones and verse stay. `segment_start_a` ... keep the untrimmed span, and `merge_matches.py` joins by it.
- **Stock phrases.** The list is `sequence-matching/stock_phrase_prefixes.txt` (scholar-confirmed) plus structural rules for openings, mantras and colophons.
  - When a scholar reports a missed stock phrase, append it to the list and re-flag with `reclassify_stock_phrases.py`. Containment is fuzzy (partial ratio ≥ 90).
  - A title shared by two translations is evidence that they are the same work, not boilerplate. Since 2026-11-30 such matches are never flagged stock.
  - **Semantic rows carry the same flags** (`stock_phrase`, `mantra`, `stock_phrase_type`) since 2026-12-17: `scripts/post/flag_rows.py`, stage `flags` of the corpus run. Before, the platform's "hide stock phrases / mantras" filter could only act on surface matches, so mantras, titles, homages, colophons and chapter endings stayed visible as semantic matches (Tib team, 17 Dec 2026). A row side is flagged only when the frame or formula is at least half of it. In the merged layer flagged rows only bridge, like hidden surface matches.
  - **Verse needs two feet.** The verse exemption used to take a lone clause of 7, 9 or 11 syllables ending in a double shad for a verse line. The commonest prose formulas have that shape, so they were never hidden although listed. Since 2026-12-17 the exemption needs at least two feet. On the Derge surface layer this hides 52,652 more matches (together with the first short formula).
  - **A long passage that contains a formula is not a formula.** Since 2026-12-24 a surface match keeps its stock flag only if formula and frame clauses are at least half of it, or if fewer than 40 other syllables remain (`holds_long_passage`). Before, one "le'u ... pa'o" or "bcom ldan 'das kyis bka' stsal pa" hid the whole match: 36k long matches of the Derge layer, up to 2,605 syllables (D1347 / D845), and the semantic layer leaves out what surface matching covers, so the passage showed nowhere. Re-flag an old CSV with `reclassify_stock_phrases.py --hidden`. The 40 is a reading of samples: remainders of 20–30 syllables were mostly the rest of the same formula.
  - **Short formulas** reported by scholars go into `stock_phrase_formulas.txt`, not the prefix list. They flag a match only when they are at least half of it: a five-syllable formula also opens long shared passages. After adding a phrase to either list, run `reclassify_stock_phrases.py --visible`.

## Tried and rejected: don't retry without a new idea

Each was measured on scholar gold or judged labels. The project notes keep the numbers.

| Idea | Result |
|---|---|
| CSLS, ABTT, whitening, LEACE erasure of collection directions, as pair-level re-scoring | raw cosine separates best (AUC 0.77 vs ≤ 0.67) |
| Mutual-rank (each other's nearest neighbour corpus-wide) as a lead tier | gold 29 → 0–1/46: real paraphrases are not each other's nearest neighbours in dense registers |
| Surface-feature classifiers (GBM, logistic) for semantic vs formulaic | ceiling P ≈ 0.49; frames differ lexically by construction |
| Global order-consistency filter (LIS) | D829 reorders D106 in blocks; it removes gold zones |
| Zone significance by a Poisson scan statistic | no better than the zone rule in use |
| Two-segment window re-scoring, second-encoder agreement, context-smoothed embeddings | AUC 0.50–0.56 |
| Late chunking, token-level max-sim | the encoder was not trained for token interactions |
| Normalising encoder input (strip `_`, space after shad) | no change (±0.01) |
| Excluding matches inside one collection (Prajñāpāramitā, dhāraṇī), as BuddhaNexus does | neutral at best, harmful otherwise |
| fp16 for the row re-cut | 1.65× faster, but 0.15–0.2% of rows cut differently |
| Sequential matcher for char offsets | worse than the drift-corrected pins in use |

Ideas still open are in [OPEN_ISSUES.md](OPEN_ISSUES.md#ideas-not-yet-tried).

## Repository

- **Never commit label data** (scholar or judged): it lives on the data disk ([DATA.md](DATA.md#4-labels)).
- **One source for settings: `configs/production.yaml`.** Every run reads it (job configs set
  paths and deliberate overrides only; `run_corpus.sh` writes it into `ROOT/config.yaml`), and
  the scripts' flag defaults must equal it (`tests/test_settings.py`). Change a value there,
  with its measurement, and nowhere else.
- **No experiment configs in git.** Keep only `configs/production.yaml`, `pair_study.yaml`
  and `corpus.yaml`. Local run configs for sequence matching go in the ignored
  `sequence-matching/runs/`.
- **Retired features stay retired** (regions, families, symmetric cap, blacklist, the
  containment surface rule, the first core trim, `frame_coverage`): each was off in
  production and measured as no help; the code is in git history and `run_pipeline.py`
  refuses configs that switch one on.
- **Sanskrit runs write to `$PARALLELS_OUT_ROOT`**, never into the data root unless that is
  set on purpose: the delivered run folders are inputs.
- **No machine paths in tracked defaults.** Use repo-relative defaults or
  `${PARALLELS_DATA_ROOT}`.
- The Derge corpus is still in git history (~268 MB of `.git`). A history rewrite would
  shrink it but forces every clone to re-clone; it has not been done.

## Working rules Goody gave the Claude Code sessions

If you use Claude Code on this project too, these were the standing instructions:

- Email to scholars or the platform team: **always a draft**, never sent by the assistant.
- Nothing on the root disk; all outputs and scratch go under the data root (`final_output_dir: null` for big runs).
- GPUs: check `nvidia-smi`, use free ones only; see [SERVER.md](SERVER.md).
