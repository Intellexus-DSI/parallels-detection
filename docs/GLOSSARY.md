# Glossary

Terms as this project uses them. Some differ from their everyday sense.

## Texts and ids

| Term | Meaning |
|---|---|
| **Derge (D)** | The Derge edition of the canon. Texts are numbered by the Tōhoku catalogue: D1–D1108 Kangyur, D1109–D4464 Tengyur. |
| **Kangyur (KG) / Tengyur (TG)** | The two parts of the canon: translated word of the Buddha / translated treatises and commentaries. |
| **NyGB** | Rnying ma rgyud 'bum (Collected Tantras of the Ancients), used in some studies. |
| **EWTS / Wylie** | The Extended Wylie transliteration of Tibetan. Corpus files are EWTS; the encoder reads Unicode Tibetan converted by pyewts, and the stores keep both. |
| **Split text / part** | One of the 131 parts that replace the 39 longest Derge texts on the platform (`D44aq`, `D7a`, `D44_colophon`). `split_mapping.json` maps file names to ids. |
| **file_id / text id** | A text's id (`D3319`, `D7a`). `file_id_a` is the first text of a pair, `file_id_b` the second. |
| **IAST** | The transliteration of the Sanskrit texts. |

## Units

| Term | Meaning |
|---|---|
| **Syllable** | A Tibetan syllable (between two tsheg, the dot `་`). Lengths and thresholds count syllables. |
| **Shad** | The Tibetan punctuation stroke `།` (`/` in EWTS); a clause or sentence boundary. |
| **Segment** | The unit that is embedded and matched: 7–25 syllables, cut at shad where possible. Its id is `{line}_{n}`. **Gotcha:** `n` = `Sentence_Order + 1`, because the embedding stage re-numbers from 1. |
| **Unit (Sanskrit)** | A Sanskrit segment, made by the same 7–25-syllable rule, except that verses (stanzas) stay whole. |
| **Store** | A run's embeddings plus segment texts, one file per text (`embedding/embeddings_by_line`). |
| **Char offsets / span** | Start and end character positions of a segment or row in the EWTS corpus file. Every output joins on these. |

## Matches and channels

| Term | Meaning |
|---|---|
| **Parallel** | Two passages that say the same thing, whatever the wording. |
| **Pair / match** | One detected segment pair (cosine ≥ the threshold). |
| **Surface channel / surface match** | What sequence matching finds: shared wording, with gaps and small variants (Smith–Waterman over syllables). On the platform: "Surface-Level Matches". |
| **Semantic channel** | Parallels in different words, found by the encoder and not covered by surface matches. The project's real target. |
| **Near-quote** | A quotation with small changes (a word swapped, a gloss inserted) that sequence matching misses. The string, lemma or vocabulary gate in `zone_align.py` catches it and routes it to its own file. |
| **Coverage (surface rule)** | The share of each side of a row that lies inside surface matches. At ≥ 0.5 on both sides the row is surface-level. |
| **Stock phrase** | Boilerplate shared by many texts (openings, homage formulas, colophons, mantras), flagged by `sequence-matching/stock_phrases.py`. In prose it is hidden; in verse it is not. |
| **Formulaic** | Overlap in shared frames or doctrinal commonplaces rather than a real textual relationship. Counted as **not** a parallel. |
| **Pratīka** | In a commentary, the quoted opening words of the root-text passage being explained. A short quotation, often missed by the gates. |
| **Hub** | A segment that matches many scattered places in the partner text, usually because of shared topic vocabulary. Mostly noise. |
| **Chain cell** | A pair added by **boost**: a neighbour of an existing match, admitted at a lower threshold to extend a run. |

## The post chain

| Term | Meaning |
|---|---|
| **Ranker** | `fast_pair_rank.py`: re-scores pairs against hubness (CSLS, ABTT). `comboB` / `comboBT` are its combined scores; `csls10` feeds zone strength. |
| **CSLS** | Cross-domain similarity local scaling: cosine minus each side's mean similarity to its nearest neighbours. Lowers hubs. |
| **Zone** | A region of two texts with ≥ 3 strong matches near each other in both texts, plus the matches filled in around them (`anchored_zones.py`). Has a **strength** and a **tier**: A ≥ 0.25, B ≥ 0.20, otherwise C. |
| **Row** | One aligned correspondence inside a zone: a segment (or 2–3 adjacent ones) on each side, in text order (`zone_align.py`). Rows are what scholars read. |
| **Merged row** | A row that joins adjacent segments on one or both sides where the two texts' segment cuts are out of phase (`align_kind` = `ext` or `fill`). |
| **Refined row / core** | A row after `row_refine.py`: the lines that really correspond are marked (bold in Word files). |
| **Cross-row link** | A correspondence between lines in neighbouring rows, shown as an extra row in Word files. |
| **Re-cut** | `row_recut.py` moving a row boundary to the clause where both texts break. |
| **Region** | The older (September 2026) grouping of pairs into passages (`regions.py`, retired 2026-12; `scripts/legacy/make_region_deliverables.py`). Replaced by zones for Tibetan. |
| **Merged layer / merged parallel** | Semantic rows and surface matches that continue each other, joined into one parallel (`merge_matches.py`). A platform layer. |
| **Noseq** | The October 2026 corpus run's semantic layer, where any overlap with sequence matching removed a pair (coverage 0). Replaced in December. |

## Evaluation

| Term | Meaning |
|---|---|
| **Gold (sheet)** | Scholar-aligned passage pairs. "D829 ↔ D106 gold" = Jingyi's 46 pairs. "Gold 29/46" = 29 of them found by a row or pair. |
| **Semantic-only precision** | Share of output rows that are genuine paraphrase parallels; formulaic, lexical and unrelated rows count as wrong. The metric. |
| **S / Q / T / N** | Labels in the Sanskrit annotation sheets: S same point in other words; Q quotation or same wording; T same topic, different point; N unrelated. A separate column asks "worth showing?". |
| **eval600, eval2, big1000, …** | LLM-judged label sets of 2026 (see [DATA.md](DATA.md#4-labels)); for comparing settings only. |
| **Arm A / B / C** | Detection settings compared on D829 ↔ D106 in August 2026. Arm B (threshold 0.70, chain 0.68, per-pair cap) was then the text-pair "study recipe"; it is superseded: pair studies now use the production 0.75 / chain 0.73 (`pipeline_config.yaml`). |
