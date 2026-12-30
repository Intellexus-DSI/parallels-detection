# Sanskrit parallels

Sanskrit pair runs built on the Tibetan pipeline: same detection rules, same post chain
(`scripts/post/anchored_zones.py`, `zone_align.py`, `row_refine.py`, `row_recut.py`,
`seq_exclude.py`, `fast_pair_rank.py` run unchanged), with Sanskrit hooks only where the
language needs them. No generative LLM at any stage; the encoder is
Qwen3-Embedding-8B.

Until 2026-12-02 this code lived in `~/skt_segmentation` (local git only) and in the
`code/` folders of four run directories on the data disk. It was moved here unchanged
apart from paths: the v4 segmentation re-run from this folder is byte-identical to the
delivered one (55 files), and the 52 segmenter tests pass.

## Setup

```bash
export PARALLELS_DATA_ROOT=/media/eimtest/data/goody/parallels_handover   # inputs (read only)
export PARALLELS_OUT_ROOT=/media/eimtest/data/<you>/skt_runs              # where runs write
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0
export CUDA_VISIBLE_DEVICES=<one free GPU, ~18 GB>      # embed and post stages only
```

`paths.py` keeps inputs and outputs apart:

- `data(...)` = `$PARALLELS_DATA_ROOT/...`: raw texts (`<run folder>/raw`), earlier delivered
  runs that a new one is compared with, scholar returns, annotation keys, and the model cache
  (`HF_HOME` defaults to `$PARALLELS_DATA_ROOT/hf_cache`, Qwen3-Embedding-8B, 15 GB).
- `out(...)` = `$PARALLELS_OUT_ROOT/...`: everything a run writes (`run/`, `match/`,
  `jr_run/`, `deliverables/`), which later stages read back. The folder names are the same as
  in the data root, e.g. `$PARALLELS_OUT_ROOT/skt_v4_rerun_2026-12-01/siddhi/{run,match}`.

So a re-run never touches the delivered results. A fresh output root needs the whole chain
for a text set (`pipeline.py <set>.yaml`, all stages). To continue or
rebuild a delivered run in place, set `PARALLELS_OUT_ROOT=$PARALLELS_DATA_ROOT` on purpose.
An unset variable shows up as a path under `/PARALLELS_OUT_ROOT-is-not-set` in the first
error.

Python: the repo's own environment (`./install.sh`, see the top-level README) has everything,
including `accelerate`. The server's shared `torch_env` also works if triton is hidden
(`PYTHONPATH=<repo>/pyshim`).

## The pipeline (since 2026-12-10: one pipeline for every text set)

```bash
python sanskrit/pipeline.py sanskrit/sets/<set>.yaml [segment] [match] [workbook] [labels] [sources]
```

```
raw e-texts ─► segment ─► <key>_matcher_units.json ─► match ─► workbook ─► labels ─► (sources)
  (reader per    skt_segment.py        units → embed → stores → detect   skt_workbook.py  skt_labels.py
   file format)  + skt_readers.py      → surface → split → rank → post
                                       (run_jr.py stages; embeddings reused by text)
```

A text set is ONE YAML file in `sets/` (`siddhi.yaml` Yadi Qu, `shanshan.yaml` Shanshan Jia,
`harunaga.yaml` Harunaga Isaacson): its texts, the reader of each file, where inputs and
outputs are, the workbook layout (one book, or books by text group), the chronology of the
texts if known, and the scholar returns to carry over. Every method value has one default
for all sets in `skt_config.py`; a YAML overrides one only with a reason next to it.
Until 2026-12-10 each scholar had their own segmenter and builder branch (`seg_siddhi_v4.py`,
`seg_shanshan_v4.py`, `run_v4.py`, `make_v4_xlsx.py` with a SETS dict), so a fix made for
one scholar never reached the others; those are in git history.

A new text set: write `sets/<name>.yaml` (copy the closest one) and run all stages. A new
e-text FORMAT: add a reader to `skt_readers.py` (a reader knows a file format, never a
scholar).

1. **segment** (CPU, seconds to minutes; `skt_segment.py`, rules in its docstring). One
   engine for every set: the editor's punctuation is trusted (prose cut at | || ? and full
   stops; only unpunctuated stretches > 80 words are cut further); verse by metre
   (`metre.py`), and in a file whose numbers mark verses an unscanned numbered span is a verse
   too (`convert_harunaga.numbers_mark_verses`: the Muktāvalī numbers prose, so not there);
   citation frames shown with the passage they introduce and not matched; sūtra rows,
   sūtra quotations and pratīkas; titles. The matched unit (`matcher_units.py`) is the
   editor's sentence, whole: only a sentence over `units.max_syl` (60) syllables is divided
   (balanced parts at clause cues, shown with '…'), a sentence under `units.min_syl` (7)
   joins the next whole sentence; verses whole, never across a section. (Until 15 Dec. 2026
   the Tibetan 7-25 syllable rule: it cut half the prose sentences and joined leftovers to
   the next sentence, H. Isaacson's comments on J × R rows 1 and 27.)
   Readers (`skt_readers.py`): `lines` (pāda-line files: Harunaga's, Yadi's; cleaning steps
   in the YAML), `kv mbh ny pm akbh akvy ta` (Shanshan's grammatical and Abhidharma
   e-texts). `convert_harunaga.py` keeps its v4 defaults for the ROWS (the segmentation
   agreed with H. Isaacson); the unified switches are set by `skt_segment`, and the matcher
   units follow `units:` whoever calls.
   Tests: `python -m pytest -q sanskrit/tests`.
2. **match** (`match:embed,post` runs a subset): the stages of `run_jr.py` with the set's
   texts and pairs (`all` by default).

   | Stage | Code | Notes |
   |---|---|---|
   | embed | `pipeline.py` + `sanskrit_embed.py` | Qwen3-Embedding-8B; vectors of identical unit texts are reused from `match.embed_cache` (earlier runs), only new units are embedded: on the GPU in `CUDA_VISIBLE_DEVICES`, else on CPU (`""`) |
   | stores, detect | `sanskrit_detect.py` | cos ≥ 0.72 (Qwen calibration), top-10 per segment and target text, ≥ 10 syllables |
   | surface | `surface_channel.py`, `sw_dedup.py` | syllable seeds + repeated Smith-Waterman per region |
   | split | `scripts/post/seq_exclude.py filter-segments` | pair is surface-level when ≥ 50% of each side is in surface matches |
   | rank | `scripts/post/fast_pair_rank.py` | stock list `sanskrit_stock_phrases.txt` |
   | post | `skt_post.py` | repo zones → align → refine → re-cut → surface rule → near-quote split, with Sanskrit gates from `skt_lex.py`; `--device cpu` when no GPU is given |
3. **workbook** (`skt_workbook.py`): About, Summary, Shared wording (score ≥ 24: Y. Qu's labels
   of 10 Dec. 2026, all 21 rows ≥ 24 Q, 1 of 18 below), Short overlaps, Stock formulas
   (shared wording that is only a formula of scholarly prose, whatever its score:
   `skt_stock.py` with the list `sanskrit_stock_formulas.txt`, which grows from scholars'
   marks as the Tibetan stock-phrase list does; S. Jia, 14 Dec. 2026), Repeated wording
   (wording in ≥ 3 places as one entry, places folded under it; with a chronology the
   earliest place heads it), Semantic zones / rows, Shared vocabulary, Semantic pairs,
   Weaker pairs (mutual best, with `mutual_low`). Semantic rows and Semantic pairs carry
   'Closest both ways' (each unit is the other's closest in the whole of the other text:
   the rows to look at first, H. Isaacson's comments of 15 Dec. 2026). A zone row whose
   similarity is below `weak_sim` (0.72) or with a side under `weak_syl` (13) syllables is set
   apart in 'Weaker rows', a single pair with such a side in 'Short pairs' (H. Isaacson's
   comments of 29 Dec. 2026; on the scholars' marks of Nov.-Dec. none of 15 good rows is of
   this kind and 16 of 28 rejected ones are; the limit is on the similarity of the row as
   shown, never on the zone step, which builds good rows from weaker single sentences).
   'Matched wording' is trimmed to exactly
   agreeing syllables (`wording_trim.py`, S. Jia's notes of 5/8 Dec.); scores are untrimmed.
   Notes for one delivery ("This version") are `workbook.notes` in the YAML.
4. **labels** (`skt_labels.py`): marks in a returned workbook (any earlier version) are found
   again by content (texts + matched wording / unit texts; a semantic row whose units were
   cut differently by containment, marked 'earlier cut') and copied in, with the return's
   tag in the comment; unfound marks are listed in `<out>/compare/labels_<tag>.csv`. A
   return needs only a Comment column. Marks on a 'Sources' sheet are carried by the
   sources stage (`labels_<tag>_sources.csv`). Returned files are kept under
   `$PARALLELS_DATA_ROOT/scholar_returns_<date>/` (a Numbers file converted to xlsx).
5. **sources** (only with a `sources:` block, Shanshan's set): `grammar_sources.py` searches
   the Abhidharma units against the grammatical texts cut by sūtra (ṅ/ṃ/m folded: the only
   place the nasal fold is used; like vowels left in hiatus inside a sentence are one
   vowel that matches both its short and its long form, so 'saptamī iti' = 'saptamīti'),
   `make_sources_xlsx.py` adds the oldest-source 'Sources' sheet to the Grammar ×
   Abhidharma workbook; matches that are only a stock formula are dropped (`skt_stock.py`).
   Nothing is dropped because a scholar marked it 'not worth showing': a technical phrase
   used the same way under many sūtras ('mayūravyaṃsakāditvāt') is a real parallel, and
   leaving its places out would make it look rare (S. Jia, 16 Dec. 2026). Such places stay
   as 'also in (one word)' rows and are counted in the entry's 'Places' column. Only a
   wording a scholar calls a stock phrase (label N) goes on the formula list.
   On 'Sources' column P has three answers, 'Worth showing? (yes/secondary/no)': 'secondary'
   is a real parallel with the same source as its entry's main row, shown when the reader
   opens the entry (S. Jia, 22 Dec. 2026). A commentary on the very sūtra that is the main
   row, which only repeats it, has the layer 'also in (same sūtra)' and gets 'secondary'
   from the program (`same_sutra`); a scholar's mark replaces it, and `skt_labels` does not
   read the program's own 'secondary' back as a mark. 'no' on a real parallel (S / Q / T)
   of an earlier return is carried as 'secondary'. 'One word' is claimed only where both
   e-texts write the wording as one word and it is not a whole sūtra (`one_word`).
   A source in A or V with a score below 16 is shown with '(?)', except where the
   Abhidharma text quotes the whole sūtra and closes it with 'iti' (`quoted_whole`; S. Jia,
   26 Dec. 2026). Several returns of one scholar are carried in the order of the YAML; a
   later mark on a row replaces an earlier one, and a comment that already ends with the
   tag of an earlier return keeps it (she marked on in a file that had her earlier marks).
   A slip of a grammatical e-text that a scholar has confirmed goes into
   `sources: {corrections:}` of the YAML (text, sūtra, the word read, the word meant, who
   confirmed it): the raw files stay as they came, and the search reads the corrected word
   (`grammar_sources.corrected`; S. Jia, 27 Dec. 2026: 'kartrur' for 'kartur' in A 1.4.49).
   A correction that meets nothing stops the search. It needs the `search` stage; the
   books of the match stage still read the e-text as it is.
   The search has two passes. The first seeds from distinctive wording only (syllable grams
   in at most `MAX_OCC` = 40 sections); its hits make the entries. The second also seeds
   from common wording (up to `WIDE_OCC` = 300 sections) and only adds hits (`wide` = 1 in
   `grammar_source_hits.csv`): more places of an existing entry ('kṛtyalyuṭo bahulam',
   'kugatiprādayaḥ'). A wide hit takes a main row only as the sūtra / vārttika itself or as
   an older text with the main row's wording, and wording found by the wider pass alone is
   an entry with its places counted, not listed ('common wording, places not listed').
   Do NOT simply raise `MAX_OCC`: at 300 it made a chance agreement in the Mahābhāṣya the
   "oldest source" in 7 entries and added some 1,500 rows of scholastic formulas (check of
   17 Dec. 2026). The search takes about 45 min (the wider pass about 35 of them).
   `sources:workbook` rebuilds the sheet from the saved hits; `sources: {date:}` in the YAML
   gives the sources file its own date.

Outputs: `$PARALLELS_OUT_ROOT/<out>/{run,match,deliverables,compare}` (`out:` in the YAML).
`compare_labels.py` and `make_seg_xlsx.py` still read the delivered v4 runs (label history
of Oct./Nov. 2026, segmentation review workbooks); `make_jr_xlsx.py`, `make_review_xlsx.py`
belong to the J × R delivery of 30 Nov.

Check after a change: re-run a set into a scratch output root and compare its `run/` and
`match/zones` with the previous run (`diff -rq`); the siddhi set reproduces in ~10 min on CPU
when the embedding cache covers its units.

## Older drivers (before v4)

`run_kv_akvy.py`, `run_kir_np.py`, `run_sutra3421.py` with the GRETIL converters
`gretil_kv_akvy.py`, `gretil_kir_np.py` and `zones.py`. They read GRETIL texts from
`$PARALLELS_DATA_ROOT/skt_segmentation/data` and write to
`$PARALLELS_OUT_ROOT/skt_segmentation/out` (the delivered outputs were copied to
`$PARALLELS_DATA_ROOT/skt_segmentation/out` from `~/skt_segmentation`). They use the older repo tools
`scripts/legacy/hub_filter.py` and `scripts/legacy/make_region_deliverables.py`. Keep them as templates
for pre-segmented commentary stacks; for new work use the v4 path above.
