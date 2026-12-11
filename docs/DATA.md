# Data

Everything the pipeline reads or writes that is not code. None of it is in git: texts and
outputs are too big, and label data must never be committed (see
[DECISIONS.md](DECISIONS.md#repository)).

All paths below are relative to the data root, `$PARALLELS_DATA_ROOT`. On the eimtest server
that is `/media/eimtest/data/goody/parallels_handover`, which has its own README (a map of the
folders, and how to give another account access). Until 2026-12-02 the same folders sat one level up, in
`/media/eimtest/data/goody` (also `/data/goody`), and older notes and run configs use those paths;
symlinks there keep them working. Sizes as of 2026-12-02.

Each section ends with how to rebuild. **Irreplaceable** means there is no other copy and
no way to recreate it: back it up before the server or the disk goes away.

---

## 1. Tibetan texts

### The Derge corpus, one file per text

| Path | What | Size |
|---|---|---|
| `derge-kangyur/` | 1,108 EWTS files, D1–D1108 | 125 MB |
| `derge-tengyur/` | 3,356 EWTS files, D1109–D4464 | 255 MB |
| `all_txt/` | symlinks to both folders (4,464 files): the folder most scripts take as "the corpus" | – |
| `esukhia-derge-kangyur/`, `esukhia-derge-tengyur/` | clones of the Esukhia GitHub repos (volume files) the per-text files were split from | – |

The volume → text split had bugs that were fixed in July 2026 (missing continuation
volumes, catalogue volumes glued onto D845 and D4464, unmarked texts hidden inside their
neighbours). **Results computed before 2026-07-30 are incomplete for about 90 texts**; the
details are in [OPEN_ISSUES.md](OPEN_ISSUES.md#corpus).

Rebuild: `scripts/inputs/resplit_derge_corpus.py` from fresh Esukhia clones, then
`verify_derge_split.py` and `recover_unmarked_texts.py` (all in `scripts/inputs/`, with the
volume → text map `corpus_volume_map.json` / `.txt`).

### The platform corpus (what the corpus run uses)

| Path | What | Size |
|---|---|---|
| `texts_derge_corpus_2026-10-05/corpus/` | 4,556 EWTS files: `all_txt` with the 39 longest texts replaced by 131 parts (ids like `D44aq`, `D7a`, `D44_colophon`) | 380 MB |
| `texts_derge_corpus_2026-10-05/split_mapping.json` | split file names → the platform's text ids | 4 KB |

The parts come from the Tibetan team's two Google Drive folders "Kangyur txt split" and
"Tengyur txt split" (Dibhya keeps them; Orna checks). The copies used here were downloaded on
2026-10-05: `Kangyur txt split-*.zip` and `Tengyur txt split-*.zip` on the data root. When a text has
parts, its whole base file is dropped, so the parts must cover all of it.

Rebuild (also after the team corrects the folders): download both folders from Drive as zips, then

    python scripts/inputs/build_platform_corpus.py --base "$PARALLELS_DATA_ROOT/all_txt" \
        --split "Kangyur txt split-....zip" --split "Tengyur txt split-....zip" \
        -o "$PARALLELS_DATA_ROOT/texts_derge_corpus_YYYY-MM-DD" \
        --compare "$PARALLELS_DATA_ROOT/texts_derge_corpus_2026-10-05"

It converts the parts to Unix line ends, re-applies the two hand fixes (D1618a gets its missing
opening folio from D1618.txt; D3077's bare prefix becomes a `{D3077}` marker) where still needed,
stops on file names it cannot read (such as a stray `??`), and warns when a text's parts do not add
up to its base text (`build_report.txt`). On the 2026-10-05 zips it reproduces
`texts_derge_corpus_2026-10-05` byte for byte. A changed corpus needs a new sequence-matching run
(`SEQ`) and a new corpus run, because all offsets refer to the corpus files.

### Pipeline input JSONL

Built from a folder of EWTS files by `scripts/inputs/build_input_jsonl.py` (Unicode via pyewts,
about 1.5 min with 32 workers). Every run builds its own; `run_corpus.sh` does it as its
first stage. The old `archive/derge-both-unicode.jsonl` (July–August runs) is **not** the same text:
for D8, D3790–D3800s, D4016, D4090, D4119 and D4267 it holds more or different text than
`all_txt`, so offsets into `all_txt` fail for about 4–5% of its rows. Do not use it.

### Other Tibetan corpora (one-off studies)

`nyg_*` (Rnying ma rgyud 'bum, Chengdu edition), `rong_zom_*` (Rong zom works),
`bdrc_*` (BDRC OCR e-texts: run sequence matching in character mode, see
[DECISIONS.md](DECISIONS.md#sequence-matching)), `pelliot_*` (Dunhuang), `kt_rz_nyg_corpus`,
`naropa_tilopa_corpus`. The source zips sit next to the extracted folders.

---

## 2. Corpus-run inputs

`scripts/corpus_run/run_corpus.sh` needs these besides the texts:

| Variable | Path | Size | Built by | Time |
|---|---|---|---|---|
| `CORPUS` | `texts_derge_corpus_2026-10-05/corpus` | 380 MB | see §1 | – |
| `SPLIT_MAP` | `texts_derge_corpus_2026-10-05/split_mapping.json` | 4 KB | see §1 | – |
| `SEQ` | `seqmatch_reclassified_2026-11-30/derge_split_all_vs_all.csv` | 1.8 GB | `sequence-matching/run_corpus_seqmatch.sh` (all-vs-all sequence matching, then `reclassify_stock_phrases.py`) | ~12 h on 52 cores |
| `CORPUS_STATS` | `improve/corpus_stats.pkl` | 20 MB | `scripts/inputs/build_corpus_stats.py` over any embedding store of the corpus | minutes |

`SEQ` has 7.5M surface matches over 10.4M text pairs. Its stock-phrase flags were
re-computed on 2026-11-30 (titles shared by two translations are no longer "stock",
translator colophons got their own type), so do not use the 2026-10-07 CSV inside
`archive/zips_2026-10-15`.

---

## 3. Models

| Path | Model | Size | Access |
|---|---|---|---|
| `hf_home/hub/models--Intellexus--Tib-Bi-Dharma-Tibetan-EWTS-v2` | **the Tibetan encoder** of every Tibetan run; revision pinned in `run_pipeline.py` (`4565cce…`) | ~1 GB | **private** Intellexus Hugging Face repo |
| `hf_home/hub/models--Intellexus--Bi-Tib-mbert-v2` | older Tibetan encoder (July 2026), not used now | – | private |
| `hf_cache/hub/models--Qwen--Qwen3-Embedding-8B` | the Sanskrit encoder | 15 GB | public |

Set `HF_HOME=$PARALLELS_DATA_ROOT/hf_home` (Tibetan; `run_corpus.sh` does that by itself) or
`hf_cache` (Sanskrit; `sanskrit/paths.py` does that by itself) and `HF_HUB_OFFLINE=1`.

**Irreplaceable:** if the Intellexus HF repo were ever removed, `hf_home` holds the only copy of the
pinned encoder weights. Copy that model folder somewhere safe.

---

## 4. Labels

**Never commit any of these to git.** Two kinds exist, and they are not equally reliable:

- **Scholar labels**: made by the Tibetan and Sanskrit scholars. These are the ground
  truth.
- **LLM-judged labels**: made by Claude judges during development (July–October 2026). They
  were used to compare settings, never at runtime. Different judging batches disagree
  (the same population judged 58% vs 30% semantic), so treat any precision figure based
  on them as ±0.15.

### Scholar labels

| Path | What |
|---|---|
| `scholar_labels_dataset_2026-10-15/` | **The register of every scholar-labelled parallel**: 385 units from sources A–E and G–J. `scholar_parallels_unified.csv` (one row per judged unit), per-source CSVs `A_…` to `J_…` (source F, Dorji's 200 stock-phrase marks, is only in `F_…csv`: they label phrases, not parallels), `raw_sources/` (the returned docx/xlsx files), README. 470 MB with raw sources |
| `scholar_returns_2026-12-01/` | the two workbooks returned in November (Shanshan Jia, grammar; Yadi Qu, siddhi), already appended as sources I and J |
| `repo_local_files_2026-12-02/scripts/data/gold_d829_d106.csv` | the D829 ↔ D106 gold sheet as `scripts/tools/eval_gold.py` reads it (`--gold`); the same 46 pairs are source A of the register |
| `section in D106 compared with D829, old translation and commentaries.xlsx` | Jingyi's multi-witness comparative sheet (source G) |

The sources:

| Source | Labels | By |
|---|---|---|
| A | D829 ↔ D106 gold sheet: 46 hand-aligned passage pairs | Jingyi |
| B, C | line-level row reviews of 2026-10-02/04 (D829 ↔ D106; D1127 ↔ D2644) and cross-row links | Jingyi; Orna + Dorji |
| D | 40 D829 ↔ D106 regions judged genuine / false | Jingyi |
| E | 31 Theg tshul matches flagged false | Orna |
| F | 200 stock-phrase marks (negatives) | Dorji |
| G | commentary pairs from the comparative sheet | Jingyi |
| H, I | Sanskrit Abhidharma (15) and grammar (45) rows | Shanshan Jia |
| J | Sanskrit siddhi rows (30) | Yadi Qu |

**The register is append-only.** `build_dataset.py` can no longer rebuild it: its inputs
were deleted on 2026-10-17. Add a new review round with a small idempotent script like
`add_sources_I_J_returns_2026-11-06.py`, and back up the folder first. A backup from
2026-12-02 sits next to it (`….bak_2026-12-02`).

**Irreplaceable:** the whole folder. A zip of the 2026-10-15 state is next to it, but it
is missing sources H–J.

Also hard to replace: `texts_derge_corpus_2026-10-05/` holds two hand fixes (§1); its only
other copy is the zip in `archive/zips_2026-10-15/`.

### LLM-judged labels (calibration only)

| Path | What |
|---|---|
| `improve/datasets/eval2_330.csv` | 330 pairs, 4-way (semantic / formulaic / lexical / unrelated). **Irreplaceable**: the only surviving copy of the July audit set |
| `improve/datasets/eval600.csv` | 600 D829 ↔ D106 pairs (August) |
| `improve/datasets/big1000.csv`, `jingyi40.csv`, `nygb120.csv`, `zones_judged270.csv`, … | other judged sets of the September study |
| `judged_labels_2026-09-30/` | raw judge outputs of that study |

---

## 5. Run outputs

### Corpus run (the platform data)

`corpus_run_2026-11-30/` (62 GB). It keeps `output/` (37 GB), the embedding store
(`embedding/`, 23 GB, reusable for one-vs-corpus queries), `segmentation/`, the offsets
lookup `segment_char_offsets.csv` and the logs. The boost and zone intermediates (401 GB)
were deleted on 2026-12-02. Every stage in `state/` is marked done, so a new run needs a new
folder.

| `output/` file | Rows | What |
|---|---|---|
| `rows.csv` | 10,608,201 | semantic rows (aligned, refined, re-cut), ids + char offsets, no text |
| `rows_near_quote.csv` | 1,251,422 | near-quote rows |
| `rows_surface.csv` | 882,290 | rows routed to the surface layer |
| `zones.csv` | 10,198,770 | zones with strength and A/B/C tier |
| `merged_matches.csv`, `merged_members.csv` | 10,621,174 parallels | semantic rows and surface matches that continue each other, joined (the platform's merged layer) |
| `ranked_scores.csv` | 312.6M | ranker scores of every detected pair (28 GB) |
| `run_config.yaml`, `split_mapping.json` | – | the settings and id map the run used |

Delivered as `platform_delivery_2026-12-02/` (4 zips + README, 2.2 GB) to the Google Drive
folder "Parallels data for the platform 2026-12-02", shared with Nimrod. The README there
explains every column to the platform team.

Rebuild: `scripts/corpus_run/run_corpus.sh` with the §2 inputs, in a **new** run folder, in the background:

```bash
P=$PARALLELS_DATA_ROOT
PARALLELS_DATA_ROOT=$P CORPUS=$P/texts_derge_corpus_2026-10-05/corpus \
  SEQ=$P/seqmatch_reclassified_2026-11-30/derge_split_all_vs_all.csv \
  CORPUS_STATS=$P/improve/corpus_stats.pkl SPLIT_MAP=$P/texts_derge_corpus_2026-10-05/split_mapping.json \
  GPU=<free> EMB_GPUS="<free> [<free>]" PY=$(which python) \
  setsid nohup scripts/corpus_run/run_corpus.sh $P/corpus_run_<date> > $P/corpus_run_<date>.launcher.out 2>&1 &
```

Try it on a few dozen texts first (`FILES=list.txt`, ~10 min). The December run took 47 h on
one 3090 plus 20–32 CPU workers, ~10 h of which went to slow paths fixed since: expect
35–40 h. Peak disk 462 GB (delete `boosted/`, `zone_work/`, `tmp/` once `output/` is
complete), RAM: keep 100+ GB free. See the launcher header and [SERVER.md](SERVER.md).

Older corpus outputs: `archive/zips_2026-10-15/` (the October run: semantic "noseq" layer,
sequence matching of 2026-10-07, texts) and `archive/merged_matches_2026-11-30/` (merged layer
built from the October data); both are superseded by the December run.

### Tibetan text-pair studies (scholar deliverables)

| Path | Pair(s) | Notes |
|---|---|---|
| `pairs_2026-11-16/d3319_d3454/` | D3319 ↔ D3454 | Orna's one-sided-marking case; xlsx with wrap text |
| `pairs_2026-11-01/d1184_d1190/` | D1184 ↔ D1190 | segmentation and offsets aligned with the platform; rows labelled with their platform status; `relaxed/` variant |
| `orna_2026-11-30/` | D3319 vs D3454 corpus-wide | answer to Orna's point 3 (Nov 30) |
| `archive/refine_2026-10-02/`, `archive/deliverables_2026-*` | D829 ↔ D106, D1127 ↔ D2644, D1184 ↔ D1190 | the deliverables of the September and October row reviews |
| `kunjing_pad_dkar_2026-11-02/` | Pad dkar commentary vs Kangyur, Tengyur, NyGB | deliverables only (store deleted); **not sent yet** |
| `bampo_study_2026-11-11/` | – | śloka / bam po length study for Orna (sent) |

### Sanskrit runs

| Path | Texts | Code |
|---|---|---|
| `harunaga_texts_2026-11-10/` | Jñānaśrīmitra × Ratnākaraśānti (Harunaga) | `sanskrit/run_jr.py` |
| `skt_v4_rerun_2026-12-01/` | siddhi (Yadi) and grammar + Abhidharma (Shanshan), v4 segmentation | `sanskrit/pipeline.py` (was `run_v4.py`) |
| `shanshan_texts_2026-10-20/`, `skt_texts_2026-10-29/` | the same texts, raw inputs + the October runs | raw texts in `raw/` |
| `skt_segmentation/{data,out}` | GRETIL texts and outputs of the September runs (KV × AKVy, pramāṇa corpus) | `sanskrit/` older drivers |
| `kv_akvy_parallels/`, `kir_np_parallels/`, `sutra_3.4.21/` | September pair runs and the sūtra 3.4.21 stack | `sanskrit/` older drivers |

---

## 6. Other files

| Path | What |
|---|---|
| `Intellectual Ecosystem Database.xlsx` | IED (colophon database); `derge_split_4digit_share/` maps corpus ids to IED's zero-padded numbers, with a README on the letter-suffix differences |
| `repo_local_files_2026-12-02/` | files that sat untracked in the repo until 2026-12-02 (gold sheet, old experiment yamls, segmented texts, a deck); README inside |
| `archive/` | superseded outputs, proofs of concept, one-off scripts and loose texts of 2026; nothing current reads them |

Outside the data root, in `/media/eimtest/data/goody`: `claude_scratch/` (scratch of the Claude
Code sessions, not needed by anything), the Python envs, and unrelated projects (SCULPT, TOFU,
fMRI, podcast, `used-vs-present`, …).
