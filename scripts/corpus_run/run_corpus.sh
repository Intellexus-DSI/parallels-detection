#!/bin/bash
# Corpus-scale semantic run (all texts against all), the corpus path of the production
# pair pipeline. Everything is written under ROOT; nothing goes to the repo or the root disk.
# Settings: ROOT/config.yaml, written at the first start from configs/corpus.yaml on top of
# configs/production.yaml; every threshold below is read from it (edit it before a stage to
# change this run only).
#
#   CORPUS=/path/to/ewts_txt SEQ=/path/to/seqmatch.csv scripts/corpus_run/run_corpus.sh ROOT
#
# Required environment:
#   CORPUS      directory of EWTS .txt corpus files ({file_id}.txt); offsets refer to these
#   SEQ         sequence-matching CSV over the SAME files — the surface channel. Build it with
#               sequence-matching/run_corpus_seqmatch.sh (run.py all-vs-all + stock-phrase
#               reclassification; ~12 h on 52 cores for the Derge corpus)
#   CORPUS_STATS  syllable statistics pickle for fast_pair_rank / row_refine. Build it with
#               scripts/inputs/build_corpus_stats.py from an embedding store (e.g. a previous run's
#               ROOT/embedding/embeddings_by_line)
# Optional:
#   FILES       list of file ids (one per line) to run on a subset (smoke tests)
#   SPLIT_MAP   split_mapping.json (surface file names of split texts -> ids) for merge_matches
#   EMB_GPUS    GPUs for embedding workers, e.g. "1 2"        (default: "$GPU")
#   GPU         GPU for detection, boost, align, refine        (REQUIRED: a free one, see nvidia-smi)
#   GPU_JOBS    concurrent re-cuts on the GPU in refine          (default 3; ~2.5 GB each)
#   ALIGN_JOBS  zone_align shards at a time (CPU only with the bigram store) (default 16)
#   REFINE_JOBS refine shards at a time (row_refine on CPU)     (default 12)
#   RECUT_GPUS  re-cut slots per GPU, e.g. "2:6,3:5" (default: GPU_JOBS on GPU)
#   CPU_WORKERS rank+zones shards at a time                    (default 20)
#   PART_JOBS   partition processes                            (default 12)
#   ZONE_SHARDS zone-work shards (by text pair)                (default 512)
#   BOOST_SHARDS boost shards (each loads the whole corpus embeddings) (default 16)
#   BOOST_DEVICE cuda | cpu: where boost chains. Chaining is one tiny dot product per
#               step: CPU torch is 2.4x faster per step than a GPU round trip and output
#               is identical (2026-11-30, 30k-row check), and needs no GPU memory, so
#               several shards can run at once                 (default cuda)
#   BOOST_JOBS  boost shards at a time; cuda: 1 (each holds 11.5 GB of embeddings on
#               the GPU), cpu: ~6 (each ~20 GB RAM)            (default 1)
#   PY          python (default: python on PATH; eimtest server: /opt/anaconda3/envs/torch_env/bin/python)
#   HF_HOME     HF cache holding the encoder (default $PARALLELS_DATA_ROOT/hf_home when that is set;
#               eimtest server: /media/eimtest/data/goody/parallels_handover/hf_home). The run is offline: cache it first
#   KEEP_CHUNKS 1 = keep detection chunks after boost          (default 0: deleted, ~200 GB)
#
# Stages (each resumes: state/<stage>.done; a failed stage stops the run, rerun to resume):
#   input       build_input_jsonl.py: EWTS -> Unicode input.jsonl (natural file order)
#   segment     run_pipeline --stage segmentation (regex, exclusive, 7-25 syllables)
#   embed       embed_shards.py split/work (one worker per EMB_GPUS)/meta: per-line store
#   detect      run_pipeline --stage detection (chunks of 200k rows)
#   boost       shard_boost.py --output-dir: chaining, one boosted file per shard
#   lookup      add_char_offsets.py build: segment -> char span in the corpus files
#   seqindex    seq_exclude.py index SEQ
#   fit         corpus_zone_driver fit: template statistic over all boosted pairs
#   partition   corpus_zone_driver partition, surface rule (surface.coverage), no pair floor
#   cpu         rank + anchored zones (CPU pool)
#   align       zone_align (GPU pool: merged beads encode bigrams; gates route near-quotes)
#   refine      row_refine + row_recut with char offsets (GPU pool)
#   enrich      enrichers on the rows (template, mapping type, semantic tier, ...)
#   merge       output/: rows.csv (semantic), rows_near_quote.csv, rows_surface.csv, zones.csv,
#               ranked_scores.csv — text-free, char offsets into CORPUS
#   flags       flag_rows.py: stock_phrase / mantra / stock_phrase_type on the three rows files
#               (titles, homages, colophons, chapter endings, stock formulas, mantras)
#   merged      merge_matches.py: output/merged_matches.csv + merged_members.csv (whole
#               parallels from semantic rows + surface matches, for the platform; flagged
#               rows only bridge)
set -uo pipefail
[ $# -eq 1 ] || { sed -n '2,/^set -/p' "$0" | grep "^#"; exit 2; }
ROOT=$(mkdir -p "$1" && readlink -f "$1")
: "${CORPUS:?set CORPUS (EWTS .txt dir)}" "${SEQ:?set SEQ (sequence-matching CSV)}"
: "${CORPUS_STATS:?set CORPUS_STATS (corpus statistics pickle)}"
CORPUS=$(readlink -f "$CORPUS"); SEQ=$(readlink -f "$SEQ"); CORPUS_STATS=$(readlink -f "$CORPUS_STATS")
FILES=${FILES:-}; SPLIT_MAP=${SPLIT_MAP:-}
: "${GPU:?set GPU= to a free GPU (check nvidia-smi; the server is shared)}"
EMB_GPUS=${EMB_GPUS:-$GPU}; GPU_JOBS=${GPU_JOBS:-3}
CPU_WORKERS=${CPU_WORKERS:-20}; PART_JOBS=${PART_JOBS:-12}
ZONE_SHARDS=${ZONE_SHARDS:-512}; BOOST_SHARDS=${BOOST_SHARDS:-16}; KEEP_CHUNKS=${KEEP_CHUNKS:-0}
BOOST_DEVICE=${BOOST_DEVICE:-cuda}; BOOST_JOBS=${BOOST_JOBS:-1}
ALIGN_JOBS=${ALIGN_JOBS:-16}; REFINE_JOBS=${REFINE_JOBS:-12}; RECUT_GPUS=${RECUT_GPUS:-}
PY=${PY:-python}
if [ -z "${HF_HOME:-}" ] && [ -n "${PARALLELS_DATA_ROOT:-}" ]; then export HF_HOME=$PARALLELS_DATA_ROOT/hf_home; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# numpy asks for transparent huge pages on big arrays; on a fragmented shared box every
# such allocation stalls in kernel compaction (2026-11-30: 80 MB took 42 s, detection
# spent an hour loading). Plain pages are as fast here and never stall.
export NUMPY_MADVISE_HUGEPAGE=0
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)

ST=$ROOT/state; LG=$ROOT/logs; OUT=$ROOT/output; ZW=$ROOT/zone_work
SEG=$ROOT/segmentation/exclusive/Full_Files/All_Segments.csv
EMB=$ROOT/embedding/embeddings_by_line
DET=$ROOT/detection; BOOSTED=$ROOT/boosted
LOOKUP=$ROOT/segment_char_offsets.csv; IDX=$ROOT/seq_index.pkl; TEMPLATE=$ROOT/template_df.pkl
mkdir -p "$ST" "$LG" "$OUT" "$ROOT/tmp"
export TMPDIR=$ROOT/tmp
# pyshim/sitecustomize.py hides an incompatible triton (torch_env) in every child process
export PYTHONPATH=$REPO/pyshim${PYTHONPATH:+:$PYTHONPATH}
cd "$REPO"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LG/run.log"; }
stage() {   # stage NAME CMD...: skip when done, log to logs/NAME.log, stop the run on failure
    local name=$1; shift
    if [ -e "$ST/$name.done" ]; then log "skip $name (done)"; return 0; fi
    log "start $name"
    local t0=$SECONDS
    "$@" >> "$LG/$name.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then log "FAILED $name (exit $rc), see $LG/$name.log"; exit $rc; fi
    touch "$ST/$name.done"
    log "done $name ($(( (SECONDS - t0) / 60 )) min)"
}

# ---- run config (written once; edit ROOT/config.yaml before a stage to change it) ----
if [ ! -s "$ROOT/config.yaml" ]; then
    { echo "# written by scripts/corpus_run/run_corpus.sh $(date +%F): configs/corpus.yaml on top of"
      echo "# configs/production.yaml, environment filled in. Every setting of this run is here."
      RUN_DIR=$ROOT CORPUS=$CORPUS SEQ=$SEQ CORPUS_STATS=$CORPUS_STATS \
          $PY run_pipeline.py --config configs/corpus.yaml --print-config
    } > "$ROOT/config.yaml.part" && mv "$ROOT/config.yaml.part" "$ROOT/config.yaml" \
        || { echo "could not write $ROOT/config.yaml"; exit 1; }
fi
cfg() { $PY run_pipeline.py --config "$ROOT/config.yaml" "$@"; }
MODEL=$(cfg --get embedding.model) && STOCK=$REPO/$(cfg --get post.rank.stock) \
    && COVERAGE=$(cfg --get surface.coverage) && BOOST_ARGS=($(cfg --print-args boost)) \
    || { echo "cannot read settings from $ROOT/config.yaml"; exit 1; }

log "run start: ROOT=$ROOT CORPUS=$CORPUS SEQ=$SEQ GPU=$GPU EMB_GPUS='$EMB_GPUS' ${FILES:+FILES=$FILES}"
[ -d "$CORPUS" ] || { log "no CORPUS dir $CORPUS"; exit 1; }
[ -s "$SEQ" ] || { log "no SEQ file $SEQ"; exit 1; }
[ -s "$CORPUS_STATS" ] || { log "no CORPUS_STATS file $CORPUS_STATS"; exit 1; }

stage input $PY scripts/inputs/build_input_jsonl.py "$CORPUS" -o "$ROOT/input.jsonl" ${FILES:+--files "$FILES"}
stage segment $PY run_pipeline.py --config "$ROOT/config.yaml" --stage segmentation

embed() {
    [ -d "$EMB/pending" ] || $PY scripts/corpus_run/embed_shards.py split "$SEG" "$EMB" || return 1
    local pids=()
    for g in $EMB_GPUS; do
        CUDA_VISIBLE_DEVICES=$g $PY scripts/corpus_run/embed_shards.py work "$EMB" --device cuda --batch 256 \
            --model "$MODEL" --steal-after 3600 > "$LG/embed_gpu$g.log" 2>&1 &
        pids+=($!)
    done
    local rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    [ $rc -eq 0 ] || return 1
    $PY scripts/corpus_run/embed_shards.py meta "$EMB" --model "$MODEL" | tee /dev/stderr | grep -q " 0 pending"
}
stage embed embed

export CUDA_VISIBLE_DEVICES=$GPU
stage detect $PY run_pipeline.py --config "$ROOT/config.yaml" --stage detection

boost() {
    shopt -s nullglob
    local chunks=("$DET"/parallels_[0-9]*.csv)
    [ ${#chunks[@]} -gt 0 ] || { echo "no detection chunks in $DET"; return 1; }
    # one thread per CPU job: the chain step is a 768-d dot product, extra threads only contend
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    $PY scripts/corpus_run/shard_boost.py "${chunks[@]}" --output-dir "$BOOSTED" --workdir "$ROOT/boost_work" \
        --shards "$BOOST_SHARDS" --jobs "$BOOST_JOBS" \
        -- --data-dir "$EMB" "${BOOST_ARGS[@]}" --device "$BOOST_DEVICE" || return 1
    [ "$KEEP_CHUNKS" = 1 ] || rm -f "${chunks[@]}"
}
stage boost boost
shopt -s nullglob
PAIRS=("$BOOSTED"/parallels_boosted_[0-9]*.csv)
[ ${#PAIRS[@]} -gt 0 ] || { log "no boosted pairs in $BOOSTED"; exit 1; }

stage lookup $PY scripts/post/add_char_offsets.py build --segments "$SEG" --corpus "$CORPUS" --out "$LOOKUP"
stage seqindex $PY scripts/post/seq_exclude.py index "$SEQ" -o "$IDX"
stage fit $PY scripts/corpus_run/corpus_zone_driver.py fit "${PAIRS[@]}" -o "$TEMPLATE"
stage partition $PY scripts/corpus_run/corpus_zone_driver.py partition "${PAIRS[@]}" --workdir "$ZW" \
    --shards "$ZONE_SHARDS" --jobs "$PART_JOBS" --min-pair-rows 1 \
    --exclude-index "$IDX" --offsets "$LOOKUP" --coverage "$COVERAGE"

# rank, zones, align, refine and re-cut settings: the driver reads them from --config
ZARGS=(--workdir "$ZW" --config "$ROOT/config.yaml" --embeddings "$EMB" --corpus-stats "$CORPUS_STATS"
       --stock "$STOCK")
ALIGN="--merge-device cuda --merge-store"
# --merge-store: zone_align reads the bigram embeddings embed_bigrams.py wrote into the store
# (stage `bigrams`) instead of re-encoding ~150k per shard (2026-12-01: ~16 min of GPU per
# shard, ~68 h for 512 shards; the whole corpus has ~3.8M bigrams, ~2 h once)
gpu_stage() {   # a shared GPU can OOM a few shards: finished shards are kept, retry with fewer jobs
    local name=$1; shift
    local jobs=$GPU_JOBS
    for attempt in 1 2 3; do
        [ -e "$ST/$name.done" ] && return 0
        ( stage "$name" "$@" --gpu-jobs "$jobs" ) && return 0
        [ $attempt -eq 3 ] && exit 1
        jobs=$(( jobs > 1 ? jobs - 1 : 1 )); log "retrying $name with $jobs GPU jobs"
    done
}
stage cpu env OMP_NUM_THREADS=1 $PY scripts/corpus_run/corpus_zone_driver.py cpu "${ZARGS[@]}" \
    --workers "$CPU_WORKERS" --min-pair-rows 1 --skip-align
stage bigrams $PY scripts/corpus_run/embed_bigrams.py "$EMB" --model "$MODEL" --device cuda
gpu_stage align $PY scripts/corpus_run/corpus_zone_driver.py align "${ZARGS[@]}" --align-args "$ALIGN" \
    --cpu-jobs "$ALIGN_JOBS"
gpu_stage refine $PY scripts/corpus_run/corpus_zone_driver.py refine "${ZARGS[@]}" --offsets "$LOOKUP" --cpu-jobs "$REFINE_JOBS" \
    ${RECUT_GPUS:+--recut-gpus "$RECUT_GPUS"} \
    --corpus "$CORPUS" --recut-args "--device cuda"
stage enrich $PY scripts/corpus_run/corpus_zone_driver.py enrich --workdir "$ZW" --config "$ROOT/config.yaml" \
    --template-index "$TEMPLATE" --jobs 16
stage merge $PY scripts/corpus_run/corpus_zone_driver.py merge --workdir "$ZW" -o "$OUT" --offsets "$LOOKUP" \
    --exclude-index "$IDX" --coverage "$COVERAGE"
trim() {    # spans end at the aligned clauses, not at the segment edges
    for f in rows rows_near_quote rows_surface; do
        $PY scripts/post/trim_spans.py "$OUT/$f.csv" --segments "$SEG" --offsets "$LOOKUP" --corpus "$CORPUS" \
            -o "$OUT/$f.csv" --jobs "$CPU_WORKERS" || return 1
    done
}
stage trim trim
flags() {   # frame / stock-phrase / mantra flags on the semantic rows, as the surface layer has them
    for f in rows rows_near_quote rows_surface; do
        $PY scripts/post/flag_rows.py "$OUT/$f.csv" --corpus "$CORPUS" -o "$OUT/$f.csv" --jobs "$CPU_WORKERS" || return 1
    done
}
stage flags flags
stage merged $PY scripts/corpus_run/merge_matches.py --semantic "$OUT/rows.csv" --surface "$SEQ" \
    ${SPLIT_MAP:+--split-mapping "$SPLIT_MAP"} -o "$OUT/merged_matches.csv" \
    --members "$OUT/merged_members.csv" --shards 128
[ -n "$SPLIT_MAP" ] && cp "$SPLIT_MAP" "$OUT/"
cp "$ROOT/config.yaml" "$OUT/run_config.yaml"
log "run complete: outputs in $OUT"
ls -la "$OUT" | tee -a "$LG/run.log"
