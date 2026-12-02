#!/bin/bash
# Corpus-scale semantic run (all texts against all), the corpus path of the production
# pair pipeline. Everything is written under ROOT; nothing goes to the repo or the root disk.
#
#   CORPUS=/path/to/ewts_txt SEQ=/path/to/seqmatch.csv scripts/run_corpus.sh ROOT
#
# Required environment:
#   CORPUS      directory of EWTS .txt corpus files ({file_id}.txt); offsets refer to these
#   SEQ         sequence-matching CSV over the SAME files — the surface channel. Build it with
#               sequence-matching/run_corpus_seqmatch.sh (run.py all-vs-all + stock-phrase
#               reclassification; ~12 h on 52 cores for the Derge corpus)
#   CORPUS_STATS  syllable statistics pickle for fast_pair_rank / row_refine. Build it with
#               scripts/build_corpus_stats.py from an embedding store (e.g. a previous run's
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
#   detect      run_pipeline --stage detection (threshold 0.75, per-text cap 10, string gate
#               OFF, chunks of 200k rows)
#   boost       shard_boost.py --output-dir: chaining 0.73, one boosted file per shard
#   lookup      add_char_offsets.py build: segment -> char span in the corpus files
#   seqindex    seq_exclude.py index SEQ
#   fit         corpus_zone_driver fit: template statistic over all boosted pairs
#   partition   corpus_zone_driver partition, surface rule coverage 0.5, no pair floor
#   cpu         rank + anchored zones (CPU pool)
#   align       zone_align (GPU pool: merged beads encode bigrams; gates route near-quotes)
#   refine      row_refine + row_recut with char offsets (GPU pool)
#   enrich      enrichers on the rows (template, mapping type, semantic tier, ...)
#   merge       output/: rows.csv (semantic), rows_near_quote.csv, rows_surface.csv, zones.csv,
#               ranked_scores.csv — text-free, char offsets into CORPUS
#   merged      merge_matches.py: output/merged_matches.csv + merged_members.csv (whole
#               parallels from semantic rows + surface matches, for the platform)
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
REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
MODEL=Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2
STOCK=$REPO/sequence-matching/stock_phrase_prefixes.txt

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
if [ ! -s "$ROOT/config.yaml" ]; then cat > "$ROOT/config.yaml" <<EOF
# written by scripts/run_corpus.sh $(date +%F) — corpus run, production settings
final_output_dir: null
segmentation:
  input_file: $ROOT/input.jsonl
  output_dir: $ROOT/segmentation
  engine: regex
  min_syllables: 7
  max_syllables: 25
  use_overlapping: false
  remove_spaces: true
  workers: 32
embedding:
  model: $MODEL
detection:
  data_dir: $EMB
  output_path: $DET/parallels.csv
  threshold: 0.75
  batch_size: 100000          # files per batch: the whole corpus in one GPU index
  skip_identical: true
  max_matches_per_segment: 0
  matches_per_file_pair: 10   # Goody 2026-11-30: keep (258M pairs / 194 GB in October)
  min_norm_lev: 0.0           # string gate off: near-quotes reach the zones, zone_align routes them
  min_match_syl: 10
  formulaic_max_files: 0
  strategy: threshold
  format: csv
  device: cuda
  max_lines_per_file: 200000  # never 0 at corpus scale (buffers every match in RAM)
boost:
  chain_threshold: 0.73
  window_threshold: 0.0
enriching:
  enrichers:
    - {name: wylie_levenshtein, enabled: true, params: {}}
    - {name: template, enabled: true, params: {min_df: 8, min_coverage: 0.55}}
    - name: mapping_type
      enabled: true
      params: {overlap_textual: 0.55, overlap_semantic: 0.40, cov_textual: 0.50,
               cov_semantic: 0.35, norm_lev_textual: 0.30}
    - name: semantic_tier
      enabled: true
      params: {jaccard_a: 0.30, min_syl_a: 10, jaccard_c: 0.55, norm_lev_c: 0.30, cov_c: 0.50}
# for the record — the zone driver passes these as flags (see the launcher):
#   surface coverage 0.5; zone_align tau 0.65, gates route (min_norm_lev 0.55, lemma run 5,
#   vocab 0.6), merged beads extend (pen 0.02/0.05, fill floor 0.75); recut window 10, margin 0.02
EOF
fi

log "run start: ROOT=$ROOT CORPUS=$CORPUS SEQ=$SEQ GPU=$GPU EMB_GPUS='$EMB_GPUS' ${FILES:+FILES=$FILES}"
[ -d "$CORPUS" ] || { log "no CORPUS dir $CORPUS"; exit 1; }
[ -s "$SEQ" ] || { log "no SEQ file $SEQ"; exit 1; }
[ -s "$CORPUS_STATS" ] || { log "no CORPUS_STATS file $CORPUS_STATS"; exit 1; }

stage input $PY scripts/build_input_jsonl.py "$CORPUS" -o "$ROOT/input.jsonl" ${FILES:+--files "$FILES"}
stage segment $PY run_pipeline.py --config "$ROOT/config.yaml" --stage segmentation

embed() {
    [ -d "$EMB/pending" ] || $PY scripts/embed_shards.py split "$SEG" "$EMB" || return 1
    local pids=()
    for g in $EMB_GPUS; do
        CUDA_VISIBLE_DEVICES=$g $PY scripts/embed_shards.py work "$EMB" --device cuda --batch 256 \
            --model "$MODEL" --steal-after 3600 > "$LG/embed_gpu$g.log" 2>&1 &
        pids+=($!)
    done
    local rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    [ $rc -eq 0 ] || return 1
    $PY scripts/embed_shards.py meta "$EMB" --model "$MODEL" | tee /dev/stderr | grep -q " 0 pending"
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
    $PY scripts/shard_boost.py "${chunks[@]}" --output-dir "$BOOSTED" --workdir "$ROOT/boost_work" \
        --shards "$BOOST_SHARDS" --jobs "$BOOST_JOBS" \
        -- --data-dir "$EMB" --chain-threshold 0.73 --window-threshold 0 \
        --threshold 0.75 --min-norm-lev 0.0 --min-match-syl 10 --min-match-syl-verse 0 \
        --formulaic-max-files 0 --model "$MODEL" --device "$BOOST_DEVICE" || return 1
    [ "$KEEP_CHUNKS" = 1 ] || rm -f "${chunks[@]}"
}
stage boost boost
shopt -s nullglob
PAIRS=("$BOOSTED"/parallels_boosted_[0-9]*.csv)
[ ${#PAIRS[@]} -gt 0 ] || { log "no boosted pairs in $BOOSTED"; exit 1; }

stage lookup $PY scripts/add_char_offsets.py build --segments "$SEG" --corpus "$CORPUS" --out "$LOOKUP"
stage seqindex $PY scripts/seq_exclude.py index "$SEQ" -o "$IDX"
stage fit $PY scripts/corpus_zone_driver.py fit "${PAIRS[@]}" -o "$TEMPLATE"
stage partition $PY scripts/corpus_zone_driver.py partition "${PAIRS[@]}" --workdir "$ZW" \
    --shards "$ZONE_SHARDS" --jobs "$PART_JOBS" --min-pair-rows 1 \
    --exclude-index "$IDX" --offsets "$LOOKUP" --coverage 0.5

ZARGS=(--workdir "$ZW" --embeddings "$EMB" --corpus-stats "$CORPUS_STATS" --stock "$STOCK")
ALIGN="--tau 0.65 --min-norm-lev 0.55 --gate-mode route --min-zone-strength 0.25 --keep-top-zones 5 \
--min-zone-excl 0.2 --lemma-run 5 --max-vocab-overlap 0.6 --local-dedup-window 30 \
--merge-model $MODEL --merge-mode extend --merge-pen 0.02 --merge-pen2 0.05 --fill-floor 0.75 --merge-device cuda \
--merge-store"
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
stage cpu env OMP_NUM_THREADS=1 $PY scripts/corpus_zone_driver.py cpu "${ZARGS[@]}" \
    --workers "$CPU_WORKERS" --min-pair-rows 1 --skip-align
stage bigrams $PY scripts/embed_bigrams.py "$EMB" --model "$MODEL" --device cuda
gpu_stage align $PY scripts/corpus_zone_driver.py align "${ZARGS[@]}" --align-args "$ALIGN" \
    --cpu-jobs "$ALIGN_JOBS"
gpu_stage refine $PY scripts/corpus_zone_driver.py refine "${ZARGS[@]}" --offsets "$LOOKUP" --cpu-jobs "$REFINE_JOBS" \
    ${RECUT_GPUS:+--recut-gpus "$RECUT_GPUS"} \
    --corpus "$CORPUS" --model "$MODEL" --recut-args "--window 10 --margin 0.02 --min-syl 4 --device cuda"
stage enrich $PY scripts/corpus_zone_driver.py enrich --workdir "$ZW" --config "$ROOT/config.yaml" \
    --template-index "$TEMPLATE" --jobs 16
stage merge $PY scripts/corpus_zone_driver.py merge --workdir "$ZW" -o "$OUT" --offsets "$LOOKUP" \
    --exclude-index "$IDX" --coverage 0.5
stage merged $PY scripts/merge_matches.py --semantic "$OUT/rows.csv" --surface "$SEQ" \
    ${SPLIT_MAP:+--split-mapping "$SPLIT_MAP"} -o "$OUT/merged_matches.csv" \
    --members "$OUT/merged_members.csv" --shards 128
[ -n "$SPLIT_MAP" ] && cp "$SPLIT_MAP" "$OUT/"
cp "$ROOT/config.yaml" "$OUT/run_config.yaml"
log "run complete: outputs in $OUT"
ls -la "$OUT" | tee -a "$LG/run.log"
