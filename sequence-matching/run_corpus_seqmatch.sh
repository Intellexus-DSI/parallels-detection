#!/usr/bin/env bash
# Corpus-wide surface layer: sequence matching all-vs-all over a folder of EWTS texts,
# then the current stock-phrase rules. The result is run_corpus.sh's SEQ= input.
#
#   CORPUS=/path/to/corpus  [WORKERS=52]  [PY=python]  sequence-matching/run_corpus_seqmatch.sh ROOT
#
#   CORPUS   folder of {File_ID}.txt EWTS texts (the corpus run's CORPUS=; 2026-11-30:
#            $PARALLELS_DATA_ROOT/texts_derge_corpus_2026-10-05/corpus, 4,556 texts)
#   ROOT     output folder (on the data disk): ROOT/config.yaml (written here),
#            ROOT/all_vs_all.csv (raw run.py output), ROOT/all_vs_all.done (resume log),
#            ROOT/derge_split_all_vs_all.csv  <- final, stock flags re-applied (SEQ=)
#
# Parameters are config.yaml's (seed mode, syllables, k=5, max_gap 10, extend 50,
# max_kmer_hits 3, min score 10, stock-phrase detection on): the same as the 2026-08-02 and
# 2026-10-07 Derge runs. 2026-10-07: 10.4M text pairs, 7.54M matches, ~12 h on 52 cores,
# 1.9 GB CSV. Rerun the same command to resume after a stop (done log; the CSV tail is
# truncated to the last finished pair). The final step (reclassify_stock_phrases.py) is
# what produced $PARALLELS_DATA_ROOT/seqmatch_reclassified_2026-11-30 from the 2026-10-07 output.
set -euo pipefail
ROOT=${1:?usage: CORPUS=... $0 ROOT}
: "${CORPUS:?set CORPUS to the folder of EWTS .txt texts}"
WORKERS=${WORKERS:-52}
PY=${PY:-python}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT/tmp"
ROOT=$(cd "$ROOT" && pwd)
CORPUS=$(cd "$CORPUS" && pwd)
export TMPDIR="$ROOT/tmp"

cat > "$ROOT/config.yaml" <<EOF
algorithm:
  match_score: 1.0
  mismatch_score: -1.2
  open_gap_score: -0.6
  extend_gap_score: -3.5
  min_score: 10.0
  max_iterations: 100
seeding:
  k: 5
  max_gap: 10
  extend: 50
  max_kmer_hits: 3
preprocessing:
  strip_chars: "\\\\_"
  token_mode: syllable
input:
  dir: "$CORPUS"
output:
  stock_phrase_detection: true
  write_docx: false
  incremental_csv: true
  path: "$ROOT/all_vs_all.csv"
  progress_path: "$ROOT/all_vs_all_progress.txt"
  done_log: "$ROOT/all_vs_all.done"
parallel:
  workers: $WORKERS
EOF

cd "$HERE"
if [ ! -f "$ROOT/match.ok" ]; then
  RESUME=""; [ -s "$ROOT/all_vs_all.done" ] && RESUME="--resume"
  echo "[$(date '+%F %T')] match $RESUME (git $(git rev-parse --short HEAD))"
  "$PY" run.py --config "$ROOT/config.yaml" --mode seed --workers "$WORKERS" $RESUME
  touch "$ROOT/match.ok"
fi
echo "[$(date '+%F %T')] reclassify stock phrases"
"$PY" scripts/reclassify_stock_phrases.py "$ROOT/all_vs_all.csv" -o "$ROOT/derge_split_all_vs_all.csv"
echo "[$(date '+%F %T')] done: SEQ=$ROOT/derge_split_all_vs_all.csv"
