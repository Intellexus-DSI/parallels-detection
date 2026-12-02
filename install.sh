#!/usr/bin/env bash
# One-time setup in the ACTIVE Python environment (3.10 recommended; make a venv or conda
# env first). Needs access to two private Intellexus-DSI resources: the detect_and_convert
# GitHub repo (git submodule) and, at run time, the Hugging Face model
# Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2 (huggingface-cli login).
#
#   python3.10 -m venv .venv && source .venv/bin/activate && ./install.sh
#   CPU=1 ./install.sh        force the CPU builds of torch and faiss
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}

if [ "${CPU:-0}" = 1 ] || ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "== CPU install"
  "$PY" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
  FAISS=faiss-cpu==1.14.2
else
  echo "== GPU install"
  FAISS=faiss-gpu-cu12==1.14.1.post1
fi
# pyewts 0.2.0 is source-only and its setup.py needs pkg_resources (removed in setuptools 81)
"$PY" -m pip install "setuptools<81" wheel
"$PY" -m pip install --no-build-isolation pyewts==0.2.0
"$PY" -m pip install -r requirements.txt "$FAISS"

echo "== detect_and_convert submodule (private: git asks for a token if needed)"
git submodule update --init --recursive
"$PY" -m pip install -e detect_and_convert

echo "== check"
"$PY" -m pytest -q -m "not smoke"
echo "Done. End-to-end check (needs the encoder): $PY -m pytest tests/test_smoke.py"
