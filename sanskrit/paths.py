"""Where the Sanskrit code finds the repo and the data.

Code lives in this folder; inputs and run outputs live under one data root, set with
the environment variable PARALLELS_DATA_ROOT (on the eimtest server:
/media/eimtest/data/goody/parallels_handover). Every driver builds its paths from DATA_ROOT, e.g.
DATA_ROOT/harunaga_texts_2026-11-10/{raw,run,jr_run,deliverables}.

If the variable is not set, paths start with "PARALLELS_DATA_ROOT-is-not-set/", so the
first file that cannot be opened says what is missing.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCRIPTS = os.path.join(REPO, "scripts")
DATA_ROOT = os.environ.get("PARALLELS_DATA_ROOT") or "PARALLELS_DATA_ROOT-is-not-set"

# Older drivers (gretil_*, run_kv_akvy, run_kir_np, run_sutra3421, zones, sw_dedup) read GRETIL
# texts from SKT_HOME/data and write to SKT_HOME/out (formerly ~/skt_segmentation/{data,out}).
SKT_HOME = os.path.join(DATA_ROOT, "skt_segmentation")


def data(*parts):
    return os.path.join(DATA_ROOT, *parts)


def default_hf_home():
    """Qwen3-Embedding-8B (~15 GB) is cached in DATA_ROOT/hf_cache; never let it land on the
    root disk's ~/.cache. An explicit HF_HOME wins."""
    if "PARALLELS_DATA_ROOT" in os.environ:
        os.environ.setdefault("HF_HOME", data("hf_cache"))
