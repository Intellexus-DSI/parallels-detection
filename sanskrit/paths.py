"""Where the Sanskrit code finds the repo, its inputs and where it writes.

Two roots, both set in the environment:
  PARALLELS_DATA_ROOT  inputs: raw texts, earlier delivered runs, scholar returns, the
                       model cache (eimtest server: /media/eimtest/data/goody/parallels_handover)
  PARALLELS_OUT_ROOT   where runs write, and where later stages read their outputs back,
                       e.g. OUT_ROOT/skt_v4_rerun_2026-12-01/siddhi/{run,match}

The two are kept apart so that a re-run never overwrites a delivered run by accident. To
continue or rebuild a delivered run in place, set PARALLELS_OUT_ROOT=$PARALLELS_DATA_ROOT
on purpose.

An unset root gives paths under "/PARALLELS_DATA_ROOT-is-not-set" or
"/PARALLELS_OUT_ROOT-is-not-set", so the first file that cannot be read or written names
the missing variable.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCRIPTS = os.path.join(REPO, "scripts", "post")             # the Tibetan post chain
DELIVERABLES = os.path.join(REPO, "scripts", "deliverables")
LEGACY = os.path.join(REPO, "scripts", "legacy")
DATA_ROOT = os.environ.get("PARALLELS_DATA_ROOT") or "/PARALLELS_DATA_ROOT-is-not-set"
OUT_ROOT = os.environ.get("PARALLELS_OUT_ROOT") or "/PARALLELS_OUT_ROOT-is-not-set"

# Older drivers (gretil_*, run_kv_akvy, run_kir_np, run_sutra3421, zones, sw_dedup) read GRETIL
# texts from SKT_DATA and write to SKT_OUT (formerly ~/skt_segmentation/{data,out}).
SKT_DATA = os.path.join(DATA_ROOT, "skt_segmentation", "data")
SKT_OUT = os.path.join(OUT_ROOT, "skt_segmentation", "out")


def data(*parts):
    """An input under PARALLELS_DATA_ROOT."""
    return os.path.join(DATA_ROOT, *parts)


def out(*parts):
    """A run output under PARALLELS_OUT_ROOT (also read back by later stages)."""
    return os.path.join(OUT_ROOT, *parts)


def default_hf_home():
    """Qwen3-Embedding-8B (~15 GB) is cached in DATA_ROOT/hf_cache; never let it land on the
    root disk's ~/.cache. An explicit HF_HOME wins."""
    if "PARALLELS_DATA_ROOT" in os.environ:
        os.environ.setdefault("HF_HOME", data("hf_cache"))
