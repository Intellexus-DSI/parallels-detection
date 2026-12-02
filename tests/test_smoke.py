"""End-to-end smoke test: configs/pair_study.yaml on the 3-text fixture, on CPU.

Runs every stage of run_pipeline.py (segmentation, embedding, detection, boost, surface,
post chain, enriching, char offsets) into a temporary folder and checks the result
against the production pair pipeline: D3319 <-> D3454 gives 10 semantic rows,
8 near-quote rows and 29 surface rows (measured 2026-11-30 with the pair pipeline and
in the 2026-11-30 corpus run).

About 1.5 minutes on CPU. Skipped when the encoder (private HF repo
Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2) is neither cached nor downloadable.
Run:  python -m pytest tests/test_smoke.py
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
MODEL = "Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2"


def _model_available():
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, local_files_only=True)
        return True
    except Exception:
        pass
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        return False
    try:
        from huggingface_hub import model_info
        model_info(MODEL)
        return True
    except Exception:
        return False


@pytest.mark.smoke
@pytest.mark.skipif(not _model_available(), reason=f"encoder {MODEL} not available (private repo)")
def test_example_pipeline_matches_pair_pipeline(tmp_path):
    cfg_text = (REPO / "configs" / "pair_study.yaml").read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text.replace('"output/example/', f'"{tmp_path}/'))
    for key in ("input_file",):
        cfg["segmentation"][key] = str(REPO / cfg["segmentation"][key])
    cfg["surface"]["corpus_dir"] = str(REPO / cfg["surface"]["corpus_dir"])
    cfg["char_offsets"]["corpus_dir"] = str(REPO / cfg["char_offsets"]["corpus_dir"])
    cfg["embedding"]["device"] = cfg["detection"]["device"] = "cpu"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    run = subprocess.run([sys.executable, str(REPO / "run_pipeline.py"), "--config", str(config)],
                         cwd=REPO, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]

    import pandas as pd
    zones = tmp_path / "detection" / "parallels_boosted_semantic_ranked_zones"
    counts = {}
    for name in ("aligned_refined.csv", "aligned_refined_near_quote.csv", "aligned_refined_surface.csv"):
        df = pd.read_csv(zones / name)
        pair = df[(df["file_id_a"].astype(str) == "D3319") & (df["file_id_b"].astype(str) == "D3454")]
        counts[name] = len(pair)
    assert counts == {"aligned_refined.csv": 10, "aligned_refined_near_quote.csv": 8,
                      "aligned_refined_surface.csv": 29}, counts

    enriched = tmp_path / "enriching" / "parallels_enriched_with_offsets.csv"
    assert enriched.exists() and enriched.stat().st_size > 0
