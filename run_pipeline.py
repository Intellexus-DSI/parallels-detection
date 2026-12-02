#!/usr/bin/env python
"""Pipeline orchestrator for parallel text detection.

Runs all four stages in sequence:
1. Segmentation: Break texts into segments
2. Embedding: Generate vector embeddings
3. Detection: Find parallel matches
   3b. Boost (optional), 3c. Surface (ALWAYS ON: the surface-level / sequence-matching
   channel runs over the same texts and everything it finds leaves the semantic pairs),
   3d. Core trim (optional), post chain (zones, alignment, refinement)
4. Enriching: Add additional fields to parallels

Data flow:
  data/*.jsonl -> segmentation/output/ -> embedding/output/ -> detection/output/ -> enriching/output/ -> output/
"""

import argparse
import csv
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

import yaml



def _cfg(config: dict, key: str) -> dict:
    """A config block as a dict. A block holding only comments loads as None
    (pipeline_config.yaml's char_offsets:), so .get(key, {}) is not enough."""
    return config.get(key) or {}

def use_pyshim(root_dir: Path) -> None:
    """Child processes import pyshim/sitecustomize.py (hides an incompatible triton)."""
    shim = str(root_dir / "pyshim")
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep) if os.environ.get("PYTHONPATH") else []
    if shim not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([shim] + paths)


def get_python_executable(root_dir: Path) -> str:
    """Get the Python executable, preferring venv if available."""
    venv_python = root_dir / ".venv" / "bin" / "python"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def run_command(cmd: List[str], cwd: Path = None) -> int:
    """Run a shell command and return exit code."""
    logging.info(f"Running: {' '.join(cmd)}")
    if cwd:
        logging.info(f"  in: {cwd}")
    result = subprocess.run(cmd, cwd=cwd)
    return result.returncode


def run_segmentation(config: dict, root_dir: Path) -> int:
    """Run the segmentation stage."""
    logging.info("=" * 60)
    logging.info("STAGE 1: SEGMENTATION")
    logging.info("=" * 60)

    seg_config = _cfg(config, "segmentation")
    input_file = root_dir / seg_config.get("input_file", "data/input.jsonl")
    output_dir = root_dir / seg_config.get("output_dir", "segmentation/output")

    if not input_file.exists():
        logging.error(f"Input file not found: {input_file}")
        return 1

    # Build command for segmenter CLI
    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "segmenter.cli", "segment",
        "--input", str(input_file),
        "--output", str(output_dir),
        "--engine", seg_config.get("engine", "regex"),
        "--min-syllables", str(seg_config.get("min_syllables", 4)),
    ]

    if seg_config.get("use_overlapping", True):
        cmd.append("--overlapping")
        if seg_config.get("overlap_max_atoms"):
            cmd.extend(["--max-atoms", str(seg_config["overlap_max_atoms"])])
    else:
        cmd.append("--exclusive")
        if seg_config.get("max_syllables") is not None:
            cmd.extend(["--max-syllables", str(seg_config["max_syllables"])])
        if seg_config.get("min_words") is not None:
            cmd.extend(["--min-words", str(seg_config["min_words"])])
        if seg_config.get("max_words") is not None:
            cmd.extend(["--max-words", str(seg_config["max_words"])])
    
    if seg_config.get("remove_spaces", False):
        cmd.append("--remove-spaces")

    workers = seg_config.get("workers", 1)
    if workers > 1:
        cmd.extend(["--workers", str(workers)])

    return run_command(cmd, cwd=root_dir / "segmentation")


def run_embedding(config: dict, root_dir: Path) -> int:
    """Run the embedding stage."""
    logging.info("=" * 60)
    logging.info("STAGE 2: EMBEDDING")
    logging.info("=" * 60)

    emb_config = _cfg(config, "embedding")
    input_dir = root_dir / emb_config.get("input_dir", "segmentation/output/overlapping/Full_Files")
    output_dir = root_dir / emb_config.get("output_dir", "embedding/output")

    if not input_dir.exists():
        logging.error(f"Input directory not found: {input_dir}")
        logging.error("Did segmentation stage complete?")
        return 1

    # Build command for embedding CLI
    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "embedding.cli",
        "--input-dir", str(input_dir),
        "--output-dir", str(output_dir),
        "--model", emb_config.get("model", DEFAULT_EMBED_MODEL),
        "--batch-size", str(emb_config.get("batch_size", 32)),
        "--mode", emb_config.get("mode", "per_line"),
    ]

    if emb_config.get("text_column"):
        cmd.extend(["--text-column", emb_config["text_column"]])

    if emb_config.get("device"):
        cmd.extend(["--device", emb_config["device"]])

    return run_command(cmd, cwd=root_dir / "embedding")


def run_detection(config: dict, root_dir: Path) -> int:
    """Run the detection stage."""
    logging.info("=" * 60)
    logging.info("STAGE 3: DETECTION")
    logging.info("=" * 60)

    det_config = _cfg(config, "detection")
    data_dir = root_dir / det_config.get("data_dir", "embedding/output/embeddings_by_line")
    output_path = root_dir / det_config.get("output_path", "detection/output/parallels.csv")

    if not data_dir.exists():
        logging.error(f"Data directory not found: {data_dir}")
        logging.error("Did embedding stage complete?")
        return 1

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build command for detection CLI
    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.cli",
        "--data-dir", str(data_dir),
        "--output", str(output_path),
        "--threshold", str(det_config.get("threshold", 0.85)),
        "--batch-size", str(det_config.get("batch_size", 5)),
        "--strategy", det_config.get("strategy", "threshold"),
        "--k", str(det_config.get("k", 10)),
        "--format", det_config.get("format", "csv"),
    ]

    if det_config.get("device"):
        cmd.extend(["--device", det_config["device"]])

    if det_config.get("max_lines_per_file", 0) > 0:
        cmd.extend(["--max-lines-per-file", str(det_config["max_lines_per_file"])])

    if det_config.get("skip_identical"):
        cmd.append("--skip-identical")

    if det_config.get("max_matches_per_segment", 0) > 0:
        cmd.extend(["--max-matches-per-segment", str(det_config["max_matches_per_segment"])])

    if det_config.get("matches_per_file_pair", 0) > 0:
        cmd.extend(["--matches-per-file-pair", str(det_config["matches_per_file_pair"])])

    if det_config.get("min_norm_lev", 0.0) > 0.0:
        cmd.extend(["--min-norm-lev", str(det_config["min_norm_lev"])])

    if det_config.get("min_match_syl", 0) > 0:
        cmd.extend(["--min-match-syl", str(det_config["min_match_syl"])])

    if det_config.get("min_match_syl_verse", 0) > 0:
        cmd.extend(["--min-match-syl-verse", str(det_config["min_match_syl_verse"])])

    if det_config.get("formulaic_max_files", 0) > 0:
        cmd.extend(["--formulaic-max-files", str(det_config["formulaic_max_files"])])

    if det_config.get("long_min_syl", 0) > 0:
        if det_config.get("long_threshold") is None:
            logging.error(
                "detection.long_min_syl is set but detection.long_threshold is not; "
                "set detection.long_threshold in the config (no default is injected)")
            return 1
        cmd.extend(["--long-min-syl", str(det_config["long_min_syl"]),
                    "--long-threshold", str(det_config["long_threshold"])])

    if det_config.get("verse_prose_threshold", 0.0) > 0.0:
        cmd.extend(["--verse-prose-threshold", str(det_config["verse_prose_threshold"])])

    return run_command(cmd, cwd=root_dir / "detection")


DEFAULT_EMBED_MODEL = "Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2"
# Encoder weights every production result was made with (HF commit, modified 2026-07-26).
# Production runs load offline from a cache at this commit; check_encoder_revision warns
# when a run would load anything else (e.g. a fresh download after the HF repo changed).
PINNED_ENCODER_REVISIONS = {DEFAULT_EMBED_MODEL: "4565cce1c0ec1185b8829f1c28396aac42aa05e2"}


def check_encoder_revision(model: str) -> None:
    pinned = PINNED_ENCODER_REVISIONS.get(model)
    if not pinned:
        return
    try:
        from huggingface_hub import model_info, try_to_load_from_cache
        cached = try_to_load_from_cache(model, "config.json")
        if isinstance(cached, str):          # .../snapshots/<commit>/config.json
            rev = Path(cached).parent.name
            where = "local cache"
        elif os.environ.get("HF_HUB_OFFLINE") == "1":
            return
        else:
            rev, where = model_info(model).sha, "Hugging Face"
    except Exception:
        return
    if rev != pinned:
        logging.warning("Encoder %s from the %s is at commit %s, not %s (the weights behind "
                        "all production results): scores will differ from earlier runs.",
                        model, where, rev[:7], pinned[:7])


def _derived_path(path: Path, suffix: str) -> Path:
    """parallels.csv + '_boosted' -> parallels_boosted.csv."""
    return path.with_name(path.stem + suffix + path.suffix)


def _find_chunk_files(source_dir: Path, stem: str, suffix: str) -> List[Path]:
    """Chunk files (parallels_000.csv, ...) in numeric order.

    OutputWriter's {index:03d} grows to four digits at chunk 1000, so match any
    all-digit suffix and sort numerically (lexicographic order would misplace
    _1000 between _100 and _101).
    """
    prefix_len = len(stem) + 1
    return sorted(
        (p for p in source_dir.glob(f"{stem}_*{suffix}")
         if re.fullmatch(r"\d+", p.stem[prefix_len:])),
        key=lambda p: int(p.stem[prefix_len:]),
    )


def resolve_detection_input(config: dict, root_dir: Path,
                            through=("boost", "surface", "core_trim"),
                            start: Path = None) -> Path:
    """Return the pairs CSV a downstream stage should read.

    Combines detection's chunked output (parallels_000.csv, ...) into the
    un-suffixed file when the chunks are newer than it (or it is missing),
    then follows the enabled stage derivatives (_boosted, _semantic, _trimmed) —
    skipping a derivative older than its immediate parent so a stale file
    from an earlier run is never silently consumed.
    """
    det_config = _cfg(config, "detection")
    base = Path(start) if start is not None else (
        root_dir / det_config.get("output_path", "detection/output/parallels.csv"))
    chunks = _find_chunk_files(base.parent, base.stem, base.suffix)
    if chunks and (not base.exists()
                   or max(c.stat().st_mtime for c in chunks) > base.stat().st_mtime):
        logging.info(f"Combining {len(chunks)} detection chunks into {base.name}")
        combine_chunk_files(base.parent, base.stem, base.suffix, base.parent)
    path = base
    suffix_of = {"boost": "_boosted", "surface": "_semantic", "core_trim": "_trimmed"}
    for stage_key in through:
        enabled = (_surface_config(config)["enabled"] if stage_key == "surface"
                   else config.get(stage_key, {}).get("enabled", False))
        if not enabled:
            continue
        cand = _derived_path(path, suffix_of[stage_key])
        if not cand.exists():
            continue
        if path.exists() and cand.stat().st_mtime < path.stat().st_mtime:
            logging.warning(
                f"{cand.name} is older than {path.name} — ignoring the stale derivative")
            continue
        path = cand
    return path


def resolve_enriched_output(config: dict, root_dir: Path) -> Path:
    """Return the enriched CSV downstream consumers should read.

    Mirrors resolve_detection_input's chunk step: when enriching wrote chunked
    output (parallels_enriched_000.csv, ...) and the un-suffixed file is
    missing or older than the chunks, combines them — honoring the configured
    enriching output encoding.
    """
    enr_output = _cfg(config, "enriching").get("output", {})
    enr_out = root_dir / enr_output.get("path", "enriching/output/parallels_enriched.csv")
    chunks = _find_chunk_files(enr_out.parent, enr_out.stem, enr_out.suffix)
    if chunks and (not enr_out.exists()
                   or max(c.stat().st_mtime for c in chunks) > enr_out.stat().st_mtime):
        logging.info(f"Combining {len(chunks)} enriched chunks into {enr_out.name}")
        combine_chunk_files(enr_out.parent, enr_out.stem, enr_out.suffix, enr_out.parent,
                            encoding=enr_output.get("encoding", "utf-16-le"))
    return enr_out


def run_boost(config: dict, root_dir: Path) -> int:
    """Run the recall-booster stage (chaining + multi-scale windows)."""
    logging.info("=" * 60)
    logging.info("STAGE 3b: BOOST (chaining + windows)")
    logging.info("=" * 60)

    det_config = _cfg(config, "detection")
    boost_config = _cfg(config, "boost")
    data_dir = root_dir / det_config.get("data_dir", "embedding/output/embeddings_by_line")
    det_out = resolve_detection_input(config, root_dir, through=())
    out_path = _derived_path(det_out, "_boosted")

    if not det_out.exists():
        logging.error(f"Detection output not found: {det_out}")
        return 1

    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.boost",
        "--data-dir", str(data_dir),
        "--input", str(det_out),
        "--output", str(out_path),
        "--chain-threshold", str(boost_config.get("chain_threshold", 0.73)),
        "--window-threshold", str(boost_config.get("window_threshold", 0.0)),
        "--threshold", str(det_config.get("threshold", 0.85)),
        # Unset = gate off, matching run_detection's treatment of the same keys
        "--min-norm-lev", str(det_config.get("min_norm_lev", 0.0)),
        "--min-match-syl", str(det_config.get("min_match_syl", 0)),
        "--min-match-syl-verse", str(det_config.get("min_match_syl_verse", 0)),
        "--formulaic-max-files", str(det_config.get("formulaic_max_files", 0)),
        "--model", _cfg(config, "embedding").get("model", DEFAULT_EMBED_MODEL),
    ]
    if det_config.get("device"):
        cmd.extend(["--device", det_config["device"]])
    if boost_config.get("devices"):
        cmd.extend(["--devices", str(boost_config["devices"])])
    if boost_config.get("fp16"):
        cmd.append("--fp16")
    return run_command(cmd, cwd=root_dir / "detection")


def run_core_trim(config: dict, root_dir: Path) -> int:
    """Trim each pair to its aligned core via core_trim2 (joint line alignment)."""
    logging.info("=" * 60)
    logging.info("STAGE 3c: CORE TRIM (pair -> aligned core)")
    logging.info("=" * 60)

    det_config = _cfg(config, "detection")
    trim_config = _cfg(config, "core_trim")
    in_path = resolve_detection_input(config, root_dir, through=("boost", "surface"))
    out_path = _derived_path(in_path, "_trimmed")

    if not in_path.exists():
        logging.error(f"Core-trim input not found: {in_path}")
        return 1

    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.core_trim2",
        "--input", str(in_path),
        "--output", str(out_path),
        "--model", _cfg(config, "embedding").get("model", DEFAULT_EMBED_MODEL),
        "--line-floor", str(trim_config.get("line_floor", 0.55)),
        "--batch-size", str(trim_config.get("batch_size", 256)),
    ]
    # Optional core_trim2 joint-alignment knobs; module defaults apply when unset.
    for cfg_key, flag in [
        ("anchor_bonus", "--anchor-bonus"),
        ("gap_penalty", "--gap-penalty"),
        ("ext_penalty_syl", "--ext-penalty-syl"),
        ("min_align_coverage", "--min-align-coverage"),
        ("strong_cell_cos", "--strong-cell-cos"),
        ("idf_pkl", "--idf-pkl"),
    ]:
        if trim_config.get(cfg_key) is not None:
            cmd.extend([flag, str(trim_config[cfg_key])])
    if det_config.get("device"):
        cmd.extend(["--device", det_config["device"]])
    return run_command(cmd, cwd=root_dir / "detection")


def _surface_config(config: dict) -> dict:
    """The `surface:` block (the surface-level channel). ALWAYS ON unless
    surface.enabled is false. The pre-2026-11 opt-in block post.surface_dedup is
    still honoured, with a warning, as method "containment"."""
    surf = dict(config.get("surface") or {})
    legacy = _cfg(config, "post").get("surface_dedup")
    if legacy and not config.get("surface"):
        logging.warning("post.surface_dedup is deprecated: move it to a top-level 'surface:' block")
        surf = {"enabled": legacy.get("enabled", False), "corpus_dir": legacy.get("corpus_dir"),
                "seq_config": legacy.get("seq_config"), "method": "containment",
                "containment": legacy.get("containment", 0.5),
                "matches_csv": None if legacy.get("run_sequence_matching") else legacy.get("surface")}
    surf.setdefault("enabled", True)
    surf.setdefault("method", "offsets")
    surf.setdefault("coverage", 0.5)
    surf.setdefault("containment", 0.5)
    return surf


def _surface_corpus_dir(config: dict, root_dir: Path):
    surf = _surface_config(config)
    corpus_dir = surf.get("corpus_dir") or _cfg(config, "char_offsets").get("corpus_dir")
    if not corpus_dir:
        return None
    corpus_dir = Path(corpus_dir)
    return corpus_dir if corpus_dir.is_absolute() else root_dir / corpus_dir


def _segments_csv(config: dict, root_dir: Path) -> Path:
    """The segmentation stage's All_Segments.csv (char_offsets.segments_csv overrides)."""
    co_config = _cfg(config, "char_offsets")
    seg_config = _cfg(config, "segmentation")
    # Same default as run_segmentation, so both stages agree when the key is omitted
    mode = "overlapping" if seg_config.get("use_overlapping", True) else "exclusive"
    if co_config.get("segments_csv"):
        return root_dir / co_config["segments_csv"]
    seg_out = Path(seg_config.get("output_dir", "segmentation/output"))
    if not seg_out.is_absolute():
        seg_out = root_dir / seg_out
    return seg_out / mode / "Full_Files" / "All_Segments.csv"


def _build_offsets_lookup(config: dict, root_dir: Path, corpus_dir: Path, lookup: Path) -> int:
    """segment_uid -> (file, start, end) via scripts/add_char_offsets.py build; reused
    when the lookup is newer than the segments CSV."""
    segments_csv = _segments_csv(config, root_dir)
    if not segments_csv.exists():
        logging.error(f"Segments CSV not found: {segments_csv}")
        return 1
    if lookup.exists() and lookup.stat().st_mtime >= segments_csv.stat().st_mtime:
        logging.info(f"Reusing segment offsets lookup {lookup}")
        return 0
    lookup.parent.mkdir(parents=True, exist_ok=True)
    return run_command([sys.executable, str(root_dir / "scripts" / "add_char_offsets.py"), "build",
                        "--segments", str(segments_csv), "--corpus", str(corpus_dir),
                        "--out", str(lookup)])


def _surface_work_dir(config: dict, root_dir: Path) -> Path:
    """<boosted pairs stem>_surface/: surface matches, their index, the offsets lookup."""
    pairs = resolve_detection_input(config, root_dir, through=("boost",))
    return pairs.with_name(pairs.stem + "_surface")


def _split_gated(rows_csv: Path, gated_csv: Path) -> int:
    """Move rows zone_align labelled in `gate` (near-verbatim, quoted lemma, same
    vocabulary: near-quotes the surface channel did not cover) from rows_csv to
    gated_csv. No-op when the column is absent (gate_mode drop / older files)."""
    import csv
    csv.field_size_limit(10 ** 9)
    with open(rows_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "gate" not in fields:
            return 0
        rows = list(reader)
    clean = [r for r in rows if not r.get("gate")]
    gated = [r for r in rows if r.get("gate")]
    for path, subset in ((rows_csv, clean), (gated_csv, gated)):
        tmp = Path(str(path) + ".part")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(subset)
        tmp.replace(path)
    logging.info(f"near-quote split: {len(clean):,} semantic rows kept, {len(gated):,} near-quote "
                 f"rows -> {gated_csv}")
    # seq_exclude wrote <rows>.stats.json before this split: record the final count
    stats = Path(str(rows_csv) + ".stats.json")
    if stats.exists():
        import json
        with open(stats) as f:
            st = json.load(f)
        st.update({"near_quote_rows": len(gated), "semantic_rows_after_near_quote_split": len(clean)})
        with open(stats, "w") as f:
            json.dump(st, f, indent=1)
    return 0


def _surface_filter(config: dict, root_dir: Path, in_csv: Path, out_csv: Path,
                    surface_csv: Path, work: Path, removed_csv: Path = None) -> int:
    """Route the rows of in_csv that the surface channel already found to removed_csv
    and keep the rest in out_csv. method "offsets": both sides' char spans lie inside
    surface matches of the same text pair (surface.coverage = min share of each side;
    0 = any overlap, the corpus-run / platform rule). method "containment": the older
    3-gram text rule (scripts/surface_dedup.py)."""
    surf = _surface_config(config)
    python_exe = get_python_executable(root_dir)
    scripts = root_dir / "scripts"
    if surf["method"] == "containment":
        if removed_csv is not None and Path(removed_csv).exists():
            Path(removed_csv).unlink()      # surface_dedup.py writes no removed rows: never leave a stale one
            logging.warning(f"surface method containment: routed rows are dropped, not written to {removed_csv}")
        return run_command([python_exe, str(scripts / "surface_dedup.py"), str(in_csv),
                            str(surface_csv), "-o", str(out_csv),
                            "--containment", str(surf["containment"])], cwd=root_dir)
    corpus_dir = _surface_corpus_dir(config, root_dir)
    if corpus_dir is None or not corpus_dir.is_dir():
        logging.error("surface: corpus_dir (EWTS .txt files) is needed for method offsets")
        return 1
    lookup = work / "segment_char_offsets.csv"
    rc = _build_offsets_lookup(config, root_dir, corpus_dir, lookup)
    if rc:
        return rc
    index = work / "surface_index.pkl"
    if not index.exists() or index.stat().st_mtime < surface_csv.stat().st_mtime:
        rc = run_command([python_exe, str(scripts / "seq_exclude.py"), "index",
                          str(surface_csv), "-o", str(index)], cwd=root_dir)
        if rc:
            return rc
    cmd = [python_exe, str(scripts / "seq_exclude.py"), "filter-segments", str(in_csv),
           "--index", str(index), "--offsets", str(lookup), "-o", str(out_csv),
           "--coverage", str(surf["coverage"])]
    if removed_csv is not None:
        cmd += ["--removed", str(removed_csv)]
    return run_command(cmd, cwd=root_dir)


def _surface_matches(config: dict, root_dir: Path, pairs_path: Path):
    """The surface CSV for this run: surface.matches_csv when given (an existing
    sequence-matching output, e.g. a corpus run), else run the channel over the
    run's texts. Returns the path or None."""
    surf = _surface_config(config)
    if surf.get("matches_csv"):
        csv_path = Path(surf["matches_csv"])
        csv_path = csv_path if csv_path.is_absolute() else root_dir / csv_path
        if not csv_path.exists():
            logging.error(f"surface.matches_csv not found: {csv_path}")
            return None
        return csv_path
    work = pairs_path.with_name(pairs_path.stem + "_surface")
    existing = work / "surface_matches.csv"
    if existing.exists() and existing.stat().st_mtime >= pairs_path.stat().st_mtime:
        logging.info(f"Reusing surface matches {existing}")
        return existing
    return run_surface_channel(config, root_dir, pairs_path)


def run_surface(config: dict, root_dir: Path) -> int:
    """STAGE 3c: SURFACE. Runs the surface-level (sequence-matching) channel over
    the same texts and treats everything it finds as surface-level: those pairs
    leave the semantic pairs file. Writes <pairs>_semantic.csv (kept) and
    <pairs>_surface_rows.csv (routed), with the surface matches, their interval
    index and the segment offsets lookup in <pairs stem>_surface/. The post chain
    re-applies the same rule to the aligned rows (alignment re-scores inside zones).
    """
    logging.info("=" * 60)
    logging.info("STAGE 3c: SURFACE (sequence matching over the same texts; dedup)")
    logging.info("=" * 60)
    path = resolve_detection_input(config, root_dir, through=("boost",))
    if not path.exists():
        logging.error(f"Surface input not found: {path}")
        return 1
    surface_csv = _surface_matches(config, root_dir, path)
    if surface_csv is None:
        logging.error("surface: no surface matches (sequence matching failed or matches_csv missing)")
        return 1
    work = path.with_name(path.stem + "_surface")
    work.mkdir(parents=True, exist_ok=True)
    out = _derived_path(path, "_semantic")
    rc = _surface_filter(config, root_dir, path, out, surface_csv, work,
                         removed_csv=_derived_path(path, "_surface_rows"))
    if rc == 0:
        logging.info(f"Semantic pairs without surface-level matches: {out}")
    return rc


def run_surface_channel(config: dict, root_dir: Path, pairs_path: Path) -> Path:
    """Run sequence matching over the texts that occur in pairs_path.

    Links {corpus_dir}/{File_ID}.txt for every text in the pairs file into
    <stem>_surface/texts/ and runs sequence-matching/run.py in all-pairs mode
    with the algorithm/seeding settings of surface.seq_config (default
    sequence-matching/config.yaml). Returns the surface CSV path, or None on
    failure. All-pairs over many texts grows quadratically: for a corpus run
    point surface.matches_csv at the corpus-wide sequence-matching output.
    """
    dedup = _surface_config(config)
    corpus_dir = _surface_corpus_dir(config, root_dir)
    if corpus_dir is None:
        logging.error("surface: set corpus_dir (EWTS .txt files) to run sequence matching")
        return None
    fids = set()
    with open(pairs_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fids.update((r["file_id_a"], r["file_id_b"]))
    work = pairs_path.with_name(pairs_path.stem + "_surface")
    texts = work / "texts"
    texts.mkdir(parents=True, exist_ok=True)
    for fid in sorted(fids):
        src = corpus_dir / f"{fid}.txt"
        if not src.exists():
            logging.error(f"surface: {src} not found")
            return None
        dst = texts / src.name
        if not dst.exists():
            dst.symlink_to(src)
    seq_cfg_path = Path(dedup.get("seq_config") or "sequence-matching/config.yaml")
    if not seq_cfg_path.is_absolute():
        seq_cfg_path = root_dir / seq_cfg_path
    with open(seq_cfg_path, encoding="utf-8") as f:
        seq_cfg = yaml.safe_load(f)
    out_csv = work / "surface_matches.csv"
    seq_cfg["input"] = {"dir": str(texts)}
    seq_cfg.setdefault("output", {}).update({"path": str(out_csv), "write_docx": False})
    with open(work / "seq_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(seq_cfg, f, sort_keys=False, allow_unicode=True)
    logging.info(f"Surface channel: sequence matching over {len(fids)} texts")
    rc = run_command([get_python_executable(root_dir), "run.py", "--config",
                      str(work / "seq_config.yaml")], cwd=root_dir / "sequence-matching")
    return out_csv if rc == 0 and out_csv.exists() else None


def run_post(config: dict, root_dir: Path) -> int:
    """Post-pipeline precision chain (deck slides 5, 17-23), each step optional:
    symmetric cap -> stock blacklist -> rank -> anchored zones -> in-order
    alignment inside zones -> row refinement (aligned.csv / aligned_refined.csv,
    the reading unit) -> the surface rule once more on the rows (the surface
    stage already removed covered PAIRS; alignment re-scores every segment pair
    inside a zone, so rows can land on covered pairs again).

    Each step reads the previous step's CSV and writes a derived file next to
    it (_capped, _dedup, _blf, _ranked; zones into <stem>_zones/). The hub
    filter runs INSIDE anchored_zones (zone finding only): as a standalone
    step it cut D829<->D106 gold 29 -> 19/46 (dense true parallels look
    hub-like), so it is deliberately not a chain step.
    """
    logging.info("=" * 60)
    logging.info("STAGE 3d: POST (cap / blacklist / rank / zones / align / refine)")
    logging.info("=" * 60)

    det_config = _cfg(config, "detection")
    post = _cfg(config, "post")
    surf = _surface_config(config)
    if surf["enabled"]:
        # the surface stage is always on: make sure its output exists for this input
        boosted = resolve_detection_input(config, root_dir, through=("boost",))
        sem = _derived_path(boosted, "_semantic")
        if not sem.exists() or (boosted.exists() and sem.stat().st_mtime < boosted.stat().st_mtime):
            logging.info("Surface stage output missing or stale; running it first")
            rc = run_surface(config, root_dir)
            if rc:
                return rc
    path = resolve_detection_input(config, root_dir, through=("boost", "surface", "core_trim"))
    if not path.exists():
        logging.error(f"Post input not found: {path}")
        return 1
    python_exe = get_python_executable(root_dir)
    scripts = root_dir / "scripts"
    data_dir = root_dir / det_config.get("data_dir", "embedding/output/embeddings_by_line")

    def step(name, suffix, args):
        nonlocal path
        out = _derived_path(path, suffix)
        rc = run_command([python_exe, str(scripts / name), str(path), "-o", str(out)] + args,
                         cwd=root_dir)
        if rc == 0:
            path = out
        return rc

    cap = post.get("symmetric_cap", {})
    if cap.get("enabled", False):
        rc = step("symmetric_cap.py", "_capped",
                  ["--query-cap", str(cap.get("query_cap", 10)),
                   "--target-cap", str(cap.get("target_cap", 10))])
        if rc:
            return rc

    bl = post.get("blacklist", {})
    if bl.get("enabled", False):
        counts = root_dir / bl["counts"] if bl.get("counts") else path.parent / "blacklist.pkl"
        if not counts.exists():
            rc = run_command([python_exe, str(scripts / "build_blacklist.py"), str(data_dir),
                              "-o", str(counts)], cwd=root_dir)
            if rc:
                return rc
        rc = step("blacklist_filter.py", "_blf",
                  ["--counts", str(counts), "--min-files", str(bl.get("min_files", 5))])
        if rc:
            return rc

    rank = dict(post.get("rank", {}))
    if rank.get("enabled", False):
        if not rank.get("corpus_stats"):
            logging.error("post.rank needs corpus_stats (IDF pickle, or \"auto\")")
            return 1
        if rank["corpus_stats"] == "auto":
            # Statistics of this run's own texts (scripts/build_corpus_stats.py). Fine for a
            # small study or a smoke test; production uses corpus-wide statistics.
            auto = data_dir.parent / "corpus_stats.pkl"
            if not auto.exists():
                rc = run_command([python_exe, str(scripts / "build_corpus_stats.py"), str(data_dir),
                                  "-o", str(auto)], cwd=root_dir)
                if rc:
                    return rc
            rank["corpus_stats"] = str(auto.resolve())
        args = ["--embeddings", str(data_dir),
                "--corpus-stats", str(root_dir / rank["corpus_stats"]),
                "--band-split", str(rank.get("band_split", 0.80)),
                "--workers", str(rank.get("workers", 8))]
        if rank.get("stock"):
            args += ["--stock", str(root_dir / rank["stock"])]
        rc = step("fast_pair_rank.py", "_ranked", args)
        if rc:
            return rc

    zones = post.get("zones", {})
    if zones.get("enabled", False):
        outdir = path.with_name(path.stem + "_zones")
        rc = run_command([python_exe, str(scripts / "anchored_zones.py"), str(path),
                          "-o", str(outdir),
                          "--gap", str(zones.get("gap", 8)),
                          "--zone-min", str(zones.get("zone_min", 3)),
                          "--anchor", str(zones.get("anchor", 0.75)),
                          "--slack", str(zones.get("slack", 40)),
                          "--tier-a", str(zones.get("tier_a", 0.25)),
                          "--tier-b", str(zones.get("tier_b", 0.20))], cwd=root_dir)
        if rc:
            return rc
        logging.info(f"Zones written to {outdir}")
        align = post.get("align", {})
        if align.get("enabled", False):
            align_cmd = [python_exe, str(scripts / "zone_align.py"),
                         str(outdir / "zones.csv"), "--embeddings", str(data_dir),
                         "-o", str(outdir / "aligned.csv"),
                         "--tau", str(align.get("tau", 0.65)),
                         "--min-norm-lev", str(align.get("min_norm_lev", 0.55)),
                         "--min-zone-strength", str(align.get("min_zone_strength", 0.25)),
                         "--keep-top-zones", str(align.get("keep_top_zones", 5)),
                         "--min-zone-excl", str(align.get("min_zone_excl", 0.2)),
                         "--lemma-run", str(align.get("lemma_run", 5)),
                         "--max-vocab-overlap", str(align.get("max_vocab_overlap", 0.6)),
                         "--local-dedup-window", str(align.get("local_dedup_window", 30)),
                         "--merge-model", _cfg(config, "embedding").get("model", DEFAULT_EMBED_MODEL)]
            # merged beads: two adjacent segments read as one where the texts'
            # segment boundaries are out of phase (on unless merge_beads: false)
            if not align.get("merge_beads", True):
                align_cmd.append("--no-merge-beads")
            for cfg_key, flag in [("merge_pen", "--merge-pen"), ("merge_pen2", "--merge-pen2"),
                                  ("merge_mode", "--merge-mode"), ("gate_mode", "--gate-mode"),
                                  ("fill_floor", "--fill-floor")]:
                if align.get(cfg_key) is not None:
                    align_cmd.extend([flag, str(align[cfg_key])])
            if det_config.get("device"):
                align_cmd.extend(["--merge-device", det_config["device"]])
            rc = run_command(align_cmd, cwd=root_dir)
            if rc:
                return rc
            rows_path = outdir / "aligned.csv"
            refine = post.get("refine", {})
            if refine.get("enabled", False):
                # line-level cores, cross-row links, sentence completion
                cmd = [python_exe, str(scripts / "row_refine.py"), str(outdir / "aligned.csv"),
                       "--embeddings", str(data_dir), "-o", str(outdir / "aligned_refined.csv"),
                       "--model", _cfg(config, "embedding").get("model", DEFAULT_EMBED_MODEL)]
                for cfg_key, flag in [("core_cos", "--core-cos"), ("fill_cos", "--fill-cos"),
                                      ("anchor_weight", "--anchor-weight"),
                                      ("link_cos", "--link-cos"), ("link_margin", "--link-margin"),
                                      ("completion_max_syl", "--completion-max-syl")]:
                    if refine.get(cfg_key) is not None:
                        cmd.extend([flag, str(refine[cfg_key])])
                idf_pkl = refine.get("idf_pkl", rank.get("corpus_stats"))
                if idf_pkl:
                    cmd.extend(["--idf-pkl", str(root_dir / idf_pkl)])
                if not refine.get("completion", True):
                    cmd.append("--no-completion")
                if det_config.get("device"):
                    cmd.extend(["--device", det_config["device"]])
                rc = run_command(cmd, cwd=root_dir)
                if rc:
                    return rc
                rows_path = outdir / "aligned_refined.csv"
            recut = post.get("recut", {})
            if recut.get("enabled", False):
                # move the boundary between consecutive rows to the clause where
                # both texts break (segment cuts of two translations are out of
                # phase); rows keep their segments, recut_* columns carry the text
                cmd = [python_exe, str(scripts / "row_recut.py"), str(rows_path), "-o", str(rows_path),
                       "--model", _cfg(config, "embedding").get("model", DEFAULT_EMBED_MODEL)]
                for cfg_key, flag in [("window", "--window"), ("margin", "--margin"),
                                      ("min_syl", "--min-syl")]:
                    if recut.get(cfg_key) is not None:
                        cmd.extend([flag, str(recut[cfg_key])])
                if det_config.get("device"):
                    cmd.extend(["--device", det_config["device"]])
                corpus_dir = _surface_corpus_dir(config, root_dir)
                if corpus_dir is not None and corpus_dir.is_dir():
                    lookup = _surface_work_dir(config, root_dir) / "segment_char_offsets.csv"
                    rc = _build_offsets_lookup(config, root_dir, corpus_dir, lookup)
                    if rc:
                        return rc
                    cmd.extend(["--offsets", str(lookup), "--corpus", str(corpus_dir)])
                rc = run_command(cmd, cwd=root_dir)
                if rc:
                    return rc
            if surf["enabled"]:
                # alignment re-scores every segment pair inside a zone, so the
                # surface rule is applied once more to the reading unit:
                # <rows>.csv keeps the semantic rows, <rows>_surface.csv the routed
                # ones, <rows>_all.csv the unfiltered file
                work = _surface_work_dir(config, root_dir)
                surface_csv = _surface_matches(config, root_dir,
                                               resolve_detection_input(config, root_dir, through=("boost",)))
                if surface_csv is None:
                    return 1
                all_rows = rows_path.with_name(rows_path.stem + "_all.csv")
                rows_path.replace(all_rows)
                rc = _surface_filter(config, root_dir, all_rows, rows_path, surface_csv, work,
                                     removed_csv=rows_path.with_name(rows_path.stem + "_surface.csv"))
                if rc:
                    return rc
            # rows the alignment gates labelled (near-quotes the surface channel
            # did not cover) -> <rows>_near_quote.csv; also with the surface
            # stage off, so the semantic file never holds gated rows
            rc = _split_gated(rows_path, rows_path.with_name(rows_path.stem + "_near_quote.csv"))
            if rc:
                return rc
    logging.info(f"Post chain final pairs: {path}")
    return 0


def run_regions(config: dict, root_dir: Path) -> int:
    """Aggregate segment matches into passage-level region pairs."""
    logging.info("=" * 60)
    logging.info("STAGE 3d: REGIONS (passage aggregation)")
    logging.info("=" * 60)

    reg_config = _cfg(config, "regions")
    in_path = resolve_detection_input(config, root_dir, through=("boost", "surface"))
    out_path = _derived_path(in_path, "_regions")

    if not in_path.exists():
        logging.error(f"Regions input not found: {in_path}")
        return 1

    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.regions",
        "--input", str(in_path),
        "--output", str(out_path),
        "--gap", str(reg_config.get("gap", 3)),
        "--min-matches", str(reg_config.get("min_matches", 1)),
    ]
    if reg_config.get("segments_dir"):
        cmd.extend(["--segments-dir", str(root_dir / reg_config["segments_dir"])])
    return run_command(cmd, cwd=root_dir / "detection")


def run_families(config: dict, root_dir: Path) -> int:
    """Group matches into passage families (post-enriching output layer)."""
    logging.info("=" * 60)
    logging.info("STAGE 5: FAMILIES")
    logging.info("=" * 60)

    fam_config = _cfg(config, "families")
    enr_out = resolve_enriched_output(config, root_dir)
    if not enr_out.exists():
        logging.error(f"Enriched output not found: {enr_out}")
        return 1
    out_path = Path(str(enr_out).replace(".csv", "_families.csv"))
    summary = Path(str(enr_out).replace(".csv", "_families_summary.csv"))

    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.families",
        "--input", str(enr_out),
        "--output", str(out_path),
        "--summary", str(summary),
        "--edge-min-sim", str(fam_config.get("edge_min_sim", 0.90)),
        "--encoding", _cfg(config, "enriching").get("output", {}).get(
            "encoding", "utf-16-le"),
    ]
    return run_command(cmd, cwd=root_dir / "detection")


def run_char_offsets(config: dict, root_dir: Path) -> int:
    """Append sequence-matching-style char offsets to the enriched output.

    Anchors every segment into the EWTS corpus files (corpus_dir) and adds
    start_a/end_a/start_b/end_b/len_a/len_b columns, so pipeline results carry
    the same location format as sequence-matching/run.py output.
    """
    logging.info("=" * 60)
    logging.info("STAGE: CHAR OFFSETS")
    logging.info("=" * 60)

    co_config = _cfg(config, "char_offsets")
    corpus_dir = co_config.get("corpus_dir")
    if not corpus_dir:
        logging.warning("char_offsets.corpus_dir not set — skipping char offsets stage")
        return 0
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_absolute():
        corpus_dir = root_dir / corpus_dir
    if not corpus_dir.is_dir():
        logging.error(f"Corpus directory not found: {corpus_dir}")
        return 1

    enr_out = resolve_enriched_output(config, root_dir)
    if not enr_out.exists():
        logging.error(f"Enriched output not found: {enr_out}")
        return 1

    lookup = enr_out.parent / "segment_char_offsets.csv"
    out_path = Path(co_config.get(
        "output_path", str(enr_out).replace(".csv", "_with_offsets.csv")))
    if not out_path.is_absolute():
        out_path = root_dir / out_path
    encoding = _cfg(config, "enriching").get("output", {}).get("encoding", "utf-16-le")

    script = root_dir / "scripts" / "add_char_offsets.py"
    exit_code = _build_offsets_lookup(config, root_dir, corpus_dir, lookup)
    if exit_code != 0:
        return exit_code
    return run_command([
        sys.executable, str(script), "apply",
        "--offsets", str(lookup),
        "--enriched", str(enr_out),
        "--encoding", encoding,
        "--out", str(out_path),
    ] + (["--drop-text"] if co_config.get("drop_text", False) else []))


def run_enriching(config: dict, root_dir: Path) -> int:
    """Run the enriching stage."""
    logging.info("=" * 60)
    logging.info("STAGE 4: ENRICHING")
    logging.info("=" * 60)

    enr_config = _cfg(config, "enriching")
    enr_in = _cfg(enr_config, "input").get("path")
    input_path = resolve_detection_input(
        config, root_dir, through=("boost", "surface", "core_trim"),
        start=(root_dir / enr_in) if enr_in else None,
    )
    output_path = root_dir / _cfg(enr_config, "output").get("path", "enriching/output/parallels_enriched.csv")

    if not input_path.exists():
        logging.error(f"Input file not found: {input_path}")
        logging.error("Did detection stage complete?")
        return 1

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    enrichers_cfg = [dict(ec) for ec in enr_config.get("enrichers", [])]

    # Write temp config so enricher params (e.g. embeddings_dir) are passed
    enr_cfg = {
        "input": {
            "path": str(input_path),
            "format": _cfg(enr_config, "input").get("format", "csv"),
        },
        "output": {
            "path": str(output_path),
            "format": _cfg(enr_config, "output").get("format", "csv"),
            "max_lines_per_file": _cfg(enr_config, "output").get("max_lines_per_file", 0),
            "encoding": _cfg(enr_config, "output").get("encoding", "utf-16-le"),
        },
        "enrichers": enrichers_cfg if enrichers_cfg else [
            {"name": "wylie_levenshtein", "enabled": True, "params": {}},
            {"name": "mapping_type", "enabled": True, "params": {}},
        ],
    }
    temp_config = root_dir / "enriching" / ".enriching_config_generated.yaml"
    with open(temp_config, "w", encoding="utf-8") as f:
        yaml.dump(enr_cfg, f, default_flow_style=False, allow_unicode=True)

    python_exe = get_python_executable(root_dir)
    cmd = [python_exe, "-m", "src.cli", "--config", str(temp_config)]

    return run_command(cmd, cwd=root_dir / "enriching")


def final_output_dir(config: dict, root_dir: Path):
    """Where the final copy goes: config final_output_dir (null = no copy);
    default <repo>/output. Corpus runs set it to null or a data-disk path —
    the combined detection file can be hundreds of GB."""
    if "final_output_dir" not in config:
        return root_dir / "output"
    d = config["final_output_dir"]
    if not d:
        return None
    d = Path(d)
    return d if d.is_absolute() else root_dir / d


def copy_final_output(config: dict, root_dir: Path) -> int:
    """Copy or combine final results to root output directory."""
    logging.info("=" * 60)
    logging.info("COPYING FINAL OUTPUT")
    logging.info("=" * 60)

    det_config = _cfg(config, "detection")
    output_path = Path(det_config.get("output_path", "detection/output/parallels.csv"))
    source_dir = root_dir / output_path.parent
    dest_dir = final_output_dir(config, root_dir)
    if dest_dir is None:
        logging.info("final_output_dir is null — final output copy skipped")
        return 0
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Check if chunked output (max_lines_per_file > 0)
    max_lines = det_config.get("max_lines_per_file", 0)
    if max_lines > 0:
        return combine_chunk_files(source_dir, output_path.stem, output_path.suffix, dest_dir)
    else:
        # Single file mode
        source = root_dir / output_path
        if not source.exists():
            logging.error(f"Source file not found: {source}")
            return 1
        dest = dest_dir / source.name
        shutil.copy2(source, dest)
        logging.info(f"Copied: {source} -> {dest}")
        return 0


def combine_chunk_files(source_dir: Path, stem: str, suffix: str, dest_dir: Path,
                        encoding: str = "utf-8") -> int:
    """Combine chunk files into a single output file."""
    import pandas as pd

    # Find all chunk files (e.g., parallels_000.csv, parallels_001.csv, ...)
    chunk_files = _find_chunk_files(source_dir, stem, suffix)

    if not chunk_files:
        logging.error(f"No chunk files found matching: {source_dir / (stem + '_*' + suffix)}")
        return 1

    logging.info(f"Found {len(chunk_files)} chunk files to combine")

    dest_file = dest_dir / f"{stem}{suffix}"

    if suffix == ".csv":
        # Stream combine CSV files
        first = True
        with open(dest_file, "w", encoding=encoding) as out:
            for chunk_file in chunk_files:
                logging.info(f"  Adding: {chunk_file.name}")
                with open(chunk_file, "r", encoding=encoding) as inp:
                    if first:
                        # Include header from first file
                        out.write(inp.read())
                        first = False
                    else:
                        # Skip header line for subsequent files
                        next(inp)  # Skip header
                        out.write(inp.read())
    elif suffix == ".parquet":
        # Combine parquet files
        dfs = [pd.read_parquet(f) for f in chunk_files]
        combined = pd.concat(dfs, ignore_index=True)
        combined.to_parquet(dest_file, index=False)
    elif suffix == ".json":
        import json
        all_data = []
        for chunk_file in chunk_files:
            with open(chunk_file, "r", encoding="utf-8") as f:
                all_data.extend(json.load(f))
        with open(dest_file, "w", encoding="utf-8") as f:
            json.dump(all_data, f, ensure_ascii=False, indent=2)
    else:
        logging.error(f"Unsupported format: {suffix}")
        return 1

    logging.info(f"Combined output written to: {dest_file}")
    return 0


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run the parallel text detection pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --config pipeline_config.yaml
  python run_pipeline.py --config pipeline_config.yaml --stage segmentation
  python run_pipeline.py --config pipeline_config.yaml --stage embedding
  python run_pipeline.py --config pipeline_config.yaml --stage detection
  python run_pipeline.py --config pipeline_config.yaml --stage enriching
        """,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("pipeline_config.yaml"),
        help="Path to pipeline configuration (default: pipeline_config.yaml)",
    )
    parser.add_argument(
        "--stage",
        choices=["segmentation", "embedding", "detection", "boost", "surface", "core_trim", "post", "regions", "enriching", "char_offsets", "families"],
        help="Run only this stage",
    )
    parser.add_argument(
        "--skip",
        action="append",
        choices=["segmentation", "embedding", "detection", "boost", "surface", "core_trim", "post", "regions", "enriching", "char_offsets", "families"],
        help="Skip this stage (can be repeated)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    # Determine root directory
    root_dir = Path(__file__).parent.absolute()
    use_pyshim(root_dir)

    # Load configuration
    config_path = root_dir / args.config if not args.config.is_absolute() else args.config
    if not config_path.exists():
        logging.error(f"Configuration file not found: {config_path}")
        return 1

    with open(config_path, "r", encoding="utf-8") as f:
        text = os.path.expandvars(f.read())     # ${PARALLELS_DATA_ROOT}, ${RUN_DIR}, ...
    unset = sorted(set(re.findall(r"\$\{(\w+)\}", text)))
    if unset:
        logging.error("Set these environment variables used in %s: %s", config_path, ", ".join(unset))
        return 1
    config = yaml.safe_load(text)

    logging.info(f"Loaded configuration from: {config_path}")
    check_encoder_revision(_cfg(config, "embedding").get("model", DEFAULT_EMBED_MODEL))

    # Determine which stages to run
    skip_stages = set(args.skip or [])
    if args.stage:
        stages = [args.stage]
    else:
        stages = ["segmentation", "embedding", "detection", "boost", "surface", "core_trim", "post", "regions", "enriching", "char_offsets", "families"]
    stages = [s for s in stages if s not in skip_stages]

    logging.info(f"Running stages: {', '.join(stages)}")
    logging.info("")

    # Run stages
    for stage in stages:
        if stage == "segmentation":
            exit_code = run_segmentation(config, root_dir)
            if exit_code == 0:
                logging.info(f"Segmentation output available in: {root_dir / 'segmentation/output'}")
        elif stage == "embedding":
            exit_code = run_embedding(config, root_dir)
            if exit_code == 0:
                logging.info(f"Embedding output available in: {root_dir / 'embedding/output'}")
        elif stage == "boost":
            if not _cfg(config, "boost").get("enabled", False):
                logging.info("Boost stage disabled in config; skipping")
                continue
            exit_code = run_boost(config, root_dir)
        elif stage == "surface":
            if not _surface_config(config)["enabled"]:
                logging.info("Surface stage disabled in config (surface.enabled: false); skipping")
                continue
            exit_code = run_surface(config, root_dir)
        elif stage == "core_trim":
            if not _cfg(config, "core_trim").get("enabled", False):
                logging.info("Core-trim stage disabled in config; skipping")
                continue
            exit_code = run_core_trim(config, root_dir)
        elif stage == "post":
            if not _cfg(config, "post").get("enabled", False):
                logging.info("Post stage disabled in config; skipping")
                continue
            exit_code = run_post(config, root_dir)
        elif stage == "regions":
            if not _cfg(config, "regions").get("enabled", False):
                logging.info("Regions stage disabled in config; skipping")
                continue
            exit_code = run_regions(config, root_dir)
        elif stage == "families":
            if not _cfg(config, "families").get("enabled", False):
                logging.info("Families stage disabled in config; skipping")
                continue
            exit_code = run_families(config, root_dir)
        elif stage == "detection":
            exit_code = run_detection(config, root_dir)
            if exit_code == 0:
                logging.info(f"Detection output: {root_dir / _cfg(config, 'detection').get('output_path', 'detection/output/parallels.csv')}")
        elif stage == "enriching":
            exit_code = run_enriching(config, root_dir)
            if exit_code == 0:
                logging.info("Enriching output: %s", root_dir / _cfg(_cfg(config, "enriching"), "output").get(
                    "path", "enriching/output/parallels_enriched.csv"))
        elif stage == "char_offsets":
            exit_code = run_char_offsets(config, root_dir)
        else:
            continue

        if exit_code != 0:
            logging.error(f"{stage.upper()} stage failed")
            return exit_code
        logging.info("")

    # Copy final output to root output/ directory
    if "enriching" in stages:
        # Copy enriched output (combining chunks first when enriching wrote them)
        source = resolve_enriched_output(config, root_dir)
        dest_dir = final_output_dir(config, root_dir)
        if dest_dir is None:
            logging.info("final_output_dir is null — final output copy skipped")
        elif not source.exists():
            logging.error(f"Enriched output not found: {source}")
            return 1
        else:
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / source.name
            shutil.copy2(source, dest)
            logging.info(f"Copied: {source} -> {dest}")
    elif "detection" in stages:
        exit_code = copy_final_output(config, root_dir)
        if exit_code != 0:
            return exit_code

    logging.info("=" * 60)
    logging.info("PIPELINE COMPLETE")
    logging.info("=" * 60)
    if config.get("final_output_dir"):
        logging.info(f"Results copied to: {root_dir / config['final_output_dir']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
