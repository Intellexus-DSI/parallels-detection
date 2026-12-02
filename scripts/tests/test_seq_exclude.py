"""seq_exclude: coverage rule and the segment-id filter."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "post"))
from seq_exclude import SeqIndex, _union_fraction  # noqa: E402

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "post" / "seq_exclude.py"


def test_union_fraction_merges_overlaps_and_clips():
    assert _union_fraction(0, 100, [0, 50], [60, 100]) == 1.0
    assert _union_fraction(0, 100, [-20, 80], [30, 200]) == 0.5
    assert _union_fraction(0, 100, [10, 20], [30, 40]) == 0.3   # [10,30) and [20,40) merge to [10,40)
    assert _union_fraction(0, 0, [0], [10]) == 0.0


def test_covered_any_overlap_versus_coverage():
    # one surface match D1 100-200 <-> D2 500-600 (stored x<y order)
    idx = SeqIndex({("D1", "D2"): np.array([[100, 200, 500, 600]], dtype=np.int64)})
    # a semantic row touching the match by 10 of its 100 chars on each side
    assert idx.covered("D1", "D2", 190, 290, 590, 690)                 # any overlap
    assert not idx.covered("D1", "D2", 190, 290, 590, 690, coverage=0.5)
    assert idx.coverage("D1", "D2", 190, 290, 590, 690) == (0.1, 0.1)
    # mostly inside the match on both sides
    assert idx.covered("D1", "D2", 120, 220, 520, 620, coverage=0.5)
    # swapped orientation gives the same answer, sides reported in the caller's order
    assert idx.coverage("D2", "D1", 520, 620, 120, 220) == (0.8, 0.8)
    # one side only overlapping is never covered
    assert not idx.covered("D1", "D2", 120, 220, 900, 1000)
    assert idx.coverage("D1", "D3", 0, 10, 0, 10) == (0.0, 0.0)


def test_filter_segments_routes_rows(tmp_path):
    seq = tmp_path / "surface.csv"
    with open(seq, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_a", "file_b", "score", "text_a", "text_b", "start_a", "end_a",
                    "start_b", "end_b", "len_a", "len_b", "stock_phrase", "mantra", "stock_phrase_type"])
        w.writerow(["D1.txt", "D2.txt", 12, "x\ny", "x y", 100, 200, 500, 600, 5, 5, False, False, ""])
    index = tmp_path / "idx.pkl"
    subprocess.run([sys.executable, str(SCRIPT), "index", str(seq), "-o", str(index)], check=True)
    offsets = tmp_path / "offsets.csv"
    with open(offsets, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment_uid", "file", "start", "end"])
        w.writerows([["1_1", "D1", 120, 220], ["1_2", "D1", 190, 290], ["1_3", "D1", "", ""],
                     ["2_1", "D2", 520, 620], ["2_2", "D2", 590, 690]])
    pairs = tmp_path / "pairs.csv"
    with open(pairs, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment_a_id", "segment_b_id", "file_id_a", "file_id_b", "parallel_a"])
        w.writerow(["1_1", "2_1", "D1", "D2", "covered, \"quoted\" text"])
        w.writerow(["1_2", "2_2", "D1", "D2", "touching only"])
        w.writerow(["1_3", "2_1", "D1", "D2", "no offsets"])
    out, removed = tmp_path / "semantic.csv", tmp_path / "surface_rows.csv"
    subprocess.run([sys.executable, str(SCRIPT), "filter-segments", str(pairs), "--index", str(index),
                    "--offsets", str(offsets), "-o", str(out), "--removed", str(removed),
                    "--coverage", "0.5"], check=True)
    kept = list(csv.DictReader(open(out, encoding="utf-8")))
    gone = list(csv.DictReader(open(removed, encoding="utf-8")))
    assert [r["segment_a_id"] for r in kept] == ["1_2", "1_3"]
    assert [r["segment_a_id"] for r in gone] == ["1_1"]
    assert gone[0]["surface_coverage_a"] == "0.800"
    stats = json.load(open(str(out) + ".stats.json"))
    assert stats == {**stats, "kept": 2, "routed_to_surface": 1, "kept_without_offsets": 1}
    # coverage 0 = any overlap: the touching row goes too
    subprocess.run([sys.executable, str(SCRIPT), "filter-segments", str(pairs), "--index", str(index),
                    "--offsets", str(offsets), "-o", str(out), "--coverage", "0"], check=True)
    assert [r["segment_a_id"] for r in csv.DictReader(open(out, encoding="utf-8"))] == ["1_3"]


def test_fid_strips_query_mode_prefixes():
    from seq_exclude import _fid
    assert _fid("D1184.txt") == "D1184"
    assert _fid("poc/Kunjing_pad_dkar.txt") == "Kunjing_pad_dkar"
    assert _fid("corpus/nyg__0052_rig_pa.txt") == "nyg__0052_rig_pa"
    assert _fid("D44aq") == "D44aq"
