"""anchored_zones: zone strength = mean(best-3 csls10) + 0.01 * min(n, 10)."""

import csv
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "post" / "anchored_zones.py"
FIELDS = ["segment_a_id", "segment_b_id", "similarity", "file_id_a", "file_id_b",
          "parallel_a", "parallel_b"]


def _run(tmp_path, rows, extra=()):
    inp = tmp_path / "pairs.csv"
    fields = FIELDS + (["csls10"] if "csls10" in rows[0] else [])
    with open(inp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    subprocess.run([sys.executable, str(SCRIPT), str(inp), "-o", str(tmp_path / "z"), *extra],
                   check=True, capture_output=True)
    return list(csv.DictReader(open(tmp_path / "z" / "zones.csv", encoding="utf-8")))


def _zone(csls):
    # 4 adjacent pairs on the diagonal: one zone, anchor 0.80 >= 0.75
    return [{"segment_a_id": f"1_{i}", "segment_b_id": f"2_{i}", "similarity": 0.80,
             "file_id_a": "DA", "file_id_b": "DB", "parallel_a": f"a{i}",
             "parallel_b": f"b{i}", "csls10": c} for i, c in enumerate(csls, 1)]


def test_strength_and_tier(tmp_path):
    zs = _run(tmp_path, _zone([0.30, 0.20, 0.25, 0.05]))
    assert len(zs) == 1
    # best three: .30 .25 .20 -> .25, + 0.01 * 4 pairs
    assert abs(float(zs[0]["strength"]) - 0.29) < 1e-4
    assert zs[0]["tier"] == "A"                    # Tibetan default cut 0.25


def test_tier_cuts_are_configurable(tmp_path):
    zs = _run(tmp_path, _zone([0.30, 0.20, 0.25, 0.05]), ["--tier-a", "0.45", "--tier-b", "0.30"])
    assert zs[0]["tier"] == "C"


def test_unranked_input_leaves_strength_empty(tmp_path):
    rows = [{k: v for k, v in r.items() if k != "csls10"} for r in _zone([0, 0, 0, 0])]
    zs = _run(tmp_path, rows)
    assert zs[0]["strength"] == "" and zs[0]["tier"] == ""
