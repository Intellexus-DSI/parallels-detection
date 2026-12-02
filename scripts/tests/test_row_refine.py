"""row_refine: unit split, sentence completion, core mask; zone_align.local_dedup."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "post"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deliverables"))
from row_refine import completion, core_mask, split_units  # noqa: E402
from zone_align import local_dedup  # noqa: E402


def test_split_units_keeps_every_list_item():
    units = split_units("bsgom pa dang /snying po dang /rnam pa dang /dmigs pa'o//")
    assert units == ["bsgom pa dang /", "snying po dang /", "rnam pa dang /", "dmigs pa'o//"]
    assert "".join(units) == "bsgom pa dang /snying po dang /rnam pa dang /dmigs pa'o//"


def test_split_units_glues_leading_shad_and_tail_without_shad():
    assert split_units("//_nam mkha' bzhin/ gos med") == ["//_nam mkha' bzhin/ ", "gos med"]


def test_completion_walks_through_shadless_segments():
    segs = {9: "ka kha/ ga nga", 10: "ca cha ja", 11: "nya ta/ tha da/", 12: "used"}
    get = lambda q: None if q == 12 else segs.get(q)
    pre, suf = completion(segs[10], get, 10, "/")
    assert pre == "ga nga"            # back to the last shad of segment 9
    assert suf == "nya ta/ "          # forward to the first shad of segment 11


def test_completion_never_takes_text_from_aligned_segments():
    segs = {1: "ka kha", 2: "ga nga", 3: "ca cha/"}
    get = lambda q: None if q == 3 else segs.get(q)   # segment 3 aligned elsewhere
    assert completion(segs[2], get, 2, "/") == ("ka kha", "")


def test_closed_segment_needs_no_completion():
    segs = {1: "ka kha/", 2: "ga nga/", 3: "ca cha/"}
    assert completion(segs[2], segs.get, 2, "/") == ("", "")


def test_core_mask_fills_interior_only():
    M = np.array([[0.58], [0.70], [0.58], [0.72], [0.58]])
    keep, _ = core_mask(M, 0.65, 0.55)
    assert keep.tolist() == [False, True, True, True, False]


def test_local_dedup_drops_nearby_reuse_keeps_splits_and_repeats():
    rows = [
        {"segment_a_id": "A_1839", "segment_b_id": "B_3747", "similarity": "0.68"},  # weaker re-use
        {"segment_a_id": "A_1848", "segment_b_id": "B_3747", "similarity": "0.74"},
        {"segment_a_id": "A_1824", "segment_b_id": "B_3738", "similarity": "0.73"},  # 2:1 split
        {"segment_a_id": "A_1825", "segment_b_id": "B_3738", "similarity": "0.78"},
        {"segment_a_id": "A_1084", "segment_b_id": "B_3734", "similarity": "0.85"},  # repeated passage
        {"segment_a_id": "A_1817", "segment_b_id": "B_3734", "similarity": "0.73"},
    ]
    assert local_dedup(rows, 30) == {0}


def test_local_dedup_ignores_partners_in_other_texts():
    rows = [
        {"segment_a_id": "A_100", "segment_b_id": "B_500", "similarity": "0.80"},
        {"segment_a_id": "A_100", "segment_b_id": "C_510", "similarity": "0.70"},
    ]
    assert local_dedup(rows, 30) == set()


def test_cross_rows_pair_linked_lines_of_neighbouring_rows():
    import json
    from make_zone_deliverables import cross_rows
    u = lambda t, st, lid="", off="", lc="": [t, st, 0, 0.7, lid, off, lc]
    rows = [
        {"segment_a_id": "A_8", "segment_b_id": "B_372",
         "units_a": json.dumps([u("ka/", "core"), u("kha/", "link", 1, 1, 0.77)]),
         "units_b": json.dumps([u("ga/", "core")])},
        {"segment_a_id": "A_9", "segment_b_id": "B_373",
         "units_a": json.dumps([u("nga/", "core")]),
         "units_b": json.dumps([u("ca/", "core", 1), u("cha/", "core")])},
    ]
    (c,) = cross_rows(rows)
    assert (c["after"], c["pos_a"], c["pos_b"]) == (0, "8", "373")
    assert (c["text_a"], c["text_b"], c["similarity"]) == ("kha/", "ca/", "0.7700")
