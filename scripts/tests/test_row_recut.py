"""row_recut: clause-boundary cuts, the boundary move between consecutive rows, char spans."""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "post"))
from row_recut import CharMapper, is_cut, recut, tokens  # noqa: E402


def bag_encoder(texts):
    """Unit-norm bag-of-syllables vectors: cosine = shared-vocabulary overlap."""
    V = np.zeros((len(texts), 512), np.float32)
    for k, t in enumerate(texts):
        for tok in tokens(t):
            V[k, zlib.crc32(tok.rstrip("/").encode()) % 512] += 1.0
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)


def row(seg_a, seg_b, ta, tb, zone="z1"):
    return {"zone_id": zone, "file_id_a": "DA", "file_id_b": "DB",
            "segment_a_id": seg_a, "segment_b_id": seg_b, "span_a": "1", "span_b": "1",
            "parallel_a": ta, "parallel_b": tb}


def test_tokens_split_glued_shads():
    assert tokens("bsnams pa/g.yon pa'o// de nas") == ["bsnams", "pa/", "g.yon", "pa'o//", "de", "nas"]


def test_cuts_only_at_clause_boundaries():
    T = tokens("ka kha nas ga nga/ ca cha de ja te")
    assert is_cut(T, 3)        # after "nas"
    assert is_cut(T, 5)        # after "nga/"
    assert not is_cut(T, 2)    # after "kha"
    assert not is_cut(T, 8)    # after "de": demonstrative, not a converb


# The D3319<->D3454 shape: B's first segment runs on into the clause that opens A's second.
A1 = "aa bb cc dd ee ff gg hh pa'o//"
A2 = "mm nn oo pp qq rr byas la/ ss tt uu vv ste/"
B1 = "aa bb cc dd ee ff gg hh cing mm nn oo pp qq rr byas nas"
B2 = "ss tt uu vv byas shing"


def test_boundary_moves_to_the_shared_clause():
    rows = [row("1_1", "2_1", A1, B1), row("1_2", "2_2", A2, B2)]
    assert recut(rows, bag_encoder) == 1
    r1, r2 = rows
    assert " ".join(r1["_tok"]["b"]) == "aa bb cc dd ee ff gg hh cing"
    assert " ".join(r2["_tok"]["b"]).startswith("mm nn oo")
    assert r1["_tok"]["a"] == tokens(A1)           # A was already right
    assert r1["_shift"]["b"] == [0, -8] and r2["_shift"]["b"] == [-8, 0]
    assert r1["_gain"] > 0.04


def test_rows_not_consecutive_on_both_sides_are_left_alone():
    rows = [row("1_1", "2_1", A1, B1), row("1_2", "2_3", A2, B2)]    # gap in B
    assert recut(rows, bag_encoder) == 0
    rows = [row("1_1", "2_1", A1, B1), row("1_2", "2_2", A2, B2, zone="z2")]
    assert recut(rows, bag_encoder) == 0
    assert all(r["_shift"] == {"a": [0, 0], "b": [0, 0]} for r in rows)


def test_small_gain_does_not_move():
    rows = [row("1_1", "2_1", A1, B1), row("1_2", "2_2", A2, B2)]
    assert recut(rows, bag_encoder, margin=0.5) == 0


def test_char_spans_follow_the_moved_text(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    # folio marker and '_' separators in the raw text, as in the Derge files
    text_b = ("aa bb cc dd ee ff gg hh cing mm nn oo pp qq rr byas nas"
              "/_ss tt [\\[1a.2\\]]uu vv byas shing/")
    (corpus / "DB.txt").write_text(text_b, encoding="utf-8")
    (corpus / "DA.txt").write_text(A1 + "_" + A2, encoding="utf-8")
    cut1 = text_b.index("/_ss")
    offsets = tmp_path / "off.csv"
    offsets.write_text("segment_uid,file,start,end\n"
                       f"1_1,DA,0,{len(A1)}\n1_2,DA,{len(A1) + 1},{len(A1) + 1 + len(A2)}\n"
                       f"2_1,DB,0,{cut1}\n2_2,DB,{cut1 + 2},{len(text_b)}\n", encoding="utf-8")
    rows = [row("1_1", "2_1", A1, B1), row("1_2", "2_2", A2, B2)]
    recut(rows, bag_encoder)
    m = CharMapper(offsets, corpus)
    s, e = m.span(rows[0], "b")
    assert text_b[s:e] == "aa bb cc dd ee ff gg hh cing"
    s, e = m.span(rows[1], "b")
    assert text_b[s:e].startswith("mm nn oo") and text_b[s:e].endswith("byas shing")
    assert m.span(rows[0], "a") == (0, len(A1))    # unmoved side keeps its segment span
