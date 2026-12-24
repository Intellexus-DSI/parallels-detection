"""trim_spans.py: spans end at the aligned clauses."""
import csv
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = str(Path(__file__).resolve().parents[1] / "post" / "trim_spans.py")
A = ["lang ka'i bdag po thams cad gang zhe na/", "sems ni rang bzhin gyis 'od gsal ba'o/", "dri ma rnams ni glo bur ba'o/"]
B = ["sems kyi rang bzhin ni 'od gsal lo/", "dri ma ni glo bur ro/", "yon tan rnams dang nan tan dang rtogs pa dang/"]
VERSE = ["sems ni rang bzhin 'od gsal ba//", "dri ma rnams ni glo bur ba//", "de phyir bsgrub par bya ba yin//"]


def units(texts, states):
    out, p = [], 0
    for t, s in zip(texts, states):
        out.append([s, 0, 0.7, "", "", "", p, p + len(t)])
        p += len(t)
    return json.dumps(out)


def run(tmp_path, a, b, sa, sb, wrong_offsets=False, shift="0,0"):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    segs, off, texts = [], [], {}
    for line, (fid, parts) in enumerate((("D1", a), ("D2", b)), 1):
        seg = "".join(parts)
        pre, post = "[\\[1b.1\\]]_sngon gyi tshig 'di yin no/_", "_phyi ma'i tshig ni 'di yin no/_ gzhan yang yod do/ "
        full = pre + seg + post * 4
        (corpus / f"{fid}.txt").write_text(full, encoding="utf-8")
        s = len(pre) + (len(seg) + 5 if wrong_offsets and fid == "D2" else 0)
        segs.append([seg, line, 0])
        off.append([f"{line}_1", fid, s, s + len(seg)])
        texts[fid] = full
    def dump(name, head, rows):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head] + rows)
    dump("segs.csv", ["Segmented_Text_EWTS", "Source_Line_Number", "Sentence_Order"], segs)
    dump("off.csv", ["segment_uid", "file", "start", "end"], off)
    dump("rows.csv", ["file_id_a", "file_id_b", "segment_a_id", "segment_b_id", "span_a", "span_b", "units_a", "units_b",
                      "recut_shift_a", "recut_shift_b", "start_a", "end_a", "start_b", "end_b"],
         [["D1", "D2", "1_1", "2_1", 1, 1, units(a, sa), units(b, sb), shift, "0,0", off[0][2], float(off[0][3]),
           off[1][2], off[1][3]]])
    subprocess.run([sys.executable, SCRIPT, str(tmp_path / "rows.csv"), "--segments", str(tmp_path / "segs.csv"),
                    "--offsets", str(tmp_path / "off.csv"), "--corpus", str(corpus), "-o", str(tmp_path / "o.csv"),
                    "--jobs", "1"], check=True, capture_output=True)
    r = next(csv.DictReader(open(tmp_path / "o.csv", encoding="utf-8")))
    cut = {s: texts[r[f"file_id_{s}"]][int(float(r[f"start_{s}"])):int(float(r[f"end_{s}"]))]
           if r[f"start_{s}"] else None for s in "ab"}
    return r, cut


def test_edge_clauses_without_a_counterpart_are_cut(tmp_path):
    r, cut = run(tmp_path, A, B, ["context", "core", "core"], ["core", "core", "context"])
    assert cut == {"a": A[1] + A[2], "b": B[0] + B[1]}
    assert r["trim_a"] == f"{len(A[0])},0" and int(float(r["segment_end_a"])) == int(float(r["end_a"]))


def test_inner_context_and_links_stay(tmp_path):
    _, cut = run(tmp_path, A, B, ["core", "context", "core"], ["link", "core", "core"])
    assert cut == {"a": "".join(A), "b": "".join(B)}


def test_verse_is_left_whole(tmp_path):
    _, cut = run(tmp_path, VERSE, B, ["context", "core", "core"], ["core", "core", "core"])
    assert cut["a"] == "".join(VERSE)


def test_text_taken_by_the_recut_is_kept(tmp_path):
    _, cut = run(tmp_path, A, B, ["context", "core", "core"], ["core", "core", "core"], shift="-3,0")
    assert cut["a"] == "".join(A)


def test_misplaced_segment_gives_no_span(tmp_path):
    r, cut = run(tmp_path, A, B, ["core"] * 3, ["core"] * 3, wrong_offsets=True)
    assert cut == {"a": None, "b": None} and r["trim_b"] == "misplaced"


def test_cut_that_leaves_a_scrap_against_a_sentence_is_undone(tmp_path):
    long_b = B[0] + "yon tan rnams dang nan tan dang rtogs pa dang sbyor ba dang bsgom pa dang ldan pa'o/"
    _, cut = run(tmp_path, [A[1], A[0] + A[0]], [long_b, B[1]], ["core", "context"], ["core", "core"])
    assert cut == {"a": A[1] + A[0] + A[0], "b": long_b + B[1]}
