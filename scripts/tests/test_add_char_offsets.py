"""add_char_offsets: segment spans start and end on whole syllables."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "post"))
from add_char_offsets import boundary_mask, cmd_build, snap_span  # noqa: E402


def snapped(text, start, end):
    s, e = snap_span(boundary_mask(text), start, end)
    return text[s:e]


def test_mid_syllable_end_moves_to_syllable_end():
    text = "nged cag gis gsol ba byas te"
    end = text.index("ba") + 1                       # "... gsol b|a byas"
    assert snapped(text, 0, end) == "nged cag gis gsol ba"


def test_mid_syllable_start_moves_to_syllable_start():
    text = "de nas g.yon du lnga pa de"
    start = text.index("yon")                        # inside "g.yon": '.' is not a boundary
    assert snapped(text, start, len(text)) == "g.yon du lnga pa de"


def test_boundaries_already_on_syllables_are_kept():
    text = "ka kha/_ga nga//"
    for s, e in [(0, 2), (3, 6), (8, 10), (8, 15)]:
        assert snap_span(boundary_mask(text), s, e) == (s, e)


def test_markers_and_apparatus_count_as_boundaries():
    text = "bco [}]lnga pa [\\[3a.5\\]]'di ltar"
    start = text.index("nga")                        # "[}]l|nga": apparatus ']' ends the run
    assert snapped(text, start, text.index(" pa")) == "lnga"
    s = text.index("di ltar")                        # page marker before "'di"
    assert snapped(text, s, len(text)) == "'di ltar"


def test_no_boundary_within_reach_leaves_span_unchanged():
    text = "x" * 100
    assert snap_span(boundary_mask(text), 50, 60) == (50, 60)


def test_build_snaps_fallback_spans(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    body = ("bcom ldan 'das kyis bka' stsal pa/_rigs kyi bu khyod kyis legs par "
            "dris so/_/de bas na nyon la legs par yid la zung shig")
    (corpus / "D1.txt").write_text(body, encoding="utf-8")
    seg = tmp_path / "All_Segments.csv"
    with open(seg, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Source_Line_Number", "File_ID", "Sentence_Order", "Segmented_Text_EWTS"])
        # first segment carries a 3-char artifact the file lacks -> "trim" fallback,
        # which lands its start mid-syllable without the snap
        w.writerow([1, "D1", 0, "XYZcom ldan 'das kyis bka' stsal pa/"])
        w.writerow([1, "D1", 1, "rigs kyi bu khyod kyis legs par dris so//"])
        w.writerow([1, "D1", 2, "de bas na nyon la legs par yid la zung shig"])
    out = tmp_path / "off.csv"

    class A:
        segments, corpus_ = str(seg), None
        limit = 0
    args = A()
    args.corpus = str(corpus)
    args.out = str(out)
    cmd_build(args)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    spans = [body[int(r["start"]):int(r["end"])] for r in rows]
    assert spans[0].startswith("bcom ldan")
    assert spans[1] == "rigs kyi bu khyod kyis legs par dris so"
    assert spans[2].endswith("zung shig")
