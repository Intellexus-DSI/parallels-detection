"""merge_matches: joining match fragments into whole parallels."""
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "corpus_run"))
from merge_matches import canon, merge_pair, split_edges, summarize, union_len  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "corpus_run" / "merge_matches.py"


def piece(sa, ea, sb, eb, layer="semantic", sim=0.8, pct="", syl=0):
    return {"sa": sa, "ea": ea, "sb": sb, "eb": eb, "layer": layer, "sim": sim, "row": 0, "src": 0,
            "pct": pct, "syl": syl}


def test_consecutive_pieces_in_both_texts_join():
    ps = [piece(0, 100, 0, 90), piece(102, 200, 92, 180, "surface", 40.0), piece(205, 300, 185, 270)]
    groups = merge_pair(ps)
    assert len(groups) == 1 and len(groups[0]) == 3


def test_gap_larger_than_max_gap_splits():
    groups = merge_pair([piece(0, 100, 0, 100), piece(300, 400, 120, 200)], max_gap=120)
    assert len(groups) == 2                     # side a gap 200 > 120


def test_out_of_order_piece_starts_new_parallel():
    # second piece follows on side a but jumps back on side b (a cross-match)
    groups = merge_pair([piece(0, 100, 500, 600), piece(110, 200, 100, 190)])
    assert len(groups) == 2


def test_interleaved_parallels_stay_apart():
    # a repeated passage: text A 0-300 parallels text B twice (0-300 and 1000-1300)
    ps = [piece(0, 100, 0, 100), piece(0, 100, 1000, 1100),
          piece(105, 200, 105, 200), piece(105, 200, 1105, 1200)]
    groups = merge_pair(ps)
    assert sorted(len(g) for g in groups) == [2, 2]
    assert {tuple(sorted(p["sb"] for p in g)) for g in groups} == {(0, 105), (1000, 1105)}


def test_summary_spans_and_share():
    g = [piece(0, 100, 0, 100), piece(150, 250, 140, 240, "hidden"), piece(260, 300, 250, 300)]
    s = summarize(g)
    assert (s["start_a"], s["end_a"], s["len_a"]) == (0, 300, 300)
    assert s["n_semantic"] == 2 and s["n_hidden"] == 1
    assert s["matched_share_a"] == round(140 / 300, 3)      # hidden pieces bridge but are not counted


def test_union_len_and_canon():
    assert union_len([(0, 10), (5, 20), (30, 40)]) == 30
    assert canon("D9", "D10", 1, 2, 3, 4) == ("D10", "D9", 3, 4, 1, 2)


def test_cli_joins_layers_and_drops_hidden_only(tmp_path):
    sem = tmp_path / "rows.csv"
    with open(sem, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_id_a", "file_id_b", "start_a", "end_a", "start_b", "end_b", "similarity"])
        w.writerow(["D1", "D7b", 0, 100, 0, 100, 0.8])
        w.writerow(["D7b", "D1", 205, 300, 210, 300, 0.9])      # reversed orientation
    seq = tmp_path / "seq.csv"
    with open(seq, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_a", "file_b", "score", "start_a", "end_a", "start_b", "end_b", "stock_phrase", "mantra",
                    "identity_pct", "syl_a", "syl_b"])
        w.writerow(["D1.txt", "D0007b.txt", 30, 102, 200, 103, 205, "False", "False", 93.8, 31, 32])
        w.writerow(["D1.txt", "D0007b.txt", 12, 5000, 5100, 5000, 5100, "True", "False", 100.0, 12, 12])  # hidden only
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"split_ids": {"D7b": "D0007b.txt"}}))
    out, mem = tmp_path / "merged.csv", tmp_path / "members.csv"
    subprocess.run([sys.executable, SCRIPT, "--semantic", sem, "--surface", seq, "--split-mapping", split,
                    "-o", out, "--members", mem, "--shards", "2"], check=True)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 1
    r = rows[0]
    assert (r["file_id_a"], r["file_id_b"]) == ("D1", "D7b")
    assert (r["start_a"], r["end_a"], r["n_pieces"], r["layers"]) == ("0", "300", "3", "semantic,surface")
    assert (r["max_similarity_pct"], r["mean_similarity_pct"], r["surface_identity_pct"]) == ("90.0", "85.0", "93.8")
    members = list(csv.DictReader(open(mem)))
    assert len(members) == 4 and sum(m["merged_id"] == "" for m in members) == 1


def test_hidden_edge_pieces_do_not_stretch_the_parallel():
    # D3319/D3454-like: a hidden opening 7-268 followed by a 60-char visible match
    g = [piece(7, 268, 7, 262, "hidden"), piece(378, 438, 360, 420, "surface", 10.8)]
    groups = merge_pair(g)
    assert len(groups) == 1
    keep, edge = split_edges(groups[0])
    assert [p["layer"] for p in keep] == ["surface"] and len(edge) == 1
    s = summarize(keep)
    assert (s["start_a"], s["end_a"], s["n_hidden"], s["matched_share_a"]) == (378, 438, 0, 1.0)


def test_hidden_bridge_inside_stays():
    g = [piece(0, 100, 0, 100), piece(110, 200, 110, 200, "hidden"), piece(210, 300, 210, 300)]
    keep, edge = split_edges(merge_pair(g)[0])
    assert len(keep) == 3 and not edge
    assert summarize(keep)["max_surface_score"] == ""     # hidden scores are not surface scores
    assert summarize(keep)["surface_identity_pct"] == ""


def test_percent_scores():
    g = [piece(0, 100, 0, 100, sim=0.8), piece(102, 200, 102, 200, sim=0.9),
         piece(205, 300, 205, 300, "surface", 40.0, pct=100.0, syl=30),
         piece(305, 400, 305, 400, "surface", 12.0, pct=50.0, syl=10),
         piece(405, 500, 405, 500, "hidden", 20.0, pct=0.0, syl=100)]   # hidden: not counted
    s = summarize(g)
    assert (s["max_similarity_pct"], s["mean_similarity_pct"]) == (90.0, 85.0)
    assert s["surface_identity_pct"] == 87.5                    # (100*30 + 50*10) / 40


def test_flagged_semantic_rows_are_hidden(tmp_path):
    # flag_rows.py columns: a mantra row alone gives no parallel; between two rows it bridges
    sem = tmp_path / "rows.csv"
    with open(sem, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_id_a", "file_id_b", "start_a", "end_a", "start_b", "end_b", "similarity", "stock_phrase", "mantra"])
        w.writerow(["D1", "D2", 0, 100, 0, 100, 0.8, "False", "False"])
        w.writerow(["D1", "D2", 105, 200, 105, 200, 0.9, "False", "True"])       # mantra between two rows
        w.writerow(["D1", "D2", 205, 300, 205, 300, 0.7, "False", "False"])
        w.writerow(["D1", "D2", 9000, 9100, 9000, 9100, 0.95, "True", "False"])  # a title on its own
    out, mem = tmp_path / "merged.csv", tmp_path / "members.csv"
    subprocess.run([sys.executable, SCRIPT, "--semantic", sem, "-o", out, "--members", mem, "--shards", "2"], check=True)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 1
    r = rows[0]
    assert (r["start_a"], r["end_a"], r["n_semantic"], r["n_hidden"], r["max_similarity_pct"]) == ("0", "300", "2", "1", "80.0")
    members = list(csv.DictReader(open(mem)))
    assert [m["layer"] for m in members].count("hidden") == 2


def test_trimmed_spans_join_by_segment_and_show_the_trimmed_text():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "mm", Path(__file__).resolve().parents[1] / "corpus_run" / "merge_matches.py")
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
    def piece(sa, ea, sb, eb, g):
        return {"layer": "semantic", "sa": sa, "ea": ea, "sb": sb, "eb": eb, "sim": 0.8, "pct": "", "syl": 0,
                **dict(zip(("gsa", "gea", "gsb", "geb"), g))}
    p = [piece(0, 60, 0, 200, (0, 200, 0, 200)), piece(300, 400, 210, 400, (210, 400, 210, 400))]
    groups = mm.merge_pair(p)                       # shown spans are 240 apart, segments 10
    assert len(groups) == 1
    m = mm.summarize(groups[0])
    assert (m["start_a"], m["end_a"], m["start_b"], m["end_b"]) == (0, 400, 0, 400)
    assert m["matched_share_a"] == 0.4
