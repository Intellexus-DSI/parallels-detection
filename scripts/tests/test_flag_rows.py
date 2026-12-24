"""flag_rows.py: stock-phrase / mantra flags on semantic rows, from the corpus text."""
import csv
import subprocess
import sys
from pathlib import Path

SCRIPT = str(Path(__file__).resolve().parents[1] / "post" / "flag_rows.py")

FILLER = "de la chos thams cad ni rang bzhin gyis stong pa'o/_/" * 40          # keeps the passages off head and tail
TITLE_A = "rgya gar skad du/_Ar+ya su bA hu pa ri pr-its+tshA nA ma tan+t+ra/_bod skad du/_'phags pa dpung bzang gis zhus pa zhes bya ba'i rgyud"
TITLE_B = "rgya gar skad du/_Ar+ya k+she mang ka ra pa ri pr-its+tshA nA ma ma hA yA na sU tra/_bod skad du"
MANTRA_A = "o~M sarba ta thA ga ta ma hA bA ka badzra swa b+hA ba At+ma ko ha~M"
MANTRA_B = "oM sarba ta thA ga tA b+hi She ka badzra swa b+hA wAt+ma ko haM"
PLAIN_A = "sems ni glog dang sprin dang rlung dang mtshungs/_/rgya mtsho chen po yi ni rlabs dang 'dra"
PLAIN_B = "sems ni glog dang spre'u dang sprin dang mtshungs/_/de bzhin rgya mtsho chen po'i rlabs dang 'dra"
END_B = "slob dpon 'phags pa klu sgrub kyis mdzad pa rdzogs so"


def build(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir(exist_ok=True)
    texts = {"D1": [TITLE_A, FILLER, MANTRA_A, FILLER, PLAIN_A, FILLER],
             "D2": [TITLE_B, FILLER, MANTRA_B, FILLER, PLAIN_B, FILLER, END_B]}
    spans = {}
    for fid, parts in texts.items():
        full, pos = "", {}
        for p in parts:
            pos.setdefault(p, (len(full), len(full) + len(p)))
            full += p + "/_"
        (corpus / f"{fid}.txt").write_text(full, encoding="utf-8")
        spans[fid] = pos
    a, b = spans["D1"], spans["D2"]
    rows = [("title", a[TITLE_A], b[TITLE_B]), ("mantra", a[MANTRA_A], b[MANTRA_B]),
            ("plain", a[PLAIN_A], b[PLAIN_B]), ("end", a[PLAIN_A], b[END_B]), ("nospan", ("", ""), ("", ""))]
    src = tmp_path / "rows.csv"
    with open(src, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["note", "file_id_a", "file_id_b", "start_a", "end_a", "start_b", "end_b", "similarity"])
        for note, (sa, ea), (sb, eb) in rows:
            # offsets written as floats, as the corpus run's enrich stage does
            w.writerow([note, "D1", "D2", f"{sa}.0" if sa != "" else "", ea, sb, eb, 0.8])
    return corpus, src


def run(tmp_path, jobs):
    corpus, src = build(tmp_path)
    out = tmp_path / f"flagged_{jobs}.csv"
    subprocess.run([sys.executable, SCRIPT, str(src), "--corpus", str(corpus), "-o", str(out),
                    "--jobs", str(jobs), "--chunk", "2"], check=True)
    return list(csv.DictReader(open(out)))


def test_flags_by_text_and_position(tmp_path):
    rows = run(tmp_path, 1)
    got = {r["note"]: (r["stock_phrase"], r["mantra"], r["stock_phrase_type"]) for r in rows}
    assert got == {"title": ("True", "False", "opening"), "mantra": ("False", "True", ""),
                   "plain": ("False", "False", ""), "end": ("True", "False", "colophon"),
                   "nospan": ("False", "False", "")}
    assert rows[0]["similarity"] == "0.8"                       # other columns untouched


def test_parallel_run_keeps_row_order(tmp_path):
    assert run(tmp_path, 3) == run(tmp_path, 1)


def test_in_place(tmp_path):
    corpus, src = build(tmp_path)
    subprocess.run([sys.executable, SCRIPT, str(src), "--corpus", str(corpus), "-o", str(src), "--jobs", "1"], check=True)
    rows = list(csv.DictReader(open(src)))
    assert len(rows) == 5 and rows[1]["mantra"] == "True"
    # a second pass re-computes the flags and does not add the columns twice
    subprocess.run([sys.executable, SCRIPT, str(src), "--corpus", str(corpus), "-o", str(src), "--jobs", "1"], check=True)
    assert list(csv.DictReader(open(src))) == rows
