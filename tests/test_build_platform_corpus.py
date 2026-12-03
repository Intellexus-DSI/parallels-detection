"""scripts/inputs/build_platform_corpus.py on a toy corpus (no data root needed).

The real check, that it rebuilds texts_derge_corpus_2026-10-05 byte for byte from the
2026-10-05 Drive zips, is described in the script's docstring (--compare).
"""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/inputs/build_platform_corpus.py"


def write(path, text, crlf=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def run(tmp_path, *splits):
    out = tmp_path / "out"
    proc = subprocess.run([sys.executable, str(SCRIPT), "--base", str(tmp_path / "all_txt"),
                           *sum((["--split", str(s)] for s in splits), []), "-o", str(out)],
                          capture_output=True, text=True)
    return proc, out


def make_base(tmp_path):
    write(tmp_path / "all_txt/D10.txt", "{D10}]ka kha ga\n")
    write(tmp_path / "all_txt/D44.txt", "{D44}]ca cha ja\nnya ta tha\nda na pa\n")
    write(tmp_path / "all_txt/D505.txt", "{D505}]pha ba ma tsa\n[ {D505a}]tsha dza\n")


def test_parts_replace_base(tmp_path):
    make_base(tmp_path)
    split = tmp_path / "Kangyur txt split"
    write(split / "D0044a.txt", "{D44-1}]ca cha ja\n", crlf=True)
    write(split / "D0044b.txt", "﻿nya ta tha\n")
    write(split / "D0044 section colophon.txt", "da na pa\n")
    write(split / "desktop.ini", "x")
    proc, out = run(tmp_path, split)
    assert proc.returncode == 0, proc.stderr
    files = sorted(p.name for p in (out / "corpus").iterdir())
    assert files == ["D10.txt", "D44_colophon.txt", "D44a.txt", "D44b.txt", "D505.txt"]
    assert (out / "corpus/D44a.txt").read_bytes() == b"{D44-1}]ca cha ja\n"  # CRLF -> LF
    assert (out / "corpus/D44b.txt").read_text(encoding="utf-8") == "nya ta tha\n"  # no BOM
    mapping = json.loads((out / "split_mapping.json").read_text())
    assert mapping == {"replaced_bases": ["44"], "split_ids": {
        "D44_colophon": "D0044 section colophon.txt", "D44a": "D0044a.txt",
        "D44b": "D0044b.txt"}}
    assert "0 warning(s)" in proc.stdout


def test_zip_input_and_missing_part_warns(tmp_path):
    make_base(tmp_path)
    zpath = tmp_path / "Kangyur txt split-2026.zip"
    with zipfile.ZipFile(zpath, "w") as z:  # only the mantra was split off: D505 text lost
        z.writestr("Kangyur txt split/D0505b.txt", "[ {D505a}]tsha dza\n")
    proc, out = run(tmp_path, zpath)
    assert proc.returncode == 0, proc.stderr
    assert "WARNING: coverage D505" in proc.stdout
    assert not (out / "corpus/D505.txt").exists()
    assert (out / "corpus/D505b.txt").exists()


def test_unreadable_name_stops(tmp_path):
    make_base(tmp_path)
    split = tmp_path / "Tengyur txt split"
    write(split / "D0044b??.txt", "nya ta tha\n")
    proc, out = run(tmp_path, split)
    assert proc.returncode != 0
    assert "D0044b??.txt" in proc.stderr
    assert not out.exists()
