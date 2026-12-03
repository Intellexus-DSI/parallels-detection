#!/usr/bin/env python3
"""Build the platform corpus: the per-text Derge corpus with the split texts replaced
by their parts.

The platform shows some long or composite texts as several parts (D44a, D44b, ...,
D7_colophon). The parts are kept by the Tibetan team (Dibhya, Orna) in two Google
Drive folders, "Kangyur txt split" and "Tengyur txt split". This script turns
`all_txt` plus those two folders into the corpus a corpus run reads:

    out/corpus/*.txt          all_txt, minus every text that has parts, plus the parts
    out/split_mapping.json    {"replaced_bases": [...], "split_ids": {id: file name}}
                              (SPLIT_MAP for scripts/corpus_run/run_corpus.sh)
    out/build_report.txt      what was done, and every warning

Rules (they reproduce texts_derge_corpus_2026-10-05 byte for byte from the
2026-10-05 Drive download):
  * a part's id is its file name without zero padding: "D0044a.txt" -> D44a,
    "D0044 section colophon.txt" -> D44_colophon; odd names go in SPECIAL_NAMES.
    A name the rules cannot read (e.g. a stray "??") stops the build.
  * the number in the id is the base text: D44 is dropped as soon as any D44 part
    exists, so the parts together must cover the whole base text. The report
    warns when their syllable count is off by more than 2%.
  * part files are converted from Windows (CRLF) to Unix line ends; a byte-order
    mark is removed.
  * HAND_FIXES are re-applied when a part still needs them (and reported as "not
    needed" once the folder has been corrected).

Usage (download both Drive folders as zips, or point at unpacked folders):
    python scripts/inputs/build_platform_corpus.py \\
        --base "$PARALLELS_DATA_ROOT/all_txt" \\
        --split "Kangyur txt split-....zip" --split "Tengyur txt split-....zip" \\
        -o "$PARALLELS_DATA_ROOT/texts_derge_corpus_YYYY-MM-DD"

Check a rebuild against the previous corpus with --compare OLD_DIR (lists added,
removed and changed files). Then re-run the corpus with CORPUS=out/corpus and
SPLIT_MAP=out/split_mapping.json; sequence matching must be re-run too, because
its offsets refer to the corpus files.
"""
import argparse
import json
import os
import re
import shutil
import sys
import zipfile
from collections import defaultdict

# File names the generic rules cannot read -> platform id.
SPECIAL_NAMES = {
    "_Dul ba Section Colophon startingD0001-D0007b": "D7_colophon",
}

# Bases whose parts and base files draw the boundary between them differently, so
# coverage is only meaningful for the group: the split folder cuts D3076/D3077 at
# the mislabeled {D3076a} marker, all_txt at the recovered D3077 opening.
COVERAGE_GROUPS = [("3076", "3077")]

COVERAGE_TOLERANCE = 0.02


def fix_d3077(text, base_texts):
    """The part starts with a bare "D3077" where the marker should be."""
    if text.startswith("D3077["):
        return "{D3077}" + text[len("D3077"):], True
    return text, False


def fix_d1618a(text, base_texts):
    """The part lacks the opening folio (150a-151a), which all_txt/D1618.txt has."""
    if text.startswith("{D1618"):
        return text, False
    base = base_texts("D1618")
    pos = base.find(text[:200])
    if pos > 0:
        return base[:pos] + text, True
    return text, False


HAND_FIXES = {"D1618a": fix_d1618a, "D3077": fix_d3077}

SYL_RE = re.compile(r"[A-Za-z'+.-]+")
BRACKET_RE = re.compile(r"\[[^\]]*\]|\{[^}]*\}")  # folio and text markers


def syllables(text):
    return len(SYL_RE.findall(BRACKET_RE.sub("", text)))


def part_id(stem):
    if stem in SPECIAL_NAMES:
        return SPECIAL_NAMES[stem]
    m = re.fullmatch(r"D0*(\d+) section colophon", stem)
    if m:
        return f"D{m.group(1)}_colophon"
    m = re.fullmatch(r"D0*(\d+)([a-z]*)", stem)
    if m:
        return f"D{m.group(1)}{m.group(2)}"
    return None


def base_of(pid):
    return re.match(r"D(\d+)", pid).group(1)


def read_split_source(src):
    """[(file name, raw bytes)] of the .txt files in a folder or zip (any depth)."""
    out, skipped = [], []
    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                name = os.path.basename(info.filename)
                (out.append((name, z.read(info))) if name.endswith(".txt")
                 else skipped.append(name))
    elif os.path.isdir(src):
        for root, _, files in os.walk(src):
            for name in files:
                if name.endswith(".txt"):
                    with open(os.path.join(root, name), "rb") as f:
                        out.append((name, f.read()))
                else:
                    skipped.append(name)
    else:
        sys.exit(f"--split {src}: not a folder or zip file")
    return sorted(out), skipped


def compare(new_dir, old_dir, log):
    old, new = set(os.listdir(old_dir)), set(os.listdir(new_dir))
    changed = []
    for name in sorted(old & new):
        with open(os.path.join(old_dir, name), "rb") as a, \
                open(os.path.join(new_dir, name), "rb") as b:
            if a.read() != b.read():
                changed.append(name)
    log(f"compare with {old_dir}: {len(new)} files now, {len(old)} before")
    log(f"  added   ({len(new - old)}): {' '.join(sorted(new - old)) or '-'}")
    log(f"  removed ({len(old - new)}): {' '.join(sorted(old - new)) or '-'}")
    log(f"  changed ({len(changed)}): {' '.join(changed) or '-'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="per-text corpus folder (all_txt)")
    ap.add_argument("--split", action="append", required=True,
                    help="a split folder or its Drive zip; give it once per folder")
    ap.add_argument("-o", "--out", required=True, help="new output folder")
    ap.add_argument("--compare", help="old corpus folder (or its parent) to diff against")
    args = ap.parse_args()

    if os.path.exists(args.out) and os.listdir(args.out):
        sys.exit(f"{args.out} exists and is not empty; pick a new folder")
    corpus_dir = os.path.join(args.out, "corpus")
    os.makedirs(corpus_dir)
    report = []
    warnings = []

    def log(msg):
        print(msg)
        report.append(msg)

    def warn(msg):
        log("WARNING: " + msg)
        warnings.append(msg)

    base_files = {f[:-4] for f in os.listdir(args.base) if f.endswith(".txt")}
    cache = {}

    def base_text(bid):
        if bid not in cache:
            with open(os.path.join(args.base, bid + ".txt"), encoding="utf-8",
                      newline="") as f:
                cache[bid] = f.read().replace("\r\n", "\n")  # some all_txt files are CRLF
        return cache[bid]

    # 1. read and name the parts
    parts, split_ids, errors = {}, {}, []
    for src in args.split:
        files, skipped = read_split_source(src)
        log(f"{src}: {len(files)} .txt files" +
            (f" (ignored non-.txt: {', '.join(skipped)})" if skipped else ""))
        for name, raw in files:
            pid = part_id(name[:-4])
            if pid is None:
                errors.append(f"cannot read a text id from file name {name!r} "
                              "(stray characters?): rename it, or add it to SPECIAL_NAMES")
                continue
            if pid in split_ids:
                errors.append(f"{name!r} and {split_ids[pid]!r} both give id {pid}")
                continue
            if "D" + base_of(pid) not in base_files:
                errors.append(f"{name!r}: base text D{base_of(pid)} is not in {args.base}")
                continue
            text = raw.decode("utf-8")
            if text.startswith("﻿"):
                text = text[1:]
                log(f"  {name}: removed byte-order mark")
            parts[pid] = text.replace("\r\n", "\n")
            split_ids[pid] = name
    if errors:
        for e in errors:
            print("ERROR: " + e, file=sys.stderr)
        shutil.rmtree(args.out)
        sys.exit(f"{len(errors)} error(s); nothing written")

    # 2. hand fixes
    for pid, fix in HAND_FIXES.items():
        if pid not in parts:
            log(f"hand fix {pid}: part not present, skipped")
            continue
        parts[pid], applied = fix(parts[pid], base_text)
        log(f"hand fix {pid}: {'applied' if applied else 'not needed (already fixed in the folder)'}")

    # 3. coverage: the parts replace their base, so they must hold all of it
    by_base = defaultdict(list)
    for pid in parts:
        by_base[base_of(pid)].append(pid)
    replaced = sorted(by_base, key=int)
    groups = [g for g in COVERAGE_GROUPS if all(b in by_base for b in g)]
    in_group = {b for g in groups for b in g}
    groups += [(b,) for b in replaced if b not in in_group]
    for g in sorted(groups, key=lambda g: int(g[0])):
        base_syl = sum(syllables(base_text("D" + b)) for b in g)
        part_syl = sum(syllables(parts[p]) for b in g for p in by_base[b])
        ratio = part_syl / base_syl if base_syl else float("inf")
        label = "+".join("D" + b for b in g)
        line = (f"coverage {label}: {len(sum((by_base[b] for b in g), []))} parts, "
                f"{part_syl} / {base_syl} syllables = {ratio:.3f}")
        if abs(ratio - 1) > COVERAGE_TOLERANCE:
            warn(line + " -- parts do not add up to the base text "
                 "(missing part, or text cut off / duplicated?)")
        else:
            log(line)

    # 4. write
    n_base = 0
    for bid in sorted(base_files):
        if base_of(bid) in by_base:
            continue
        shutil.copyfile(os.path.join(args.base, bid + ".txt"),
                        os.path.join(corpus_dir, bid + ".txt"))
        n_base += 1
    for pid, text in parts.items():
        with open(os.path.join(corpus_dir, pid + ".txt"), "w", encoding="utf-8",
                  newline="") as f:
            f.write(text)
    with open(os.path.join(args.out, "split_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"replaced_bases": replaced, "split_ids": split_ids}, f, indent=1)
    log(f"wrote {n_base} base texts + {len(parts)} parts = {n_base + len(parts)} files "
        f"to {corpus_dir}; {len(replaced)} base texts replaced")

    if args.compare:
        old = args.compare
        if os.path.isdir(os.path.join(old, "corpus")):
            old = os.path.join(old, "corpus")
        compare(corpus_dir, old, log)
    log(f"{len(warnings)} warning(s)")
    with open(os.path.join(args.out, "build_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
