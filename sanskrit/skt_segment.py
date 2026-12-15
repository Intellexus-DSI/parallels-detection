#!/usr/bin/env python
"""Unified Sanskrit segmentation (NO LLM), 2026-12-10: one engine for every text set.

    python sanskrit/pipeline.py sanskrit/sets/<set>.yaml segment

Until 2026-12-10 each scholar's set had its own segmenter (seg_siddhi_v4.py,
seg_shanshan_v4.py, and a v5 for the siddhi texts), so a fix made for one scholar never
reached the others.  Now a set's YAML names only the texts, the READER of each file
(skt_readers.py: the e-text format) and these switches; every rule below applies to all
sets:

  1. The editor's punctuation is trusted (Y. Qu, 10 Dec 2026).  Prose is cut at | || ? ---
     and at full stops; only a piece of more than `long_prose_words` words (an e-text
     without punctuation, e.g. the Tattvārthā manuscript lines) is cut at sentence openers /
     closers and searched for verse written inside it.
  2. What the editor numbers (|| N ||) or closes with || after two or more lines is a verse,
     scanned or not (metre "unidentified" when it does not scan); verse is otherwise found
     by metre (metre.py) as in v4.
  3. Citation frames ("uktaṃ ca", "punaś ca —", "daśamapaṭale —", "tathā hi" …) and short
     introductions ending in a dash (<= `max_intro` words) are not rows of their own: they
     are shown at the head of the passage they introduce ("punaś ca — <verse>"), a trailing
     "iti" at the end of the passage before, and they are left out of the text that is
     matched (as agreed with H. Isaacson).  The passage they introduce is a quotation.
  4. Root text: sūtra rows (type s) are units of their own; any passage identical to a sūtra
     of the set is a sūtra quotation; "X iti" lemmas are pratīkas (not matched).
  5. Line-layout files: a title (one compound, or "iti" + one; >= 5 syllables alone between
     blank lines, >= 7 when it opens a paragraph before its first daṇḍa) or a chapter
     heading is a heading (shown, not matched): "cetaḥsthirīkaraṇam |", "upasaṃhāraḥ".
  6. A matched unit is the editor's sentence (matcher_units.py, 15 Dec 2026: H. Isaacson
     reported units cut inside a sentence and joined across its end):
     only a sentence of more than `units.max_syl` syllables is divided, at clause cues, into
     parts of about equal length; a whole sentence under `units.min_syl` joins the next
     whole sentence; verses whole.  A unit never crosses a section: a blank line, a
     heading, a sūtra, a commentary section.

Writes <out>/run/<key>_segments.json, _atomic_units.json, _matcher_units.json.
"""
import glob
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_harunaga as ch  # noqa: E402
import matcher_units  # noqa: E402
import skt_readers as R  # noqa: E402
from normalise import norm_for_match  # noqa: E402

DASH = "---"
TRAIL = re.compile(r"^(?:iti|ity)\b")


def configure(seg, units=None):
    """Engine switches from the set's `segmentation:` and `units:` blocks (defaults in
    skt_config.py)."""
    R.install_patterns()
    if units:
        matcher_units.MIN_SYL, matcher_units.MAX_SYL = units["min_syl"], units["max_syl"]
    ch.FALLBACK = True
    ch.LONG_PROSE = seg["long_prose_words"]
    ch.FULLSTOP_CUT = seg["full_stop_cut"]
    ch.EDITOR_VERSES = seg["editor_verses"]
    ch.MAX_WORDS = seg["max_row_words"]


# ------------------------------------------------------------------ rules 3 and 5 ---
def src_line(lines, n):
    return re.sub(r"\s+", " ", lines[n - 1]) if lines and 0 < n <= len(lines) else ""


def ends_at_dash(r, lines):
    """Was this prose piece cut off at a dash in the source ('aparaṃ cedam —')?"""
    if r["type"] != "p" or not lines:
        return False
    t = re.escape(r["text"]).replace(r"\ ", r"\s*")
    return bool(re.search(t + r"\s*(?:-{1,3}|—)\s*", src_line(lines, r["line_to"])))


def join_frames(rows, lines, max_intro):
    out, carry = [], []
    for r in rows:
        if carry and r["type"] not in "hn" and r["line_from"] - carry[-1]["line_to"] <= 2:
            intro = " ".join(c["text"] for c in carry)
            r = dict(r, intro=(intro + " " + r.get("intro", "")).strip(),
                     line_from=carry[0]["line_from"], loc_from=carry[0]["loc_from"])
            carry = []
        elif carry:
            out.extend(carry)
            carry = []
        frame = r["type"] == "f" or (ends_at_dash(r, lines) and len(r["text"].split()) <= max_intro)
        if frame and TRAIL.match(r["text"]) and out and out[-1]["type"] not in "hn":
            out[-1] = dict(out[-1], outro=(out[-1].get("outro", "") + " " + r["text"]).strip(),
                           line_to=max(out[-1]["line_to"], r["line_to"]))
            continue
        if frame:
            carry.append(r)
            continue
        out.append(r)
    out.extend(carry)                  # a frame with nothing after it stays a frame row
    for r in out:
        body = r["text"].replace(" " + DASH + " ", " — ").replace(DASH, "—").strip(" —")
        r["match_text"] = body
        r["text"] = " — ".join(x for x in (r.get("intro", ""), body) if x)
        if r.get("outro"):
            r["text"] += " " + r["outro"]
    return out


TITLE_WORD = re.compile(r"(?:(?:iti|ity)\s)?(\S+)")
LEMMA_WORD = re.compile(r"(?:iti|ity|ādi|ādinā|ādiṣu|ādau|ādikam|ādayaḥ|[mt]iti|rthaḥ|eva|api|ca|vā)$")


def title_like(t, min_syl):
    """A title: one long compound (not a lemma "X-iti" / "X-ādi", not ending in a
    particle), or "iti" + such a compound ("iti saṃsāravyavasthā"); or a chapter heading."""
    if ch.HEADING.search(t) and len(t.split()) <= 3:
        return True
    m = TITLE_WORD.fullmatch(t)
    w = m.group(1) if m else ""
    # a title is a noun (ends -ḥ -ṃ -m -ā): not a verb ("pratipādayiṣyate"), not a gloss
    # with "iti" inside ("nāmetyavyayamupagame")
    return bool(m) and ch.syl(w) >= min_syl and not LEMMA_WORD.search(w) \
        and bool(re.search(r"[ḥṃmā]$", w)) and not re.search(r"[eīi]ty[aāu]", w)


def standalone_titles(rows, lines):
    for r in rows:
        if r["type"] == "p" and r["line_from"] == r["line_to"] and title_like(r["text"], 5):
            n = r["line_from"]
            whole = re.sub(r"[\s|]+$", "", src_line(lines, n)).strip()
            blank = lambda k: not src_line(lines, k).strip(" \t")  # noqa: E731
            first = re.match(re.escape(r["text"]).replace(r"\ ", r"\s*") + r"\s*\|",
                             src_line(lines, n).strip())
            # alone on its line: >= 5 syllables; opening a paragraph ("sāgrahacaryāpravṛttiḥ |
            # anayā …"): >= 7, since a commentary opens paragraphs with short sentences
            # ("tadapyasaṃgatam |")
            if (whole == r["text"] and blank(n - 1) and blank(n + 1)) \
                    or (first and blank(n - 1) and title_like(r["text"], 7)):
                r["type"] = "h"
    return rows


# ------------------------------------------------------------------ one text ---
def read_rows(fid, spec, raw_dir):
    """-> (rows, source lines for the line-layout rules or None)."""
    path = os.path.join(raw_dir, spec["file"])
    hits = sorted(glob.glob(path))
    if len(hits) != 1:
        sys.exit(f"[seg] {fid}: {path!r} matches {len(hits)} files")
    raw = R.raw_lines(hits[0])
    reader = spec.get("reader", "lines")
    if reader == "lines":
        steps = spec.get("clean", ())
        unknown = set(steps) - set(R.CLEAN_STEPS)
        if unknown:
            sys.exit(f"[seg] {fid}: unknown cleaning steps {sorted(unknown)}")
        lines = [R.clean_line(x, steps) for x in raw]
        return ch.parse(fid, lines), lines
    if reader not in R.READERS:
        sys.exit(f"[seg] {fid}: unknown reader {reader!r} (lines, {', '.join(sorted(R.READERS))})")
    return R.run_engine(fid, R.READERS[reader](raw)), None


def finish(fid, rows, lines, seg, sutras):
    rows = R.commentary_roles(rows, sutras)
    if seg["join_frames"]:
        rows = join_frames(rows, lines, seg["max_intro"])
    else:
        for r in rows:
            r["match_text"] = r["text"]
    if lines is not None and seg["title_lines"]:
        rows = standalone_titles(rows, lines)
    quoted_groups = {r["group"] for r in rows if r["group"] and r["role"] == "quotation"}
    for r in rows:
        if r["assembled"] and r["group"] in quoted_groups:
            r["role"] = "quotation"
        if r.get("intro") and r["type"] in "vp" and ch.CITE.search(r["intro"].lower() + " "):
            r["role"] = r["role"] or "quotation"
    last, k = "", 0                    # unnumbered verses: position after the last number
    for i, r in enumerate(rows, 1):
        r["seg_id"] = f"{fid}_{i}"
        if r["type"] == "v" and not r["assembled"]:
            if re.fullmatch(r"\d+(?:\.\d+)*", r["ref"] or ""):
                last, k = r["ref"], 0
            elif not r["ref"]:
                k += 1
                r["ref"] = f"after v. {last}, unnumbered {k}" if last else f"unnumbered {k}"
        elif r["type"] == "v" and r["assembled"] and not r["ref"]:
            r["ref"] = f"after v. {last} (assembled)" if last else "assembled"
    return rows


def matcher(rows):
    """Rule 6: units built section by section; sūtra rows are units of their own."""
    units, cur, cur_para = [], [], None

    def flush():
        if cur:
            units.extend(matcher_units.build(cur))
    for r in rows:
        if r["para"] != cur_para:
            flush()
            cur, cur_para = [], r["para"]
        r = dict(r, text=r["match_text"])
        if r["type"] == "s":
            cur.append(dict(r, type="v", role="quotation", group="", assembled=False, metre="sūtra"))
        else:
            cur.append(r)
    flush()
    for u in units:
        if u["role"] == "quotation" and u["metre"] == "sūtra":
            u["role"], u["metre"] = "sūtra", ""
    return units


def write(fid, spec, rows, run_dir):
    key, title = spec["key"], spec["title"]
    json.dump(dict(rows=rows, title=title, fid=fid),
              open(os.path.join(run_dir, key + "_segments.json"), "w"), ensure_ascii=False)
    atoms = [dict(text=r["text"], ref=r["ref"], sec="", top="", line=r["line_from"], sn=None,
                  page=0, role=r["role"], norm=norm_for_match(r["match_text"])) for r in rows]
    codes = ["h" if r["type"] in "hnf" or (r["type"] == "v" and r["group"] and not r["assembled"])
             else "x" if r["role"] == "pratika"
             else "q" if r["role"] == "quotation"
             else {"p": "c"}.get(r["type"], r["type"]) for r in rows]
    json.dump(dict(atoms=atoms, codes=codes, title=title, fid=fid),
              open(os.path.join(run_dir, key + "_atomic_units.json"), "w"), ensure_ascii=False)
    mu = matcher(rows)
    json.dump(dict(matcher_units.to_pipeline3(mu), title=title, fid=fid),
              open(os.path.join(run_dir, key + "_matcher_units.json"), "w"), ensure_ascii=False)
    wc = sorted(len(r["match_text"].split()) for r in rows if r["type"] in "vp")
    syl = sorted(u["syl"] for u in mu) or [0]
    print(f"[seg] {fid:5s} rows={len(rows):6d} types={dict(Counter(r['type'] for r in rows))} "
          f"words median={wc[len(wc) // 2] if wc else 0} max={wc[-1] if wc else 0} "
          f"intro={sum(bool(r.get('intro')) for r in rows)} "
          f"roles={dict(Counter(r['role'] for r in rows if r['role']))} "
          f"units={len(mu)} syl median={syl[len(syl) // 2]} max={syl[-1]}", flush=True)


def run(cfg, only=None):
    configure(cfg["segmentation"], cfg["units"])
    run_dir = os.path.join(cfg["root"], "run")
    os.makedirs(run_dir, exist_ok=True)
    fids = [f for f in cfg["texts"] if not only or f in only]
    # every text is read (the sūtra keys come from the whole set); `only` limits what is written
    raw = {fid: read_rows(fid, cfg["texts"][fid], cfg["raw_dir"]) for fid in cfg["texts"]}
    # rule 4: the root sūtras of the whole set (Kāśikā, Padamañjarī sūtra rows)
    sutras = {s for rows, _ in raw.values() for r in rows if r["type"] == "s"
              for s in [R.norm_sutra(r["text"])] if len(s) >= 8}
    if sutras:
        print(f"[seg] {len(sutras)} root sūtra keys", flush=True)
    for fid in fids:
        rows, lines = raw[fid]
        rows = finish(fid, rows, lines, cfg["segmentation"], sutras)
        write(fid, cfg["texts"][fid], rows, run_dir)
